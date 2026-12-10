import ast
import dataclasses
import json
import os
import pathlib
import time
import warnings
from collections import defaultdict
from dataclasses import _FIELDS  # type: ignore[reportAttributeAccessIssue]

# Must import 'partial' directly instead of the entire module to avoid attribute lookup overhead.
from functools import partial
from typing import Any, Callable, Literal

# Must import 'ReferenceType' directly instead of the entire module to avoid attribute lookup overhead.
from weakref import ReferenceType

from quadrants import _logging

_GRAPH_ENABLED = os.environ.get("QD_GRAPH", "1") == "1"

from quadrants import _tensor_wrapper


def _kernel_coverage_enabled() -> bool:
    return os.environ.get("QD_KERNEL_COVERAGE") == "1"


from quadrants._lib.core.quadrants_python import (
    ASTBuilder,
    CompiledKernelData,
    CompileResult,
    KernelCxx,
)
from quadrants._lib.core.quadrants_python import (
    KernelLaunchContext as KernelLaunchContextCxx,
)
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang import impl, runtime_ops

# `qd.checkpoint` pause / resume model helpers. See `kernel_checkpoint.py` for the full extracted surface; `Kernel`
# delegates the resume-cookie validation, label translation, per-launch yield_on= arg-id table build, and GraphStatus
# construction to those free functions so this hot file doesn't accrete checkpoint-feature-specific blocks.
from quadrants.lang import kernel_checkpoint as _checkpoint_helpers
from quadrants.lang._fast_caching import src_hasher
from quadrants.lang._frozen_container_references import (
    canonicalize_bound_member_paths,
    freeze_used_container_references,
    rebase_used_alias_paths,
)
from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    chain_has_mutable_container,
)
from quadrants.lang._wrap_inspect import FunctionSourceInfo, get_source_info_and_src
from quadrants.lang.ast import (
    KernelSimplicityASTChecker,
    transform_tree,
)
from quadrants.lang.ast.ast_transformer_utils import (
    FuncCompilePassContext,
    ReturnStatus,
)
from quadrants.lang.exception import (
    QuadrantsRuntimeError,
    QuadrantsRuntimeTypeError,
    QuadrantsSyntaxError,
    handle_exception_from_cpp,
)
from quadrants.lang.impl import Program
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.shell import _shell_pop_print
from quadrants.lang.util import cook_dtype, is_data_oriented
from quadrants.types import (
    ndarray_type,
    primitive_types,
    template,
)
from quadrants.types.compound_types import CompoundType
from quadrants.types.enums import AutodiffMode
from quadrants.types.utils import is_signed

from ._func_base import FuncBase
from ._kernel_types import (
    ArgsHash,
    CompiledKernelKeyType,
    FeLlCacheObservations,
    KernelBatchedArgType,
    KernelLaunchContext,
    LaunchStats,
    SrcKeyedCacheObservations,
)
from ._pruning import Pruning
from ._quadrants_callable import QuadrantsCallable
from .ast.ast_transformer_utils import KernelCompileContext, KernelCompilePassContext

# Define proxies for fast lookup
_NONE, _VALIDATION = AutodiffMode.NONE, AutodiffMode.VALIDATION
_FLOAT, _INT, _UINT, _QD_ARRAY, _QD_ARRAY_WITH_GRAD = KernelBatchedArgType


class LaunchContextBufferCache:
    # Here, we are tracking whether a launch context buffer can be cached. The point of caching the launch context
    # buffer is allowing skipping recursive processing of all the input arguments one-by-one, which is adding a
    # significant overhead, without changing anything in regards of the function calls to the launch context that must
    # be made for a given kernel.
    # You can understand this as resolving the static part of the entire control flow of '_recursive_set_args' for a
    # given set of arguments, which is (mostly surely uniquely) characterized by its hash, gathering all the
    # instructions that cannot be evaluated statically and packing them in a buffer without evaluating them at this
    # point. This buffer is then cached once and for all and evaluated every time the exact same set of input argument
    # is passed. This means that, ultimately, it will result in the exact same function calls with or without caching.
    # In this particular case, the function calls corresponds to adding arguments to the current context for this kernel
    # call.
    # A launch context buffer is considered cache-friendly if and only if no direct call to the launch context where
    # made preemptively during the recursive processing of the arguments, all of parameters of the arguments are
    # pointers, the address of these pointers cannot change, and the set of parameters is fixed.
    # The lifetime of a cache entry is bound to the lifetime of any of its input arguments: the first being garbage
    # collected will invalidate the entire entry. Moreover, the entire cache registry is bound to the lifetime of the
    # quadrants prog itself, which means that calling `qd.reset()` will automatically clear the cache. Note that the cache
    # stores wear references to pointers, so it does not hold alife any allocated memory.
    def __init__(self) -> None:
        # Keep track of quadrants runtime to automatically clear cache if destroyed
        self._prog_weakref: ReferenceType[Program] | None = None

        # The cache key corresponds to the hash of the (packed) python-side input arguments of the kernel.
        # * '_launch_ctx_cache' is storing a backup of the launch context BEFORE ever calling the kernel.
        # * '_launch_ctx_cache_tracker' is used for bounding the lifetime of a cache entry to its corresponding set of
        #   input arguments. Internally, this is done by wrapping all Quadrants ndarrays as weak reference.
        # * '_prog_weakref'is used for bounding the lifetime of the entire cache to the Quadrants programm managing all
        #   the launch context being stored in cache.
        # See 'launch_kernel' for details regarding the intended use of caching.
        self._launch_ctx_cache: dict["ArgsHash", KernelLaunchContextCxx] = {}
        self._launch_ctx_cache_tracker: dict["ArgsHash", list[ReferenceType | None]] = {}

    @staticmethod
    def _destroy_callback(kernel_ref: ReferenceType["LaunchContextBufferCache"], ref: ReferenceType):
        maybe_kernel = kernel_ref()
        if maybe_kernel is not None:
            maybe_kernel._launch_ctx_cache.clear()
            maybe_kernel._launch_ctx_cache_tracker.clear()
            maybe_kernel._prog_weakref = None

    def cache(
        self,
        t_kernel,
        args_hash: "ArgsHash",
        launch_ctx: KernelLaunchContextCxx,
        launch_ctx_buffer: dict[KernelBatchedArgType, list[tuple]],
    ) -> None:
        # TODO: It some rare occurrences, arguments can be cached yet not hashable. Ignoring for now...
        cached_launch_ctx = t_kernel.make_launch_context()
        cached_launch_ctx.copy(launch_ctx)
        self._launch_ctx_cache[args_hash] = cached_launch_ctx

        # Note that the clearing callback will only be called once despite being registered for each tracked
        # objects, because all the weakrefs get deallocated right away, and their respective callback vanishes
        # with them, without even getting a chance to get called. This means that registering the clearing
        # callback systematically does not incur any cumulative runtime penalty yet ensures full memory safety.
        # Note that it is important to prepend the cache tracker with 'None' to avoid misclassifying no argument
        # with expired cache entry caused by deallocated argument.
        launch_ctx_cache_tracker_: list[ReferenceType | None] = [None]

        def _evict_callback(ref, _tracker=launch_ctx_cache_tracker_, _self=self, _hash=args_hash):
            _tracker.clear()
            _self._launch_ctx_cache.pop(_hash, None)
            _self._launch_ctx_cache_tracker.pop(_hash, None)

        if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY):
            _, arrs = zip(*launch_ctx_args)
            launch_ctx_cache_tracker_ += [ReferenceType(arr, _evict_callback) for arr in arrs]
        if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY_WITH_GRAD):
            _, arrs, arrs_grad = zip(*launch_ctx_args)
            launch_ctx_cache_tracker_ += [ReferenceType(arr, _evict_callback) for arr in arrs]
            launch_ctx_cache_tracker_ += [ReferenceType(arr_grad, _evict_callback) for arr_grad in arrs_grad]
        self._launch_ctx_cache_tracker[args_hash] = launch_ctx_cache_tracker_

    def populate_launch_ctx_from_cache(self, args_hash: "ArgsHash", launch_ctx: KernelLaunchContextCxx) -> bool:
        if self._prog_weakref is None:
            prog = impl.get_runtime().prog
            assert prog is not None
            self._prog_weakref = ReferenceType(
                prog, partial(LaunchContextBufferCache._destroy_callback, ReferenceType(self))
            )
        else:
            # Since we already store a weak reference to quadrants program, it is much faster to use it rather than
            # paying the overhead of calling pybind11 functions (~200ns vs 5ns).
            prog = self._prog_weakref()
        assert prog is not None

        launch_ctx_cache_tracker: list[ReferenceType | None] | None = None
        try:
            launch_ctx_cache_tracker = self._launch_ctx_cache_tracker[args_hash]
        except KeyError:
            pass
        if not launch_ctx_cache_tracker:  # Empty or none
            return False

        assert args_hash is not None
        launch_ctx.copy(self._launch_ctx_cache[args_hash])
        return True


class ASTGenerator:
    def __init__(
        self,
        ctx: FuncCompilePassContext,
        kernel_name: str,
        current_kernel: "Kernel",
        only_parse_function_def: bool,
        tree: ast.Module,
        dump_ast: bool,
    ) -> None:
        self.runtime = impl.get_runtime()
        self.current_kernel = current_kernel
        self.ctx = ctx
        self.kernel_name = kernel_name
        self.tree = tree
        self.only_parse_function_def = only_parse_function_def
        self.dump_ast = dump_ast

    """
    only_parse_function_def will be set when running from fast cache.
    """

    # Do not change the name of 'quadrants_ast_generator'
    # The warning system needs this identifier to remove unnecessary messages
    def __call__(self, kernel_cxx: KernelCxx):
        # nonlocal tree, used_py_dataclass_parameters
        if self.runtime.inside_kernel:
            raise QuadrantsSyntaxError(
                "Kernels cannot call other kernels. I.e., nested kernels are not allowed. "
                "Please check if you have direct/indirect invocation of kernels within kernels. "
                "Note that some methods provided by the Quadrants standard library may invoke kernels, "
                "and please move their invocations to Python-scope."
            )
        self.current_kernel._kernel_cpp = kernel_cxx
        ctx = self.ctx
        pruning = ctx.kernel_compile_context.pruning
        self.runtime.inside_kernel = True
        assert self.runtime._compiling_callable is None
        self.runtime._compiling_callable = kernel_cxx
        try:
            ctx.ast_builder = kernel_cxx.ast_builder()
            if self.dump_ast:
                self._dump_ast()
            tree = self.tree
            ctx.only_parse_function_def = self.only_parse_function_def
            # Rebuild the graph_do_while level table from scratch each compilation pass (build_While appends to it as it
            # walks the AST). Skip when only_parse_function_def: the body is not walked, so build_While never runs to
            # repopulate it -- and on a fast-cache restore the table was already rebuilt from the cached (cond_arg_name,
            # parent_id) pairs in _try_load_fastcache.
            if not ctx.only_parse_function_def:
                self.current_kernel.graph_do_while_levels = []
                self.current_kernel._graph_do_while_level_stack = []
            transform_tree(tree, ctx)
            if not ctx.is_real_function and not ctx.only_parse_function_def:
                if self.current_kernel.return_type and ctx.returned != ReturnStatus.ReturnedValue:
                    raise QuadrantsSyntaxError("Kernel has a return type but does not have a return statement")
        finally:
            self.current_kernel.runtime.inside_kernel = False
            self.runtime._current_kernel_compile_context = None
            self.current_kernel.runtime._compiling_callable = None

    def _dump_ast(self) -> None:
        target_dir = pathlib.Path("/tmp/ast")
        target_dir.mkdir(parents=True, exist_ok=True)

        start = time.time()
        ast_str = ast.dump(self.tree, indent=2)
        output_file = target_dir / f"{self.kernel_name}_ast_.txt"
        output_file.write_text(ast_str)
        elapsed_txt = time.time() - start

        start = time.time()
        json_str = json.dumps(self._ast_to_dict(self.tree), indent=2)
        output_file = target_dir / f"{self.kernel_name}_ast.json"
        output_file.write_text(json_str)
        elapsed_json = time.time() - start

        output_file = target_dir / f"{self.kernel_name}_gen_time.json"
        output_file.write_text(json.dumps({"elapsed_txt": elapsed_txt, "elapsed_json": elapsed_json}, indent=2))

    def _ast_to_dict(self, node: ast.AST | list | primitive_types._python_primitive_types):
        if isinstance(node, ast.AST):
            fields = {k: self._ast_to_dict(v) for k, v in ast.iter_fields(node)}
            return {
                "type": node.__class__.__name__,
                "fields": fields,
                "lineno": getattr(node, "lineno", None),
                "col_offset": getattr(node, "col_offset", None),
            }
        if isinstance(node, list):
            return [self._ast_to_dict(x) for x in node]
        return node  # Basic types (str, int, None, etc.)


@dataclasses.dataclass
class GraphDoWhileLevel:
    """One nested ``qd.graph_do_while`` loop in a ``graph=True`` kernel, indexed by level id (assigned
    outer-before-inner by the AST transformer). Mirrors the C++ ``GraphDoWhileLevel``."""

    cond_arg_name: str
    parent_id: int
    # Resolved C++ arg index of the condition ndarray (filled during launch-arg iteration).
    cond_cpp_arg_id: int = -1


class Kernel(FuncBase):
    counter = 0

    def __init__(self, _func: Callable, autodiff_mode: AutodiffMode, _is_classkernel=False) -> None:
        super().__init__(
            func=_func,
            is_classfunc=False,
            is_kernel=True,
            is_classkernel=_is_classkernel,
            is_real_function=False,
            func_id=Pruning.KERNEL_FUNC_ID,
        )
        self.kernel_counter = Kernel.counter
        Kernel.counter += 1
        assert autodiff_mode in (
            AutodiffMode.NONE,
            AutodiffMode.VALIDATION,
            AutodiffMode.FORWARD,
            AutodiffMode.REVERSE,
        )
        self.autodiff_mode = autodiff_mode
        self.grad: "Kernel | None" = None
        impl.get_runtime().kernels.append(self)  # type: ignore[arg-type]
        self.reset()
        self._kernel_cpp: None | KernelCxx = None
        # A materialized kernel is a KernelCxx object which may or may not have been compiled. It generally has been
        # converted at least as far as AST and front-end IR, but not necessarily any further.
        self._materialized_kernels: dict[CompiledKernelKeyType, KernelCxx] = {}
        self.has_print = False
        self.use_graph: bool = False
        # Opt-in flag set by `@qd.kernel(graph=True, checkpoints=True)`. When True, the AST transformer enables
        # `qd.checkpoint(...)` recognition AND auto-wraps every top-level for-loop that isn't already inside a `with
        # qd.checkpoint(...)` block in an implicit no-yield checkpoint. When False, any use of `qd.checkpoint(...)` in
        # the kernel body is rejected at compile time with a fix-it pointing at `checkpoints=True`.
        self.use_checkpoints: bool = False
        # Legacy single-loop arg name, kept for reporting/back-compat; equals the outermost level's condition arg for
        # nested kernels. The authoritative data is `graph_do_while_levels`.
        self.graph_do_while_arg: str | None = None
        # Nested graph_do_while level table, indexed by level id (outer before inner). Rebuilt each compilation pass by
        # the AST transformer; serialized to the launch context at launch.
        self.graph_do_while_levels: list[GraphDoWhileLevel] = []
        # Transient stack of active level ids, used only while transforming the AST.
        self._graph_do_while_level_stack: list[int] = []
        # Per-checkpoint metadata, one entry per `with qd.checkpoint(...)` block (explicit AND auto-injected implicit)
        # in declaration order. List index is the checkpoint's internal `cp_id` (0, 1, 2, ... dense, flat across the
        # kernel). Each entry is the readable label of the `yield_on=` argument (e.g. "flag" or "self.flag"), or
        # `None` for implicit checkpoints (which never yield). Populated by the AST transformer; empty means the
        # kernel uses no checkpoints. Used for error messages / introspection only -- the runtime forwards the flat
        # C++ arg-id from `checkpoint_yield_on_cpp_arg_ids` below.
        self.checkpoint_yield_on_args: list[str | None] = []
        # Flat C++ arg-ids (post-template) of each explicit checkpoint's `yield_on=` ndarray, resolved at AST-build time
        # by `CheckpointTransformer.build_checkpoint_with` via `ASTTransformer._resolve_ndarray_kernel_arg_id`. Same
        # indexing as `checkpoint_yield_on_args`: entry `i` is the flat arg-id the runtime uses to look up the ndarray's
        # device pointer for the checkpoint whose internal cp_id is `i`. `-1` for implicit checkpoints (which never
        # yield). Resolving at AST-build time uniformly handles bare kernel parameters (`yield_on=flag`),
        # `@qd.data_oriented` member ndarrays (`yield_on=self.flag`), and `@dataclasses.dataclass` parameter members
        # (`yield_on=params.flag`); the attribute forms cannot be resolved by the per-launch name match because
        # `arg_metas[i].name` only carries top-level parameter names.
        self.checkpoint_yield_on_cpp_arg_ids: list[int] = []
        # User-facing labels for explicit checkpoints. Same indexing as `checkpoint_yield_on_args`: entry `i` is the int
        # (or IntEnum value) the user passed as the first positional arg of `qd.checkpoint(cp_id, yield_on)` for the
        # checkpoint whose internal cp_id is `i`. Implicit checkpoints (auto-wrapped) get `None` (they have no
        # user-facing label and can never appear in `GraphStatus.checkpoint`). The label is preserved as-is so an
        # `IntEnum` round-trips: writing `qd.checkpoint(Stage.SIM, ...)` and then reading `status.checkpoint` returns
        # `Stage.SIM` rather than the raw int.
        self.checkpoint_user_labels_by_cp_id: list[int | None] = []
        self.quadrants_callable: QuadrantsCallable | None = None
        self.visited_functions: set[FunctionSourceInfo] = set()
        self.kernel_function_info: FunctionSourceInfo | None = None
        self._compiled_kernel_data_by_key: dict[CompiledKernelKeyType, CompiledKernelData] = {}

        # next two parameters are ONLY used at kernel launch time,
        # NOT for compilation. (for compilation, kernel_compile_context.pruning is used).
        # These parameters here are used to filter args passed into the already-compiled kernel.
        # used_py_dataclass_parameters_by_key_enforcing will also be serialized with fast cache.
        self._used_py_dataclass_parameters_by_key_enforcing: dict[CompiledKernelKeyType, set[str]] = {}

        self.src_keyed_cache_observations: SrcKeyedCacheObservations = SrcKeyedCacheObservations()
        self.fe_ll_cache_observations: FeLlCacheObservations = FeLlCacheObservations()

        self._launch_context_buffer_cache = LaunchContextBufferCache()
        self._struct_ndarray_launch_info_by_key: dict[CompiledKernelKeyType, list[tuple[int, int, tuple[str, ...]]]] = (
            {}
        )
        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key: dict[
            CompiledKernelKeyType, list[tuple[int, tuple[str, ...], str, type]]
        ] = {}
        # Launch info for primitives lifted from ``@qd.data_oriented(template_primitives=False)`` template args (see
        # ``bind_data_oriented_runtime_scalars``). Maps key -> list of ``(arg_id, template_arg_idx, attr_chain, kind)``.
        self._runtime_scalar_launch_infos_by_compiled_kernel_key: dict[
            CompiledKernelKeyType, list[tuple[int, int, tuple[str, ...], Literal["f", "i", "u"]]]
        ] = {}
        self._mutable_nd_cached_key: CompiledKernelKeyType | None = None
        self._mutable_nd_cached_val: list[tuple[int, tuple[str, ...]]] = []
        self._tensor_unwrap_indices: tuple[int, ...] | None = None
        impl.on_reset(self._on_reset)

    def ast_builder(self) -> ASTBuilder:
        assert self._kernel_cpp is not None
        return self._kernel_cpp.ast_builder()

    @property
    def compiled_kernel_data_by_key(self) -> dict[CompiledKernelKeyType, CompiledKernelData]:
        """Return compiled kernel data for legacy Genesis launch shortcuts."""
        # FIXME: Remove this shim once Genesis-world has migrated to _compiled_kernel_data_by_key.
        warnings.warn(
            "Kernel.compiled_kernel_data_by_key is deprecated; use _compiled_kernel_data_by_key.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._compiled_kernel_data_by_key

    @property
    def launch_context_buffer_cache(self) -> LaunchContextBufferCache:
        """Return cached launch buffers for legacy Genesis launch shortcuts."""
        # FIXME: Remove this shim once Genesis-world has migrated to _launch_context_buffer_cache.
        warnings.warn(
            "Kernel.launch_context_buffer_cache is deprecated; use _launch_context_buffer_cache.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._launch_context_buffer_cache

    @property
    def current_launch(self) -> KernelLaunchContext:
        """Return the current launch state for legacy Genesis integrations."""
        # FIXME: Remove this shim once Genesis-world has migrated to _current_launch.
        warnings.warn("Kernel.current_launch is deprecated; use _current_launch.", DeprecationWarning, stacklevel=2)
        return self._current_launch

    @property
    def src_ll_cache_observations(self) -> SrcKeyedCacheObservations:
        """Return source-keyed cache observations for legacy Genesis integrations."""
        # FIXME: Remove this shim once Genesis-world has migrated to src_keyed_cache_observations.
        warnings.warn(
            "Kernel.src_ll_cache_observations is deprecated; use src_keyed_cache_observations.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.src_keyed_cache_observations

    @property
    def materialized_kernels(self) -> dict[CompiledKernelKeyType, KernelCxx]:
        """Return compiled kernels for legacy Genesis integrations."""
        # FIXME: Remove this shim once Genesis uses _materialized_kernels.
        warnings.warn(
            "Kernel.materialized_kernels is deprecated; use _materialized_kernels.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._materialized_kernels

    @property
    def arg_metas(self) -> list[ArgMetadata]:
        """Return internal metadata for legacy Genesis integrations."""
        warnings.warn("Kernel.arg_metas is deprecated; use _declared_arg_metas.", DeprecationWarning, stacklevel=2)
        return self._declared_arg_metas

    @property
    def template_slot_locations(self) -> list[int]:
        """Return internal metadata for legacy Genesis integrations."""
        warnings.warn(
            "Kernel.template_slot_locations is deprecated; use _declared_template_slot_locations.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._declared_template_slot_locations

    @property
    def mapper(self) -> KernelSpecializationMapper:
        """Return internal metadata for legacy Genesis integrations."""
        warnings.warn("Kernel.mapper is deprecated; use _mapper.", DeprecationWarning, stacklevel=2)
        return self._mapper

    @mapper.setter
    def mapper(self, value: KernelSpecializationMapper) -> None:
        """Update internal metadata for legacy Genesis reset hooks."""
        warnings.warn("Kernel.mapper is deprecated; use _mapper.", DeprecationWarning, stacklevel=2)
        self._mapper = value

    @property
    def used_py_dataclass_parameters_by_key_enforcing(self) -> dict[CompiledKernelKeyType, set[str]]:
        """Return internal metadata for legacy Genesis integrations."""
        warnings.warn(
            "Kernel.used_py_dataclass_parameters_by_key_enforcing is deprecated; "
            "use _used_py_dataclass_parameters_by_key_enforcing.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._used_py_dataclass_parameters_by_key_enforcing

    @used_py_dataclass_parameters_by_key_enforcing.setter
    def used_py_dataclass_parameters_by_key_enforcing(self, value: dict[CompiledKernelKeyType, set[str]]) -> None:
        """Update internal metadata for legacy Genesis reset hooks."""
        warnings.warn(
            "Kernel.used_py_dataclass_parameters_by_key_enforcing is deprecated; "
            "use _used_py_dataclass_parameters_by_key_enforcing.",
            DeprecationWarning,
            stacklevel=2,
        )
        self._used_py_dataclass_parameters_by_key_enforcing = value

    def reset(self) -> None:
        self.runtime = impl.get_runtime()
        self._materialized_kernels = {}
        self._compiled_kernel_data_by_key = {}
        self._current_launch = KernelLaunchContext()
        self.src_keyed_cache_observations = SrcKeyedCacheObservations()
        self.fe_ll_cache_observations = FeLlCacheObservations()

    def _on_reset(self) -> None:
        """Release cached arguments and launch metadata when the runtime publishes a reset."""
        # Specialization identifiers restart with the mapper; discard their launch metadata together.
        self._mapper = KernelSpecializationMapper(self._declared_arg_metas, self._declared_template_slot_locations)
        self._kernel_cpp = None
        self._used_py_dataclass_parameters_by_key_enforcing.clear()
        self._struct_ndarray_launch_info_by_key.clear()
        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key.clear()
        self._runtime_scalar_launch_infos_by_compiled_kernel_key.clear()
        self._mutable_nd_cached_key = None
        self._mutable_nd_cached_val = []
        self._tensor_unwrap_indices = None
        self._launch_context_buffer_cache = LaunchContextBufferCache()

    def _try_load_fastcache(self, args: tuple[Any, ...], key: "CompiledKernelKeyType") -> set[str] | None:
        """Two-phase fastcache lookup: L1 (source+config, no args) for pruning info, then a narrow args walk over
        those paths for the L2 key, its entry, and the artifact.

        Returns non-None - letting ``materialize`` skip pass 0 - only if all of phase 2 succeeds, artifact load
        included. Pass 0 is what populates pruning info for every called ``@qd.func``, so it can only be skipped when
        pass 1 runs in ``only_parse_function_def`` mode and never enters a callee body; otherwise the build fails
        looking up callee variables in an empty used-set ("Name __qd_... is not defined").

        Stores lookup results in current_launch for fastcache storage after compilation.
        """
        if self.runtime.src_keyed_cache and self.quadrants_callable and self.quadrants_callable.is_pure:
            kernel_source_info, _src = get_source_info_and_src(self.func)
            self._kernel_source_info_cached = kernel_source_info  # reused by materialize / launch_kernel
            self._current_launch.l1_key = src_hasher.make_source_config_key(kernel_source_info)

            # Phase 1: L1 lookup - pruning info only, no args walk yet.
            pruning_paths, cached_graph_do_while_levels = src_hasher.load_pruning_info(self._current_launch.l1_key)
            if pruning_paths is None:
                # ``cache_key_generated`` stays False: it means "fastcache produced a valid L2 args hash", and whether
                # the narrow args walk will succeed isn't known until after the compile.
                return None
            self._current_launch.pruning_paths_from_l1 = pruning_paths

            # Phase 2: narrow args hash + L2 lookup.
            pruned_args_disk_spec_sig = src_hasher.build_pruned_args_disk_spec_sig(
                self._current_launch.raise_on_templated_floats,
                kernel_source_info,
                args,
                self._declared_arg_metas,
                pruning_paths,
            )
            if pruned_args_disk_spec_sig is None:
                # Recognised-but-unsupported tensor-like (Field / MatrixField): leaving ``fast_checksum`` None keeps any
                # L2 entry from being written for this call.
                return None
            self._current_launch.fast_checksum = src_hasher.make_full_cache_key(
                self._current_launch.l1_key, pruned_args_disk_spec_sig
            )
            self.src_keyed_cache_observations.cache_key_generated = True

            cache_value = src_hasher.load(self._current_launch.fast_checksum)
            if cache_value is not None:
                frontend_cache_key = cache_value.frontend_cache_key
                self.src_keyed_cache_observations.cache_validated = True
                prog = impl.get_runtime().prog
                self._compiled_kernel_data_by_key[key] = prog.load_fast_cache(
                    frontend_cache_key,
                    self.func.__name__,
                    prog.config(),
                    prog.get_device_caps(),
                )
                if self._compiled_kernel_data_by_key[key]:
                    self.src_keyed_cache_observations.cache_loaded = True
                    self._used_py_dataclass_parameters_by_key_enforcing[key] = cache_value.used_py_dataclass_parameters
                    # Fast-cache restore skips AST transformation, so rebuild the AST-transformer-produced metadata from
                    # the cache value: nested graph_do_while level table (with the AST-resolved flat C++ arg-id) plus
                    # the per-checkpoint yield_on / user-label tables. Mirrors what `function_def_transformer.py` +
                    # `checkpoint_transformer.py` + `build_While` would have written. L1's copy of the level table is
                    # deliberately not consulted here: it is shared by every specialization, and a `qd.graph_do_while`
                    # inside a `qd.static` branch belongs to only some of them.
                    _cached_levels = cache_value.graph_do_while_levels
                    if _cached_levels:
                        self.graph_do_while_levels = [
                            GraphDoWhileLevel(cond_arg_name=name, parent_id=parent, cond_cpp_arg_id=cpp_arg_id)
                            for name, parent, cpp_arg_id in _cached_levels
                        ]
                        self.graph_do_while_arg = self.graph_do_while_levels[0].cond_arg_name
                    if cache_value.checkpoint_yield_on_args:
                        self.checkpoint_yield_on_args = list(cache_value.checkpoint_yield_on_args)
                        self.checkpoint_yield_on_cpp_arg_ids = list(cache_value.checkpoint_yield_on_cpp_arg_ids)
                        # Pydantic coerces IntEnum -> int at CacheValue construction time, so the raw labels are plain
                        # ints after JSON round-trip. ``checkpoint_user_label_enum_qualnames`` carries the parallel
                        # ``module.ClassQualName.MEMBER`` strings that ``_resolve_intenum_member`` uses to rebuild the
                        # original ``IntEnum`` member -- preserving the documented contract that
                        # ``qd.checkpoint(Stage.X, ...)`` surfaces as ``Stage.X`` (not the raw int) on
                        # ``status.checkpoint``. Older v3 caches predate the qualname column, so we default any missing
                        # slots to ``None`` -> raw-int fallback (the same behaviour they had on v3).
                        raw_labels = list(cache_value.checkpoint_user_labels_by_cp_id)
                        qualnames = list(cache_value.checkpoint_user_label_enum_qualnames) or [None] * len(raw_labels)
                        if len(qualnames) != len(raw_labels):
                            qualnames = [None] * len(raw_labels)
                        self.checkpoint_user_labels_by_cp_id = [
                            src_hasher._resolve_intenum_member(qn, lbl) for qn, lbl in zip(qualnames, raw_labels)
                        ]
                    return cache_value.used_py_dataclass_parameters
            # L2 miss or artifact load failed: report cold, so ``materialize`` runs pass 0 + pass 1 and populates
            # per-callee pruning info. ``fast_checksum`` stays set, so a fresh L2 entry is written after the compile.
            # L1's level table seeds the cold-compile path until the AST transformer repopulates it.
            if cached_graph_do_while_levels and not self.graph_do_while_levels:
                self.graph_do_while_levels = [
                    GraphDoWhileLevel(cond_arg_name=name, parent_id=parent, cond_cpp_arg_id=cpp_arg_id)
                    for name, parent, cpp_arg_id in cached_graph_do_while_levels
                ]
                self.graph_do_while_arg = self.graph_do_while_levels[0].cond_arg_name
            return None

        if self.quadrants_callable and not self.quadrants_callable.is_pure and self.runtime.print_non_pure:
            # The bit in caps should not be modified without updating corresponding test
            # freetext can be freely modified.
            # As for why we are using `print` rather than eg logger.info, it is because this is only printed when
            # qd.init(print_non_pure=..) is True. And it is confusing to set that to True, and see nothing printed.
            print(f"[NOT_PURE] Debug information: not pure: {self.func.__name__}")
        return None

    def materialize(self, key: "CompiledKernelKeyType | None", py_args: tuple[Any, ...], arg_mem_spec_sigs=None):
        if key is None:
            key = (self.func, 0, self.autodiff_mode)
        if key in self._materialized_kernels:
            return

        # Deprecation warning: passing a ``@dataclasses.dataclass`` instance through a ``qd.Template``-annotated kernel
        # parameter was never an intentional Quadrants pattern. It works inadvertently because the template walker
        # happens to handle dataclass-shaped objects, but the supported annotation for a ``@dataclasses.dataclass`` is
        # the dataclass type itself (flat-by-fields path). We fire the warning here, after the ``materialized_kernels``
        # cache-hit early return above, so it only runs on the first compile for each unique specialization signature -
        # zero cost on the steady-state launch hot path. Doubly-decorated objects (``@qd.data_oriented`` over
        # ``@dataclasses.dataclass``) are excluded because that combination is a legitimate pattern routed through the
        # data-oriented path.
        for arg_meta, val in zip(self._declared_arg_metas, py_args):
            ann = arg_meta.annotation
            if ann is not template and type(ann) is not template:
                continue
            if dataclasses.is_dataclass(val) and not isinstance(val, type) and not is_data_oriented(val):
                warnings.warn(
                    f"Kernel {self.func.__qualname__!r} parameter {arg_meta.name!r}: passing a "
                    "@dataclasses.dataclass instance into a qd.Template-annotated kernel parameter was "
                    "never intended to be supported, and only works inadvertently. Use the dataclass type "
                    f"itself as the annotation instead (e.g. `def {self.func.__name__}({arg_meta.name}: "
                    f"{type(val).__name__}, ...)`). In a future release this will become an error.",
                    DeprecationWarning,
                    stacklevel=4,
                )

        if _kernel_coverage_enabled():
            from . import _kernel_coverage  # pylint: disable=import-outside-toplevel

            _kernel_coverage.ensure_field_allocated()

        with self.runtime.compilation_lock:
            if key in self._materialized_kernels:
                return

            self.runtime.materialize()
            used_py_dataclass_parameters = self._try_load_fastcache(py_args, key)
            kernel_name = f"{self.func.__name__}_c{self.kernel_counter}_{key[1]}"
            _logging.trace(f"Materializing kernel {kernel_name} in {self.autodiff_mode}...")

            pruning = Pruning(kernel_used_parameters=used_py_dataclass_parameters)
            range_begin = 0 if used_py_dataclass_parameters is None else 1
            runtime = impl.get_runtime()
            kernel_ctx = KernelCompileContext(self, pruning, key)
            for _pass in range(range_begin, 2):
                kernel_ctx.current_pass = KernelCompilePassContext(_pass)
                if _pass == 0:
                    pruning.pass_0_ran = True
                if _pass >= 1:
                    pruning.enforce()
                tree, ctx = self.get_tree_and_ctx(
                    kernel_compile_context=kernel_ctx,
                    py_args=py_args,
                    template_slot_locations=self._declared_template_slot_locations,
                    arg_mem_spec_sigs=arg_mem_spec_sigs,
                )
                runtime._current_kernel_compile_context = ctx.kernel_compile_context

                if self.autodiff_mode != _NONE:
                    KernelSimplicityASTChecker(self.func).visit(tree)

                quadrants_ast_generator = ASTGenerator(
                    ctx=ctx,
                    kernel_name=kernel_name,
                    current_kernel=self,
                    only_parse_function_def=self._compiled_kernel_data_by_key.get(key) is not None,
                    tree=tree,
                    dump_ast=os.environ.get("QD_DUMP_AST", "") == "1" and _pass == 1,
                )
                quadrants_kernel = impl.get_runtime().prog.create_kernel(
                    quadrants_ast_generator, kernel_name, self.autodiff_mode
                )
                if _pass == 1:
                    assert key not in self._materialized_kernels
                    self._materialized_kernels[key] = quadrants_kernel
                    self._struct_ndarray_launch_info_by_key[key] = kernel_ctx.current_pass.struct_ndarray_launch_info
                    # Both folds bring data_oriented member accesses into the kernel's used-flat-names set, which
                    # dataclass-arg expansion is the only other contributor to. Without them the narrow args hash walks
                    # nothing for a data_oriented arg, and a change of member dtype or value cannot invalidate the cache
                    # entry.
                    pruning.fold_struct_nd_paths(
                        self._struct_ndarray_launch_info_by_key.get(key, []), self._declared_arg_metas
                    )
                    canonicalize_bound_member_paths(
                        py_args,
                        self._declared_arg_metas,
                        pruning.kernel_arg_chain_paths_by_func_id[Pruning.KERNEL_FUNC_ID],
                        kernel_ctx.current_pass.binding_by_member,
                    )
                    pruning.fold_kernel_arg_chain_paths()
                    # Keep these maps empty for kernels without member inputs, avoiding per-key lookups at launch.
                    if kernel_ctx.current_pass.launch_infos_for_root_dataclasses_in_data_oriented:
                        self._launch_infos_for_root_dataclasses_in_data_oriented_by_key[key] = (
                            kernel_ctx.current_pass.launch_infos_for_root_dataclasses_in_data_oriented
                        )
                    runtime_scalar_launch_infos = kernel_ctx.current_pass.runtime_scalar_launch_infos
                    if runtime_scalar_launch_infos:
                        self._runtime_scalar_launch_infos_by_compiled_kernel_key[key] = runtime_scalar_launch_infos
                else:
                    # Propagate used-sets across call edges to a fixpoint (order-independent) before
                    # collapsing flat names to their used prefixes below.
                    pruning.propagate_fixpoint()
                    rebase_used_alias_paths(
                        py_args,
                        self._declared_arg_metas,
                        pruning.used_vars_by_func_id[Pruning.KERNEL_FUNC_ID],
                        pruning.kernel_arg_chain_paths_by_func_id[Pruning.KERNEL_FUNC_ID],
                    )
                    for used_parameters in pruning.used_vars_by_func_id.values():
                        new_used_parameters = set()
                        for param in used_parameters:
                            split_param = param.split("__qd_")
                            for i in range(len(split_param), 1, -1):
                                joined = "__qd_".join(split_param[:i])
                                if joined in new_used_parameters:
                                    break
                                new_used_parameters.add(joined)
                        used_parameters.clear()
                        used_parameters.update(new_used_parameters)
                    self._used_py_dataclass_parameters_by_key_enforcing[key] = pruning.used_vars_by_func_id[
                        Pruning.KERNEL_FUNC_ID
                    ]
                runtime._current_kernel_compile_context = None

            self._maybe_persist_l1_and_set_l2_key(key, py_args)

    def _maybe_persist_l1_and_set_l2_key(self, key: "CompiledKernelKeyType", py_args: tuple[Any, ...]) -> None:
        """Thin delegate to ``src_hasher.persist_l1_and_set_l2_key``; see that function's docstring for behaviour."""
        new_fast_checksum, generated = src_hasher.persist_l1_and_set_l2_key(
            l1_key=self._current_launch.l1_key,
            kernel_source_info=getattr(self, "_kernel_source_info_cached", None),
            used_py_dataclass_parameters=self._used_py_dataclass_parameters_by_key_enforcing.get(key),
            visited_functions=self.visited_functions,
            graph_do_while_levels=[
                (level.cond_arg_name, level.parent_id, level.cond_cpp_arg_id) for level in self.graph_do_while_levels
            ]
            or None,
            pruning_paths_from_l1=self._current_launch.pruning_paths_from_l1,
            fast_checksum=self._current_launch.fast_checksum,
            raise_on_templated_floats=self._current_launch.raise_on_templated_floats,
            py_args=py_args,
            arg_metas=self._declared_arg_metas,
        )
        # Assigned even when ``generated`` is False: that is also how a re-keyed L2 entry comes back.
        self._current_launch.fast_checksum = new_fast_checksum
        if generated:
            self.src_keyed_cache_observations.cache_key_generated = True

    def launch_kernel(
        self,
        key,
        t_kernel: KernelCxx,
        compiled_kernel_data: CompiledKernelData | None,
        *args,
        qd_stream=None,
        _resume_from_checkpoint: int | None = None,
    ) -> Any:
        assert len(args) == len(
            self._declared_arg_metas
        ), f"{len(self._declared_arg_metas)} arguments needed but {len(args)} provided"

        callbacks: list[Callable[[], None]] = []
        launch_ctx = t_kernel.make_launch_context()
        # Special treatment for primitive types is unecessary and detrimental. See
        # 'KernelSpecializationMapper.build_kernel_mem_spec_sig' for details.
        args_hash: "ArgsHash" = (id(t_kernel), *[id(arg) for arg in args])
        # Stale-cache guard for mutable structs containing ndarrays. Frozen dataclass fields cannot be reassigned, so
        # id(struct) in args_hash is already sufficient. For mutable structs, ndarray attributes can change between
        # calls while the struct id stays the same, so we fold the live ndarray id(s) into the hash.
        #
        # The predicate must catch any "host container in which ndarray member references can be reassigned at
        # runtime" case. Non-frozen dataclasses have ``__hash__ is None`` (Python sets it when ``eq=True,
        # frozen=False``), so they hit the first arm. ``@qd.data_oriented`` classes inherit ``object.__hash__`` so the
        # ``__hash__ is None`` check is False for them — we need a separate arm. Without it, ``state.x = other_nd`` on
        # the same data_oriented instance would not invalidate the launch-context cache and the kernel would re-launch
        # against the stale binding.
        #
        # Mutability must be checked across the *entire* attr-chain, not just the top-level arg. With a frozen outer
        # container wrapping a mutable inner container that holds the ndarray (e.g. frozen dataclass -> data_oriented
        # -> ndarray), id(outer) alone does not capture leaf rebinding because the inner container can still reassign
        # ``.x``. So we OR-fold the mutability check across every parent along ``chain`` from the root down to (but
        # excluding) the leaf attribute - see ``chain_has_mutable_container``.
        #
        # ``@qd.data_oriented(stable_members=True)`` opts out of the walk below: the user has promised that ndarray
        # members are never reassigned. It is a launch-time hint only, with no bearing on fastcache keys.
        if key != self._mutable_nd_cached_key:
            if self._struct_ndarray_launch_info_by_key:
                struct_nd_info = self._struct_ndarray_launch_info_by_key.get(key)
                if struct_nd_info:
                    self._mutable_nd_cached_val = [
                        (idx, chain)
                        for _, idx, chain in struct_nd_info
                        if not type(args[idx]).__dict__.get("_qd_stable_members")
                        and chain_has_mutable_container(args, idx, chain)
                    ]
                else:
                    self._mutable_nd_cached_val = []
            else:
                self._mutable_nd_cached_val = []
            self._mutable_nd_cached_key = key
        if self._mutable_nd_cached_val:
            args_hash = (
                *args_hash,
                *(id(self._get_live_container_member(args, idx, chain)) for idx, chain in self._mutable_nd_cached_val),
            )
        if not self._launch_context_buffer_cache.populate_launch_ctx_from_cache(args_hash, launch_ctx):
            launch_ctx_buffer: dict[KernelBatchedArgType, list[tuple]] = defaultdict(list)
            actual_argument_slot = 0
            is_launch_ctx_cacheable = True
            template_num = 0
            i_out = 0
            # `checkpoint_yield_on_cpp_arg_ids` is populated at AST-build time (see
            # `CheckpointTransformer.build_checkpoint_with`); no per-arg name match is needed here. The launch path
            # below forwards the table to the launch context with a single `forward_yield_on_table_to_ctx` call.
            for i_in, val in enumerate(args):
                needed_ = self._declared_arg_metas[i_in].annotation
                if needed_ is template or type(needed_) is template:
                    template_num += 1
                    i_out += 1
                    continue
                if (
                    val is None
                    and self._declared_arg_metas[i_in].optional
                    and type(self._declared_arg_metas[i_in].annotation) is ndarray_type.NdarrayType
                ):
                    # Optional ndarray + None is specialized away at compile time, so it consumes no runtime arg.
                    continue
                # An all-Field dataclass unwraps to zero launch-context slots, so skip _recursive_set_args(). That also
                # skips its provided-is-needed type check, so only shortcut when _qd_all_field is cached True for THIS
                # exact annotation (proof the check already ran and passed for it) - hence the per-annotation id() key.
                _all_field_cache = getattr(val, "_qd_all_field", None)
                if _all_field_cache is not None and getattr(needed_, _FIELDS, None) is not None:
                    _af_hit = _all_field_cache.get(id(needed_))
                    if _af_hit is not None and _af_hit[0] is needed_ and _af_hit[1]:
                        continue
                # `graph_do_while_levels[*].cond_cpp_arg_id` is also populated at AST-build time (see
                # `ASTTransformer.build_While` -> `_resolve_ndarray_kernel_arg_id`), so the launch path forwards it
                # directly below without per-arg name matching here. This uniformly handles bare parameter conditions
                # (`qd.graph_do_while(counter)`) and `@qd.data_oriented` member conditions
                # (`qd.graph_do_while(self.counter)`).
                num_args_, is_launch_ctx_cacheable_ = self._recursive_set_args(
                    self._used_py_dataclass_parameters_by_key_enforcing[key],
                    self._declared_arg_metas[i_in].name,
                    launch_ctx,
                    launch_ctx_buffer,
                    needed_,
                    type(val),
                    val,
                    i_out - template_num,
                    actual_argument_slot,
                    callbacks,
                )
                i_out += num_args_
                is_launch_ctx_cacheable &= is_launch_ctx_cacheable_

            if self._launch_infos_for_root_dataclasses_in_data_oriented_by_key:
                launch_infos = self._launch_infos_for_root_dataclasses_in_data_oriented_by_key.get(key, ())
                for arg_idx, path, flat_name, dataclass_type in launch_infos:
                    dataclass_instance = self._get_live_container_member(args, arg_idx, path)
                    num_args, cacheable = self._recursive_set_args(
                        self._used_py_dataclass_parameters_by_key_enforcing[key],
                        flat_name,
                        launch_ctx,
                        launch_ctx_buffer,
                        dataclass_type,
                        type(dataclass_instance),
                        dataclass_instance,
                        i_out - template_num,
                        actual_argument_slot,
                        callbacks,
                    )
                    i_out += num_args
                    is_launch_ctx_cacheable &= cacheable

            struct_nd_info = self._struct_ndarray_launch_info_by_key.get(key)
            if struct_nd_info:
                self._set_struct_ndarray_args(struct_nd_info, args, launch_ctx_buffer, is_launch_ctx_cacheable)

            # Kernels without registered scalar members skip the per-key lookup.
            if self._runtime_scalar_launch_infos_by_compiled_kernel_key:
                runtime_scalar_launch_infos = self._runtime_scalar_launch_infos_by_compiled_kernel_key.get(key)
                if runtime_scalar_launch_infos:
                    self._set_struct_primitive_args(runtime_scalar_launch_infos, args, launch_ctx_buffer)
                    # Lifted primitives are read fresh from the live object on every launch (that is the whole point),
                    # so the prepared launch context must not be cached under ``args_hash`` (the hash keys on object
                    # id, not primitive value, so a cached context would serve stale values when the user mutates the
                    # member). Marking it non-cacheable keeps this kernel correct at the cost of rebuilding each launch.
                    is_launch_ctx_cacheable = False

            kernel_args_count_by_type = defaultdict(int)
            kernel_args_count_by_type.update(
                {key: len(launch_ctx_args) for key, launch_ctx_args in launch_ctx_buffer.items()}
            )
            self.launch_stats = LaunchStats(kernel_args_count_by_type=kernel_args_count_by_type)

            # All arguments to context in batches to mitigate overhead of calling Python bindings repeatedly.
            # This is essential because calling any pybind11 function is adding ~180ns penalty no matter what.
            # Note that we are allowed to do this because Quadrants Launch Kernel context is storing the input
            # arguments in an unordered list. The actual runtime (gfx, llvm...) will later query this context
            # in correct order.
            if launch_ctx_args := launch_ctx_buffer.get(_FLOAT):
                launch_ctx.set_args_float(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_INT):
                launch_ctx.set_args_int(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_UINT):
                launch_ctx.set_args_uint(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY):
                launch_ctx.set_args_ndarray(*zip(*launch_ctx_args))  # type: ignore
            if launch_ctx_args := launch_ctx_buffer.get(_QD_ARRAY_WITH_GRAD):
                launch_ctx.set_args_ndarray_with_grad(*zip(*launch_ctx_args))  # type: ignore

            if is_launch_ctx_cacheable and args_hash is not None:
                self._launch_context_buffer_cache.cache(t_kernel, args_hash, launch_ctx, launch_ctx_buffer)

        try:
            prog = impl.get_runtime().prog
            if not compiled_kernel_data:
                # Store Quadrants program config and device cap for efficiency because they are used at multiple places
                prog_config = prog.config()
                prog_device_cap = prog.get_device_caps()

                compile_result: CompileResult = prog.compile_kernel(prog_config, prog_device_cap, t_kernel)
                compiled_kernel_data = compile_result.compiled_kernel_data
                if compile_result.cache_hit:
                    self.fe_ll_cache_observations.cache_hit = True
                if self._current_launch.fast_checksum:
                    src_hasher.store(
                        compile_result.cache_key,
                        self._current_launch.fast_checksum,
                        self.visited_functions,
                        self._used_py_dataclass_parameters_by_key_enforcing[key],
                        graph_do_while_levels=[  # type: ignore[reportCallIssue]
                            (level.cond_arg_name, level.parent_id, level.cond_cpp_arg_id)
                            for level in self.graph_do_while_levels
                        ],
                        checkpoint_yield_on_args=list(self.checkpoint_yield_on_args),
                        checkpoint_yield_on_cpp_arg_ids=list(self.checkpoint_yield_on_cpp_arg_ids),
                        checkpoint_user_labels_by_cp_id=list(self.checkpoint_user_labels_by_cp_id),
                    )
                    self.src_keyed_cache_observations.cache_stored = True
            self._current_launch.compiled_kernel_data = compiled_kernel_data
            launch_ctx.use_graph = self.use_graph and _GRAPH_ENABLED
            if self.use_graph and qd_stream is not None:
                raise RuntimeError(
                    "qd_stream is not compatible with graph=True kernels. "
                    "See docs/source/user_guide/streams.md for details."
                )
            for _gdw_level in self.graph_do_while_levels:
                launch_ctx.add_graph_do_while_level(_gdw_level.cond_cpp_arg_id, _gdw_level.parent_id)
            # Single `use_checkpoints` gate around the entire checkpoint-wiring block so non-checkpoint kernels skip
            # both per-launch checks (yield-on table forward + resume_point copy) with one attribute lookup. Matches
            # the equivalent fast-path gate in `__call__`.
            if self.use_checkpoints:
                if self.checkpoint_yield_on_args:
                    _checkpoint_helpers.forward_yield_on_table_to_ctx(self, launch_ctx)
                # `_resume_from_checkpoint` is `None` for fresh launches (host-side default 0 in
                # `LaunchContextBuilder`, which means "run every checkpoint"). When `Kernel.resume` plumbs an int
                # through, copy it onto the launch context so the GraphManager's `launch_cached_graph` memcpys it into
                # the device-side `resume_point` slot instead of clearing to 0. Slice 2 implementation;
                # pre-CUDA-12.4 / non-CUDA backends ignore the value since they don't have a resume_point slot today
                # (slices 4-6 will add an indirect-dispatch equivalent).
                if _resume_from_checkpoint is not None:
                    launch_ctx.resume_from_checkpoint = int(_resume_from_checkpoint)
            stream_handle = qd_stream.handle if qd_stream is not None else 0
            if stream_handle:
                prog.set_current_cuda_stream(stream_handle)
            try:
                prog.launch_kernel(compiled_kernel_data, launch_ctx)
            finally:
                if stream_handle:
                    prog.set_current_cuda_stream(0)
        except Exception as e:
            e = handle_exception_from_cpp(e)
            if impl.get_runtime().print_full_traceback:
                raise e
            raise e from None

        for callback in callbacks:
            callback()

        return_type = self.return_type
        if return_type or self.has_print:
            if qd_stream is not None and self.has_print and not return_type:
                qd_stream.synchronize()
            runtime_ops.sync()

        if not return_type:
            return None
        if len(return_type) == 1:
            return self.construct_kernel_ret(launch_ctx, return_type[0], (0,))
        return tuple([self.construct_kernel_ret(launch_ctx, ret_type, (i,)) for i, ret_type in enumerate(return_type)])

    def construct_kernel_ret(self, launch_ctx: KernelLaunchContextCxx, ret_type: Any, indices: tuple[int, ...]):
        if isinstance(ret_type, CompoundType):
            return ret_type.from_kernel_struct_ret(launch_ctx, indices)
        if ret_type in primitive_types.integer_types:
            if is_signed(cook_dtype(ret_type)):
                return launch_ctx.get_struct_ret_int(indices)
            return launch_ctx.get_struct_ret_uint(indices)
        if ret_type in primitive_types.real_types:
            return launch_ctx.get_struct_ret_float(indices)
        raise QuadrantsRuntimeTypeError(f"Invalid return type on index={indices}")

    @staticmethod
    def _get_live_container_member(args: tuple[Any, ...], template_arg_idx: int, attr_chain: tuple[str, ...]) -> Any:
        """Read a live member through stored attributes and unwrap a Tensor result."""
        obj = args[template_arg_idx]
        for attr_name in attr_chain:
            obj = getattr(obj, attr_name)
        if type(obj) in _TENSOR_WRAPPER_TYPES:
            obj = obj._unwrap()
        return obj

    @staticmethod
    def _set_struct_ndarray_args(
        launch_info: list,
        args: tuple,
        launch_ctx_buffer: dict,
        is_launch_ctx_cacheable: bool,
    ) -> None:
        """Set ndarray kernel args that were pre-declared from struct template fields during compilation."""
        from quadrants.lang._ndarray import Ndarray  # pylint: disable=C0415

        for arg_id, template_arg_idx, attr_chain in launch_info:
            obj = args[template_arg_idx]
            for attr_name in attr_chain:
                obj = getattr(obj, attr_name)
            if type(obj) in _TENSOR_WRAPPER_TYPES:
                obj = obj._unwrap()
            assert isinstance(obj, Ndarray), f"Expected Ndarray at {attr_chain}, got {type(obj)}"
            v_primal = obj.arr
            v_grad = obj.grad.arr if obj.grad else None
            if v_grad is None:
                launch_ctx_buffer[_QD_ARRAY].append((arg_id, v_primal))
            else:
                launch_ctx_buffer[_QD_ARRAY_WITH_GRAD].append((arg_id, v_primal, v_grad))

    @staticmethod
    def _set_struct_primitive_args(
        launch_info: list,
        args: tuple,
        launch_ctx_buffer: dict,
    ) -> None:
        """Read current scalar member values and supply them to their declared kernel inputs.

        Each attribute chain starts at a data-oriented argument. Values are grouped by dtype kind: ``'f'`` for float,
        ``'i'`` for signed int, and ``'u'`` for unsigned int.

        The dtype kind is frozen at first compile (see ``data_oriented_runtime_scalar_binder``). Binding a ``float`` to
        an arg that was lifted as an integer would silently truncate (``int(1.5) == 1``), so that one lossy direction is
        rejected here rather than corrupting the value; the lossless directions (``int``/``bool`` -> float, and ``bool``
        <-> ``int``) still coerce, matching typed-scalar-arg semantics."""
        for arg_id, template_arg_idx, attr_chain, kind in launch_info:
            obj = args[template_arg_idx]
            for attr_name in attr_chain:
                obj = getattr(obj, attr_name)
            if kind == "f":
                launch_ctx_buffer[_FLOAT].append((arg_id, float(obj)))
            else:
                if type(obj) is float:
                    raise TypeError(
                        f"Scalar member '{'.'.join(attr_chain)}' of a data-oriented argument "
                        f"was declared as an integer kernel argument, but is now a "
                        f"float ({obj!r}); coercing it would truncate. Keep the member's type stable across launches, "
                        f"or declare a floating-point dataclass field if fractional values are needed."
                    )
                if kind == "u":
                    launch_ctx_buffer[_UINT].append((arg_id, int(obj)))
                else:
                    launch_ctx_buffer[_INT].append((arg_id, int(obj)))

    def ensure_compiled(self, *py_args: tuple[Any, ...]) -> tuple[Callable, int, AutodiffMode]:
        try:
            instance_id, arg_mem_spec_sigs = self._mapper.build_kernel_mem_spec_sig(
                self._current_launch.raise_on_templated_floats, py_args
            )
        except Exception as e:
            raise type(e)(f"exception while trying to ensure compiled {self.func}:\n{e}") from e
        key = (self.func, instance_id, self.autodiff_mode)
        self.materialize(key=key, py_args=py_args, arg_mem_spec_sigs=arg_mem_spec_sigs)
        mapping_entry = self._mapper._current_mapping_entry
        if mapping_entry is None or not mapping_entry.references_frozen:
            freeze_used_container_references(
                py_args,
                self._declared_arg_metas,
                self._used_py_dataclass_parameters_by_key_enforcing[key],
                self._runtime_scalar_launch_infos_by_compiled_kernel_key.get(key, ()),
            )
            if mapping_entry is not None:
                mapping_entry.references_frozen = True
        return key

    # For small kernels (< 3us), the performance can be pretty sensitive to overhead in __call__
    # Thus this part needs to be fast. (i.e. < 3us on a 4 GHz x64 CPU)
    @_shell_pop_print
    def __call__(self, *py_args, **kwargs) -> Any:
        qd_stream = kwargs.pop("qd_stream", None)
        # `use_checkpoints` is the kernel-construction-time flag set by `@qd.kernel(graph=True, checkpoints=True)`. The
        # `_qd_from_checkpoint` kwarg can only be injected by `QuadrantsCallable.resume()`, which is the user-facing
        # entry that requires `use_checkpoints=True`. So for the dominant (non-checkpoint) launch path we can skip the
        # entire resume-cookie / GraphStatus surface with a single attribute lookup, keeping per-launch overhead in line
        # with `main`. The same single gate also guards the post-launch `maybe_build_graph_status` branch.
        if self.use_checkpoints:
            # Pop the resume cookie before anything else touches kwargs -- the AST mapper sees user parameter names
            # only, so a stray `from_checkpoint=` would raise "unexpected kwarg". `_resume_from_checkpoint` is the
            # resolved cp_id to copy into the device-side `resume_point` slot before launch; `None` means "fresh start,
            # reset to 0". Plumbed via `Kernel.resume()` only; users do not pass this directly.
            _resume_from_checkpoint = kwargs.pop("_qd_from_checkpoint", None)
            # `validate_resume_cookie` only does work when a resume cookie was actually passed; skip the function call
            # entirely otherwise so the dominant non-resume call path stays clear of the checkpoint helpers.
            if _resume_from_checkpoint is not None:
                _checkpoint_helpers.validate_resume_cookie(self, _resume_from_checkpoint)
        else:
            _resume_from_checkpoint = None
        if qd_stream is not None and self.autodiff_mode != _NONE:
            raise RuntimeError(
                "qd_stream is not compatible with autodiff kernels. Streams cannot be used with "
                "reverse-mode or forward-mode differentiation."
            )
        if qd_stream is not None and self.runtime.target_tape:
            raise RuntimeError(
                "qd_stream is not compatible with autograd Tape. Launch the kernel outside the Tape "
                "context, or omit qd_stream."
            )
        config = impl.current_cfg()

        self._current_launch = KernelLaunchContext(raise_on_templated_floats=config.raise_on_templated_floats)
        py_args = self.fuse_args(
            is_func=False, is_pyfunc=False, py_args=py_args, kwargs=kwargs, kernel_compile_context=None
        )
        # Tensor-wrapper unwrap. Canonicalize ``qd.Tensor`` slots, plus wrapper positions discovered on
        # the first launch, before the autograd tape and identity-keyed caches observe the arg tuple.
        #
        # PERF: On first call, record the candidate arg positions. On subsequent calls, skip entirely (empty
        # candidates) or type-check only the cached positions (no full-arg scan). For a kernel with 30 args and 1
        # Tensor, this reduces per-call type checks from 30 to 1.
        #
        # ``qd.Tensor`` slots may alternate wrappers, ``None``, and bare impls, so annotation positions remain
        # candidates even when the first value is not wrapped. Other annotations retain first-call discovery. The
        # template mapper enforces a fixed arg count, so cached indices cannot go out of bounds.
        if _tensor_wrapper._any_tensor_constructed:  # pyright: ignore[reportOptionalMemberAccess]
            _indices = self._tensor_unwrap_indices
            if _indices is None:
                _indices = tuple(
                    i
                    for i, (a, m) in enumerate(zip(py_args, self._declared_arg_metas))
                    if type(a) in _TENSOR_WRAPPER_TYPES or m.annotation is _TensorClass
                )
                self._tensor_unwrap_indices = _indices
            if _indices:
                py_args_l = None
                for i in _indices:
                    _arg = py_args[i]
                    if type(_arg) in _TENSOR_WRAPPER_TYPES:
                        if py_args_l is None:
                            py_args_l = list(py_args)
                        py_args_l[i] = _arg._impl
                if py_args_l is not None:
                    py_args = tuple(py_args_l)

        # Reject calls using graph=True with unsupported autodiff modes before FwdMode / Tape record the call.
        # When called inside a `with Tape(...)` block, this check runs inside that context, but before the tape records
        # the kernel call. This check also runs for kernel calls outside a tape.
        if self.use_graph and (
            # Reject a kernel already in an autodiff mode. grad_replaced skips recording this call, but does not
            # reset an autodiff mode already set on the kernel.
            self.autodiff_mode != _NONE
            or (
                # A gradient-handling wrapper skips automatic recording of inner calls. Check the active autodiff
                # contexts only when no such wrapper is handling this call.
                not self.runtime.grad_replaced
                and (
                    # Reject an active FwdMode context or a tape with validation enabled. Check that target_tape
                    # exists before accessing validation; an ordinary tape with validation=False remains allowed.
                    self.runtime.fwd_mode_manager
                    or (self.runtime.target_tape and self.runtime.target_tape.validation)
                )
            )
        ):
            raise RuntimeError(
                "graph=True kernels do not support qd.ad.FwdMode or qd.ad.Tape(validation=True). "
                "Only reverse-mode autodiff, via .grad() or qd.ad.Tape, is supported for graph=True kernels."
            )

        # Transform the primal kernel to forward mode grad kernel
        # then recover to primal when exiting the forward mode manager
        if self.runtime.fwd_mode_manager and not self.runtime.grad_replaced:
            # TODO: if we would like to compute 2nd-order derivatives by forward-on-reverse in a nested context manager
            # fashion, i.e., a `Tape` nested in the `FwdMode`, we can transform the kernels with
            # `mode_original == AutodiffMode.REVERSE` only, to avoid duplicate computation for 1st-order derivatives.
            self.runtime.fwd_mode_manager.insert(self)

        # Both the class kernels and the plain-function kernels are unified now. In both cases, |self.grad| is another
        # Kernel instance that computes the gradient. For class kernels, args[0] is always the kernel owner.

        # No need to capture grad kernels because they are already bound with their primal kernels
        if self.autodiff_mode in (_NONE, _VALIDATION) and self.runtime.target_tape and not self.runtime.grad_replaced:
            self.runtime.target_tape.insert(self, py_args)

        if self.autodiff_mode != _NONE and impl.current_cfg().opt_level < 1:
            raise QuadrantsRuntimeError(
                "Automatic differentiation requires opt_level >= 1. Initialize Quadrants with qd.init(opt_level=1)."
            )

        key = self.ensure_compiled(*py_args)  # type: ignore[arg-type]
        self._current_launch.compiled_kernel_key = key
        kernel_cpp = self._materialized_kernels[key]
        compiled_kernel_data = self._compiled_kernel_data_by_key.get(key, None)
        self._current_launch.launch_observations.found_kernel_in_materialize_cache = compiled_kernel_data is not None
        # Hot-path fast lane: for non-checkpoint kernels (`use_checkpoints=False`), skip every piece of checkpoint
        # plumbing -- no label translation, no extra kwarg on `launch_kernel`, no post-launch GraphStatus build. This
        # restores per-launch overhead to parity with `main` for the overwhelming majority of kernels (~120k launches/s
        # on field-CPU benchmarks; every Python-frame nanosecond here shows up as 1-4% on small envs).
        if not self.use_checkpoints:
            ret = self.launch_kernel(key, kernel_cpp, compiled_kernel_data, *py_args, qd_stream=qd_stream)
            if compiled_kernel_data is None:
                assert self._current_launch.compiled_kernel_data is not None
                self._compiled_kernel_data_by_key[key] = self._current_launch.compiled_kernel_data
            return ret
        # Checkpoint-enabled slow path: translate the user-supplied `from_checkpoint=` label into the dense,
        # source-order internal cp_id the runtime uses. Translation happens here (after `ensure_compiled`) because
        # `checkpoint_user_labels_by_cp_id` is populated during AST processing inside `ensure_compiled`.
        if _resume_from_checkpoint is not None:
            _resume_from_checkpoint = _checkpoint_helpers.translate_user_label_to_internal_cp_id(
                self, _resume_from_checkpoint
            )
        # Only forward `_resume_from_checkpoint` when the caller actually supplied one (i.e. via `Kernel.resume(...)`).
        # Otherwise omit the kwarg entirely so subclasses / monkeypatches of `launch_kernel` that pre-date this kwarg
        # keep working unmodified. The host-side default in `LaunchContextBuilder` is 0 ("run every checkpoint"), which
        # matches the `None` semantics in `launch_kernel`.
        if _resume_from_checkpoint is None:
            ret = self.launch_kernel(
                key,
                kernel_cpp,
                compiled_kernel_data,
                *py_args,
                qd_stream=qd_stream,
            )
        else:
            ret = self.launch_kernel(
                key,
                kernel_cpp,
                compiled_kernel_data,
                *py_args,
                qd_stream=qd_stream,
                _resume_from_checkpoint=_resume_from_checkpoint,
            )
        if compiled_kernel_data is None:
            assert self._current_launch.compiled_kernel_data is not None
            self._compiled_kernel_data_by_key[key] = self._current_launch.compiled_kernel_data
        # Surface a GraphStatus for kernels with `qd.checkpoint(yield_on=...)` so the host can drive the qipc-style
        # re-entrant loop. Kernels without yield-capable checkpoints get `ret` (typically `None`) passed through;
        # short-circuit the helper call so the hot non-checkpoint path doesn't even enter the Python frame.
        if self.checkpoint_yield_on_args:
            return _checkpoint_helpers.maybe_build_graph_status(self, ret)
        return ret
