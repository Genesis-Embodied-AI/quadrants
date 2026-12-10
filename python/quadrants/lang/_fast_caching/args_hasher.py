import dataclasses
import enum
import functools
import numbers
import time
from typing import Any, Mapping, Sequence, TypeAlias, cast

import numpy as np

from quadrants import _logging, _tensor_wrapper
from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES
from quadrants._tensor_wrapper import Tensor as _TensorWrapper
from quadrants.lang._container_aliases import get_container_alias_key
from quadrants.lang._kernel_types import SpecSigTarget
from quadrants.types import primitive_types
from quadrants.types.annotations import Template
from quadrants.types.ndarray_type import NdarrayType

from .._final.final_class_identity import UncacheableFinalValueError
from .._final.final_constant_values import get_final_value_spec_sig
from .._final.final_dataclass_fields import final_field_names
from .._name_utils import create_flat_name
from .._ndarray import Ndarray, ScalarNdarray
from .._quadrants_callable import BoundQuadrantsCallable, QuadrantsCallable
from .._runtime_typing.types import DeferredMemberType, RuntimeDataclassSchema
from ..field import ScalarField
from ..kernel_arguments import ArgMetadata
from ..matrix import MatrixField, MatrixNdarray, VectorNdarray
from ..util import is_data_oriented, is_dataclass_instance, uses_template_primitives
from .hash_utils import hash_iterable_strings

_FIELD_TYPES = (ScalarField, MatrixField)

try:
    import torch

    torch_type = torch.Tensor
except ImportError:
    torch_type = ()


g_num_calls = 0
g_num_args = 0
g_hashing_time = 0
g_disk_spec_sig_time = 0
g_num_ignored_calls = 0


OuterDataclassSchemasInDataOrientedArgs: TypeAlias = Sequence[tuple[int, tuple[str, ...], type[RuntimeDataclassSchema]]]
LaunchArgSchemaByIndexAndPath: TypeAlias = Mapping[tuple[str, ...], type[RuntimeDataclassSchema]]


# arg_meta used when walking the children of a ``@qd.data_oriented(template_primitives=False)`` object. Its annotation
# is non-Template (so primitive members contribute their *type* only, not their value, since they are lifted to runtime
# scalar args rather than baked into the kernel) and non-Tensor (so a stray ``qd.field`` child still triggers the
# warn-and-disable path, exactly as for a normal data_oriented object).
_NON_TEMPLATE_CHILD_META = ArgMetadata(None, "")


# Returned by ``build_argument_disk_spec_sig`` when a value cannot be safely hashed (unsupported tensor-like type, or an
# unrecognised type at a kernel-read path). Every container walker has to propagate it upward: fastcache is then off for
# the whole call and the caller writes the diagnostic.
class _FailFastcache:
    """Singleton sentinel; identity-compared."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance


_FAIL_FASTCACHE = _FailFastcache()


class FastcacheSkip(enum.Enum):
    """Why fastcache does not apply to this call."""

    FIELD_VIA_TENSOR = "field_via_tensor"
    WARN = "warn"


# Set when the skip is worth warning about, as opposed to a ``Field`` arriving through a ``qd.Tensor`` annotation, which
# is a normal silent path. Reset at the start of each ``build_arguments_disk_spec_sig`` call.
_should_warn = False


# ``type(v).__qualname__`` strings already warned about, so a hot launch loop reports an unrecognised type once instead
# of thousands of times.
_warned_unknown_types: set[str] = set()

# ``module.Class.name`` of kernel-read ``cached_property`` attributes already warned about.
_warned_cached_properties: set[str] = set()


def reset_unknown_type_warn_state() -> None:
    """Clear the once-per-process warned sets, so tests can check the warnings."""
    _warned_unknown_types.clear()
    _warned_cached_properties.clear()


def _mark_warn_if_not_tensor_annotation(arg_meta: ArgMetadata | None) -> None:
    """Flag that a warning is needed if the Field didn't arrive through a qd.Tensor annotation."""
    global _should_warn  # pylint: disable=global-statement
    if arg_meta is not None and arg_meta.annotation is not _TensorWrapper:
        _should_warn = True


def _mark_should_warn() -> None:
    global _should_warn  # pylint: disable=global-statement
    _should_warn = True


def _fail_unknown_type(obj: object, index_and_path: tuple[str, ...]) -> _FailFastcache:
    """Disable fastcache for the call when an unrecognised type appears at a kernel-read path.

    Neither alternative is safe: a ``__qualname__`` fallback captures type identity only, and so hides a
    value-affecting change, while skipping the value lets a codegen-affecting one escape the key entirely. See
    ``docs/source/user_guide/fastcache.md`` "Pruning-driven argument hashing".
    """
    t = type(obj)
    qualname = f"{getattr(t, '__module__', '')}.{getattr(t, '__qualname__', t.__name__)}"
    if qualname not in _warned_unknown_types:
        _warned_unknown_types.add(qualname)
        _logging.warn(
            f"[FASTCACHE][UNKNOWN_TYPE] Unrecognised type {qualname} reached at kernel-read path {index_and_path}. "
            f"Fastcache is disabled for this call. Add explicit handling for this type to "
            f"``quadrants/lang/_fast_caching/args_hasher.py::build_argument_disk_spec_sig``, or refactor the kernel "
            f"so it does not read this member."
        )
    _mark_should_warn()
    return _FAIL_FASTCACHE


def _child_flat(parent_flat: str | None, child_name: str) -> str | None:
    """Compute the flat name a kernel parameter would have if it pointed at this container's child.

    ``state`` + ``x`` -> ``__qd_state__qd_x``; ``state.dofs`` + ``x`` -> ``__qd_state__qd_dofs__qd_x``. A ``None``
    ``parent_flat`` means no path info is available, and propagates so the caller walks the child unconditionally.
    """
    if parent_flat is None:
        return None
    return create_flat_name(parent_flat, child_name)


def _is_path_used(pruning_paths: set[str] | None, child_flat: str | None) -> bool:
    """Return True if a child at ``child_flat`` should be hashed. Unknown (``None``) means hash it.

    Membership of the child alone also decides whether to descend into it: ``Kernel.materialize``'s
    prefix-expansion step puts every ancestor of a used leaf in the set.
    """
    if pruning_paths is None or child_flat is None:
        return True
    return child_flat in pruning_paths


def _get_used_properties(
    index_and_path: tuple[str, ...], obj: object, parent_flat: str | None, pruning_paths: set[str] | None
) -> list[str] | _FailFastcache:
    """Names of the properties of ``obj`` the kernel reads, sorted so the key is stable."""
    seen: set[str] = set()
    used = []
    for class_ in type(obj).__mro__:
        for name, attr in class_.__dict__.items():
            # The first definition along the MRO is the one ``getattr`` resolves, so a subclass override wins.
            if name in seen:
                continue
            seen.add(name)
            if not isinstance(attr, (property, functools.cached_property)):
                continue
            if not _is_path_used(pruning_paths, _child_flat(parent_flat, name)):
                continue
            if isinstance(attr, functools.cached_property):
                qualname = f"{type(obj).__module__}.{type(obj).__qualname__}.{name}"
                if qualname not in _warned_cached_properties:
                    _warned_cached_properties.add(qualname)
                    _logging.warn(
                        f"[FASTCACHE][CACHED_PROPERTY] Kernel reads functools.cached_property {qualname} at path "
                        f"{index_and_path + (name,)}, which fastcache does not support. "
                        f"Fastcache is disabled for this call. "
                        f"Use @property instead."
                    )
                _mark_should_warn()
                return _FAIL_FASTCACHE
            used.append(name)
    return sorted(used)


def _build_used_property_disk_spec_sigs(
    raise_on_templated_floats: bool,
    index_and_path: tuple[str, ...],
    obj: object,
    pruning_paths: set[str] | None,
    parent_flat: str | None,
    launch_arg_schema_by_index_and_path: LaunchArgSchemaByIndexAndPath | None = None,
) -> list[str] | _FailFastcache:
    """Represents names and values of used properties as a string."""
    names = _get_used_properties(index_and_path, obj, parent_flat, pruning_paths)
    if isinstance(names, _FailFastcache):
        return _FAIL_FASTCACHE
    member_disk_spec_sigs = []
    for name in names:
        child_index_and_path = index_and_path + (name,)
        try:
            value = getattr(obj, name)
        except Exception as e:  # pylint: disable=broad-exception-caught
            _logging.warn(
                f"[FASTCACHE][PROPERTY_RAISED] Property at kernel-read path {child_index_and_path} raised {e!r} "
                f"while computing the fastcache key. Fastcache is disabled for this call."
            )
            _mark_should_warn()
            return _FAIL_FASTCACHE
        # Properties are always baked into the kernel, even with ``template_primitives=False``, so their value is in the
        # key.
        disk_spec_sig = build_argument_disk_spec_sig(
            raise_on_templated_floats,
            child_index_and_path,
            value,
            ArgMetadata(Template, ""),
            pruning_paths,
            _child_flat(parent_flat, name),
            launch_arg_schema_by_index_and_path,
        )
        if disk_spec_sig is _FAIL_FASTCACHE:
            return _FAIL_FASTCACHE
        member_disk_spec_sigs.append(f"{name}: {disk_spec_sig}")
    return member_disk_spec_sigs


def build_dataclass_disk_spec_sig(
    raise_on_templated_floats: bool,
    index_and_path: tuple[str, ...],
    arg: Any,
    schema: type[RuntimeDataclassSchema],
    pruning_paths: set[str] | None = None,
    parent_flat: str | None = None,
    launch_arg_schema_by_index_and_path: LaunchArgSchemaByIndexAndPath | None = None,
) -> str | _FailFastcache:
    """Hash a dataclass using its inferred schema and the fields selected by `pruning_paths` (when given).

    Return `_FAIL_FASTCACHE` if a visited value cannot produce a disk specialization signature.
    """
    if is_data_oriented(arg):
        raise TypeError("A class cannot be both a Python dataclass and data-oriented.")
    final_names = final_field_names(schema)
    member_disk_spec_sigs = []
    for field in dataclasses.fields(schema):
        child_value = getattr(arg, field.name)
        if isinstance(field.type, DeferredMemberType):
            if _is_path_used(pruning_paths, _child_flat(parent_flat, field.name)):
                return _FAIL_FASTCACHE
            continue
        if field.name in final_names:
            # ``get_final_value_spec_sig`` rather than ``build_argument_disk_spec_sig``: the latter has no
            # bare-``str`` case, so a ``Final[str]`` would disable fastcache for the whole arg. Included even when
            # ``pruning_paths`` does not mention the field - the value is baked into the generated code, so a key that
            # omits it could serve a kernel baked with a different constant.
            try:
                final_disk_spec_sig = get_final_value_spec_sig(child_value, spec_sig_target=SpecSigTarget.DISK)
            except UncacheableFinalValueError:
                return _FAIL_FASTCACHE

            member_disk_spec_sigs.append(f"{field.name}: (final) = {final_disk_spec_sig}")
            continue
        child_flat = _child_flat(parent_flat, field.name)
        if not _is_path_used(pruning_paths, child_flat):
            continue
        # Compile unsupported nesting so the attribute check reports it instead of loading an old artifact.
        if is_data_oriented(child_value):
            return _FAIL_FASTCACHE

        disk_spec_sig = build_argument_disk_spec_sig(
            raise_on_templated_floats,
            index_and_path + (field.name,),
            child_value,
            ArgMetadata(field.type, field.name),
            pruning_paths,
            child_flat,
            launch_arg_schema_by_index_and_path,
        )
        if disk_spec_sig is _FAIL_FASTCACHE:
            if isinstance(child_value, _FIELD_TYPES) and field.type is not _TensorWrapper:
                _mark_should_warn()
            return _FAIL_FASTCACHE
        if id(field.type) in primitive_types.type_ids:
            disk_spec_sig = f"{field.type}:{disk_spec_sig}"
        member_disk_spec_sigs.append(f"{field.name}: ({disk_spec_sig})")
    return "[" + ",".join(member_disk_spec_sigs) + "]"


def _is_template(arg_meta: ArgMetadata | None) -> bool:
    if arg_meta is None:
        return False
    annot = arg_meta.annotation
    return annot is Template or isinstance(annot, Template)


def _get_array_grad_tag(py_array: "Ndarray | np.ndarray | torch.Tensor", arg_meta: ArgMetadata | None) -> str:
    """Encode the annotation's gradient requirement, inferring it from the object when unspecified."""
    needs_grad = None
    if arg_meta is not None and isinstance(arg_meta.annotation, NdarrayType):
        needs_grad = arg_meta.annotation.needs_grad
    if needs_grad is None:
        if isinstance(py_array, Ndarray):
            needs_grad = py_array.grad is not None
        elif isinstance(py_array, torch_type):
            needs_grad = py_array.requires_grad
        else:
            needs_grad = False
    return "-g" if needs_grad else ""


def build_argument_disk_spec_sig(
    raise_on_templated_floats: bool,
    index_and_path: tuple[str, ...],
    obj: object,
    arg_meta: ArgMetadata | None,
    pruning_paths: set[str] | None = None,
    parent_flat: str | None = None,
    launch_arg_schema_by_index_and_path: LaunchArgSchemaByIndexAndPath | None = None,
) -> str | _FailFastcache:
    """Convert ``obj`` into a deterministic string that contributes to the fastcache key.

    Returns ``_FAIL_FASTCACHE`` for a value that cannot be safely hashed, which callers must propagate upward to
    disable fastcache for the whole call.

    Parameters:
      - ``arg_meta``: non-``None`` only for top-level kernel args and for ``@qd.data_oriented`` members. Determines
        whether primitive values are baked into the cache key (template-position primitives and all primitive members
        of data-oriented containers).
      - ``pruning_paths``: kernel-accessed flat names from the L1 cache. When provided, the container walkers descend
        only into children whose flat name is in the set - a path the kernel cannot read cannot affect codegen. See
        ``docs/source/user_guide/fastcache.md`` "Pruning-driven argument hashing".
      - ``parent_flat``: flat-name prefix for ``obj``'s children (e.g. ``__qd_self``), used to build those names.
    """
    # ``Kernel.__call__`` unwraps ``qd.Tensor`` for positional / keyword args, but the walkers below reach struct fields
    # by raw ``getattr``, so a wrapper stored as a field arrives here un-stripped.
    #
    # PERF-CRITICAL: the ``_any_tensor_constructed`` guard keeps this free for programs that use no ``qd.Tensor``, and
    # the ``type(obj) in ...`` test is a pointer comparison rather than an MRO walk. Don't switch it to isinstance.
    if (
        _tensor_wrapper._any_tensor_constructed and type(obj) in _TENSOR_WRAPPER_TYPES
    ):  # pyright: ignore[reportOptionalMemberAccess]
        obj = obj._unwrap()  # pyright: ignore[reportAttributeAccessIssue]
    if arg_meta is not None and hasattr(arg_meta.annotation, "_qd_tuple_plan"):
        # Import lazily because tuple inference also uses argument hashing.
        from .tuple_hasher import (
            build_tuple_disk_spec_sig,  # pylint: disable=import-outside-toplevel
        )

        return build_tuple_disk_spec_sig(obj, arg_meta.name, raise_on_templated_floats)

    arg_type = type(obj)
    _layout = getattr(obj, "_qd_layout", None)
    _layout_tag = "" if _layout is None else f"-L{_layout!r}"
    # The grad tags below are not cosmetic: ``insert_ndarray_param`` bakes grad-presence into the parameter struct
    # layout, so two ndarrays alike but for ``needs_grad`` must hash distinctly or the artifact is launched against a
    # slot of the other shape (silent miscomputation or OOB).
    if isinstance(obj, ScalarNdarray):
        _grad_tag = _get_array_grad_tag(obj, arg_meta)
        return f"[nd-{obj.dtype}-{len(obj.shape)}{_layout_tag}{_grad_tag}]"  # type: ignore[arg-type]
    if isinstance(obj, VectorNdarray):
        _grad_tag = _get_array_grad_tag(obj, arg_meta)
        return f"[ndv-{obj.n}-{obj.dtype}-{len(obj.shape)}{_layout_tag}{_grad_tag}]"  # type: ignore[arg-type]
    if isinstance(obj, ScalarField):
        # disabled for now, because we need to think about how to handle field offset
        # etc
        # TODO: think about whether there is a way to include fields
        _mark_warn_if_not_tensor_annotation(arg_meta)
        return _FAIL_FASTCACHE
    if isinstance(obj, MatrixNdarray):
        _grad_tag = _get_array_grad_tag(obj, arg_meta)
        return f"[ndm-{obj.m}-{obj.n}-{obj.dtype}-{len(obj.shape)}{_layout_tag}{_grad_tag}]"  # type: ignore[arg-type]
    if isinstance(obj, torch_type):
        # Tag both cases so neither can load an older artifact whose key omitted gradient state.
        _grad_tag = _get_array_grad_tag(obj, arg_meta) or "-g0"
        return f"[pt-{obj.dtype}-{obj.ndim}{_grad_tag}]"  # type: ignore
    if isinstance(obj, np.ndarray):
        _grad_tag = _get_array_grad_tag(obj, arg_meta)
        return f"[np-{obj.dtype}-{obj.ndim}{_grad_tag}]"
    if isinstance(obj, MatrixField):
        # disabled for now, because we need to think about how to handle field offset
        # etc
        # TODO: think about whether there is a way to include fields
        _mark_warn_if_not_tensor_annotation(arg_meta)
        return _FAIL_FASTCACHE
    if is_dataclass_instance(obj):
        # Hash only with schemas supplied by discovery or argument metadata.
        schema = (
            launch_arg_schema_by_index_and_path.get(index_and_path)
            if launch_arg_schema_by_index_and_path is not None
            else None
        )
        if schema is None and arg_meta is not None:
            ann = arg_meta.annotation
            if isinstance(ann, type) and dataclasses.is_dataclass(ann):
                # Argument metadata already carries an inferred schema at this boundary.
                schema = cast(type[RuntimeDataclassSchema], ann)
        if len(index_and_path) == 1:
            assert schema is not None, "Direct dataclass arguments require an inferred schema"
        if schema is None:
            return _FAIL_FASTCACHE
        return build_dataclass_disk_spec_sig(
            raise_on_templated_floats,
            index_and_path,
            obj,
            schema,
            pruning_paths,
            parent_flat,
            launch_arg_schema_by_index_and_path,
        )
    if is_data_oriented(obj):
        # Narrowed by pruning info: a member the kernel cannot read cannot affect codegen, so it stays out of the key.
        child_disk_spec_sigs = ["da"]
        try:
            _asdict = getattr(obj, "_asdict")
            _dict = _asdict()
        except AttributeError:
            _dict = obj.__dict__
        # A normal @qd.data_oriented bakes primitive members into the kernel (value in the cache key); one declared
        # with template_primitives=False lifts them to runtime args (type only - value must NOT enter the key, or it
        # would recompile on every value change, defeating the feature). Decide per object, since the flag is per class.
        child_meta = ArgMetadata(Template, "") if uses_template_primitives(obj) else _NON_TEMPLATE_CHILD_META
        for k, v in _dict.items():
            # ``QuadrantsCallable.__get__`` stashes bound callables on ``instance.__dict__``; they are not data.
            v_type = type(v)
            if v_type is QuadrantsCallable or v_type is BoundQuadrantsCallable:
                continue
            child_flat = _child_flat(parent_flat, k)
            if not _is_path_used(pruning_paths, child_flat):
                continue
            child_disk_spec_sig = build_argument_disk_spec_sig(
                raise_on_templated_floats,
                (*index_and_path, k),
                v,
                child_meta,
                pruning_paths,
                child_flat,
                launch_arg_schema_by_index_and_path,
            )
            if child_disk_spec_sig is _FAIL_FASTCACHE:
                return _FAIL_FASTCACHE
            child_disk_spec_sigs.append(f"{k}: {child_disk_spec_sig}")
        property_disk_spec_sigs = _build_used_property_disk_spec_sigs(
            raise_on_templated_floats,
            index_and_path,
            obj,
            pruning_paths,
            parent_flat,
            launch_arg_schema_by_index_and_path,
        )
        if isinstance(property_disk_spec_sigs, _FailFastcache):
            return _FAIL_FASTCACHE
        child_disk_spec_sigs.extend(property_disk_spec_sigs)
        return ", ".join(child_disk_spec_sigs)
    if issubclass(arg_type, (numbers.Number, np.number)):
        if _is_template(arg_meta):
            if raise_on_templated_floats and isinstance(obj, float):
                raise ValueError("Floats should not be used in template parameters.")
            # cache value too
            return f"{arg_type}={obj}"
        return str(arg_type)
    if arg_type is np.bool_:
        # np is deprecating bool. Treat specially/carefully
        if _is_template(arg_meta):
            # cache value too
            return f"np.bool_={obj}"
        return "np.bool_"
    if isinstance(obj, enum.Enum):
        return f"enum-{obj.name}-{obj.value}"
    if obj is None:
        # ``None`` is a singleton, so its type fully determines its value and a constant tag is a complete cache key.
        return "None"
    return _fail_unknown_type(obj, index_and_path)


# FIXME: Remove this compatibility alias once Genesis has been upgraded to remove its monkey patch.
stringify_obj_type = build_argument_disk_spec_sig


def build_arguments_disk_spec_sig(
    raise_on_templated_floats: bool,
    args: Sequence[Any],
    arg_metas: Sequence[ArgMetadata | None],
    pruning_paths: set[str] | None = None,
    outer_dataclass_schemas_in_data_oriented_args: OuterDataclassSchemasInDataOrientedArgs = (),
) -> str | FastcacheSkip:
    """Return the args hash string, or a ``FastcacheSkip`` explaining why hashing failed.

    ``pruning_paths`` are the kernel-accessed flat names from the L1 cache; children outside the set are skipped, so
    an opaque-typed member cannot affect the key unless the kernel reads it. A skip is always reported: the caller
    logs ``[INVALID_FUNC]`` for ``FastcacheSkip.WARN``, and unrecognised types also warn from ``_fail_unknown_type``.
    """
    global g_num_calls, g_num_args, g_hashing_time, g_disk_spec_sig_time, g_num_ignored_calls, _should_warn  # pylint: disable=global-statement
    _should_warn = False
    g_num_calls += 1
    g_num_args += len(args)
    launch_arg_schema_by_index_and_path = {
        (str(index), *path): schema for index, path, schema in outer_dataclass_schemas_in_data_oriented_args
    }
    arg_disk_spec_sigs = [repr(get_container_alias_key(args))]
    if len(args) != len(arg_metas):
        raise RuntimeError(
            f"Number of args passed in {len(args)} doesnt match number of declared args {len(arg_metas)}"
        )
    for i_arg, arg in enumerate(args):
        start = time.time()
        arg_meta = arg_metas[i_arg]
        # Root flat name carries no ``__qd_`` prefix, matching ``pruning.used_vars_by_func_id``.
        top_flat = arg_meta.name if arg_meta is not None else None
        arg_disk_spec_sig = build_argument_disk_spec_sig(
            raise_on_templated_floats,
            (str(i_arg),),
            arg,
            arg_meta,
            pruning_paths,
            top_flat,
            launch_arg_schema_by_index_and_path,
        )
        g_disk_spec_sig_time += time.time() - start
        if isinstance(arg_disk_spec_sig, _FailFastcache):
            g_num_ignored_calls += 1
            return FastcacheSkip.WARN if _should_warn else FastcacheSkip.FIELD_VIA_TENSOR
        arg_disk_spec_sigs.append(arg_disk_spec_sig)
    start = time.time()
    res = hash_iterable_strings(arg_disk_spec_sigs)
    g_hashing_time += time.time() - start
    return res


def dump_stats() -> None:
    print("args hasher dump stats")
    print("total calls", g_num_calls)
    print("ignored calls", g_num_ignored_calls)
    print("total args", g_num_args)
    print("hashing time", g_hashing_time)
    print("arg representation time", g_disk_spec_sig_time)
