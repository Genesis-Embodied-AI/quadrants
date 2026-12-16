# type: ignore

import ast
import dataclasses
from typing import Any, Callable

from quadrants._lib.core.quadrants_python import (
    BoundaryMode,
    DataTypeCxx,
)
from quadrants._tensor import (
    _TENSOR_T_FIELD_MARKER,
    _TENSOR_T_NDARRAY_MARKER,
)
from quadrants._tensor_wrapper import Tensor as _TensorClass
from quadrants.lang import (
    _ndarray,
    any_array,
    expr,
    impl,
    kernel_arguments,
    matrix,
)
from quadrants.lang import ops as qd_ops
from quadrants.lang._final.final_dataclass_fields import (
    final_field_names,
    is_final_annotation,
)
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_arg_mem_spec_sig,
)
from quadrants.lang._name_utils import (
    ArgumentPath,
    create_argument_path,
    create_argument_path_from_parts,
    format_argument_path,
)
from quadrants.lang._optional_annotation import OPTIONAL_ABSENT
from quadrants.lang._qd_tuple import QdTuple
from quadrants.lang._quadrants_callable import BoundQuadrantsCallable
from quadrants.lang._runtime_typing.qd_tuple_schemas import QdTupleSchema
from quadrants.lang._runtime_typing.types import (
    DeferredMemberError,
    DeferredMemberType,
    is_runtime_dataclass_schema,
)
from quadrants.lang.ast.ast_transformer_utils import (
    FuncCompilePassContext,
    MemberBinding,
)
from quadrants.lang.ast.ast_transformers import graph_api
from quadrants.lang.ast.ast_transformers.checkpoint_transformer import (
    CheckpointTransformer,
)
from quadrants.lang.ast.ast_transformers.data_oriented_dataclass_collector import (
    collect_dataclasses_in_data_oriented_args,
)
from quadrants.lang.ast.symbol_resolver import ASTResolver
from quadrants.lang.buffer_view import BufferView
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
)
from quadrants.lang.matrix import MatrixType
from quadrants.lang.stream import stream_parallel
from quadrants.lang.struct import StructType
from quadrants.lang.util import (
    get_member_at_path,
    is_data_oriented,
    is_dataclass_instance,
    to_quadrants_type,
)
from quadrants.types import annotations, buffer_view_type, ndarray_type, primitive_types


class FunctionDefTransformer:
    @staticmethod
    def _decl_and_create_variable(
        ctx: FuncCompilePassContext,
        annotation: Any,
        name: str,
        this_arg_mem_spec_sig: tuple[tuple[Any, ...], ...] | None,
        prefix_name: str,
        py_value: Any = None,
    ) -> tuple[bool, Any]:
        """Return (needs_declaration_call, value).

        If needs_declaration_call is True, unpack value as (func, args) and bind func(*args). Otherwise bind value.
        """
        full_name = prefix_name + "_" + name
        if not isinstance(annotation, primitive_types.RefType):
            ctx.kernel_args.append(name)
        # Bind an absent optional ndarray directly to None so qd.static(x is not None) evaluates to False.
        if this_arg_mem_spec_sig is OPTIONAL_ABSENT:
            return False, None
        # qd.Tensor value-dispatch. The first slot of this_arg_mem_spec_sig is a string marker placed by
        # _kernel_specialization_mapper_hotpath. The annotation is the wrapper class itself (``qd.Tensor``).
        if annotation is _TensorClass:
            assert this_arg_mem_spec_sig is not None
            marker = this_arg_mem_spec_sig[0]
            if marker == _TENSOR_T_NDARRAY_MARKER:
                raw_element_type, ndim, needs_grad, boundary, layout = this_arg_mem_spec_sig[1:]
                return True, (
                    kernel_arguments.decl_ndarray_arg,
                    (
                        to_quadrants_type(raw_element_type),
                        ndim,
                        full_name,
                        needs_grad,
                        BoundaryMode(boundary),
                        layout,
                    ),
                )
            if marker == _TENSOR_T_FIELD_MARKER:
                # Field branch: behave exactly like a template arg.
                return False, py_value._unwrap() if isinstance(py_value, _TensorClass) else py_value
            raise AssertionError(f"unknown qd.Tensor marker: {marker!r}")
        if annotation == annotations.template or isinstance(annotation, (annotations.template, QdTupleSchema)):
            return False, py_value
        if isinstance(annotation, annotations.sparse_matrix_builder):
            return True, (
                kernel_arguments.decl_sparse_matrix,
                (
                    to_quadrants_type(this_arg_mem_spec_sig),
                    full_name,
                ),
            )
        if isinstance(annotation, buffer_view_type.BufferViewType):
            assert this_arg_mem_spec_sig is not None
            raw_element_type, ndim, needs_grad, boundary = this_arg_mem_spec_sig
            arr = kernel_arguments.decl_ndarray_arg(
                to_quadrants_type(raw_element_type),
                ndim,
                full_name + "_buf",
                needs_grad,
                BoundaryMode(boundary),
            )
            offset = kernel_arguments.decl_scalar_arg(primitive_types.i32, full_name + "_offset")
            size = kernel_arguments.decl_scalar_arg(primitive_types.i32, full_name + "_size")
            return False, BufferView(arr, offset, size)
        if isinstance(annotation, ndarray_type.NdarrayType):
            assert this_arg_mem_spec_sig is not None
            raw_element_type: DataTypeCxx
            ndim: int
            needs_grad: bool
            boundary: int
            # Tensors layout is the trailing slot; None for legacy / identity.
            raw_element_type, ndim, needs_grad, boundary, layout = this_arg_mem_spec_sig
            return True, (
                kernel_arguments.decl_ndarray_arg,
                (
                    to_quadrants_type(raw_element_type),
                    ndim,
                    full_name,
                    needs_grad,
                    BoundaryMode(boundary),
                    layout,
                ),
            )
        if isinstance(annotation, MatrixType):
            return False, kernel_arguments.decl_matrix_arg(annotation, name)
        if isinstance(annotation, StructType):
            return False, kernel_arguments.decl_struct_arg(annotation, name)
        return False, kernel_arguments.decl_scalar_arg(annotation, name)

    @staticmethod
    def _bind_kernel_arg(
        ctx: FuncCompilePassContext,
        argument_name: str,
        argument_type: Any,
        this_arg_mem_spec_sig: tuple[Any, ...] | None,
        arg_value: Any = None,
    ) -> None:
        """Bind a direct kernel argument, delegating dataclasses to the shared member binder."""
        if dataclasses.is_dataclass(argument_type):
            FunctionDefTransformer._bind_dataclass(
                ctx, (argument_name,), argument_type, this_arg_mem_spec_sig, arg_value
            )
            return

        needs_declaration_call, obj = FunctionDefTransformer._decl_and_create_variable(
            ctx,
            argument_type,
            argument_name,
            this_arg_mem_spec_sig if ctx.arg_mem_spec_sigs is not None else None,
            "",
            arg_value,
        )
        if needs_declaration_call:
            # Function call
            decl_type_func, type_args = obj
            obj = decl_type_func(*type_args)
        ctx.create_variable(argument_name, obj)

    @staticmethod
    def _bind_dataclass(
        ctx: FuncCompilePassContext,
        parent_argument_path: ArgumentPath,
        argument_type: Any,
        this_arg_mem_spec_sig: tuple[Any, ...] | None,
        arg_value: Any = None,
    ) -> None:
        """Bind a dataclass and its nested members to compiler values."""
        pruning = ctx.kernel_compile_context.pruning
        func_id = ctx.func.func_id
        ctx.create_variable(format_argument_path(parent_argument_path), arg_value)
        pass_ctx = ctx.kernel_compile_context.current_pass
        pass_ctx.bound_dataclass_ids.add(id(arg_value))
        # Register the full tree before pruning can skip unused nested dataclasses.
        pass_ctx.register_runtime_dataclass_schema_tree(
            arg_value, argument_type, format_argument_path(parent_argument_path)
        )
        final_names = final_field_names(argument_type)
        bindings = ctx.kernel_compile_context.current_pass.binding_by_member
        for field_idx, field in enumerate(dataclasses.fields(argument_type)):
            argument_path = create_argument_path(parent_argument_path, field.name)
            if pruning.enforcing and argument_path not in pruning.used_vars_by_func_id[func_id]:
                continue
            member_key = (id(arg_value), field.name)
            existing = bindings.get(member_key)
            if existing is not None:
                if existing.annotation is not field.type:
                    raise QuadrantsSyntaxError(
                        f"Conflicting annotations for shared member {format_argument_path(argument_path)!r}"
                    )

                continue
            child = getattr(arg_value, field.name)
            if isinstance(field.type, DeferredMemberType):
                # Attach the member path to the deferred error; raise only if compilation accesses this member.
                value = field.type.bind(format_argument_path(argument_path))
            elif field.name in final_names:
                # Keep the Python value so qd.static(config.field) can evaluate it at compile time.
                value = child
            elif dataclasses.is_dataclass(field.type):
                FunctionDefTransformer._bind_dataclass(
                    ctx,
                    argument_path,
                    field.type,
                    this_arg_mem_spec_sig[field_idx] if this_arg_mem_spec_sig is not None else None,
                    child,
                )
                value = child
            elif is_data_oriented(child):
                # Attribute access rejects this member if the kernel uses it.
                value = child
            else:
                field_mem_spec_sig = (
                    this_arg_mem_spec_sig[field_idx]
                    if this_arg_mem_spec_sig is not None
                    else _build_arg_mem_spec_sig(child, field.type, format_argument_path(argument_path))
                )
                needs_declaration_call, value = FunctionDefTransformer._decl_and_create_variable(
                    ctx, field.type, format_argument_path(argument_path), field_mem_spec_sig, "", child
                )
                if needs_declaration_call:
                    decl_type_func, type_args = value
                    value = decl_type_func(*type_args)
            bindings[member_key] = MemberBinding(argument_path, field.type, value)

    @staticmethod
    def _bind_tuple_members(ctx: FuncCompilePassContext) -> None:
        # pylint: disable=import-outside-toplevel
        from quadrants.lang._runtime_typing.dataclass_schemas import (
            cached_infer_dataclass_schema,
        )

        pass_ctx = ctx.kernel_compile_context.current_pass
        for arg_idx, meta in enumerate(ctx.runtime_arg_metas):
            if not isinstance(meta.annotation, QdTupleSchema):
                continue

            tuple_schema = meta.annotation
            if ctx.data_oriented_arg_path_by_id is not None:
                # Tuple loops and unpacking create local names without an attribute-access expression.
                for path in tuple_schema.data_oriented_paths:
                    data_oriented_obj = get_member_at_path(ctx.py_args[arg_idx], path)
                    ctx.data_oriented_arg_path_by_id[id(data_oriented_obj)] = (data_oriented_obj, (meta.name, *path))
            for path in tuple_schema.dataclass_paths:
                parent = get_member_at_path(ctx.py_args[arg_idx], path[:-1])
                pass_ctx.discovered_outer_dataclass_parent_id_attribute_name_pair_set.add((id(parent), path[-1]))
                obj = get_member_at_path(ctx.py_args[arg_idx], path)
                argument_path = create_argument_path_from_parts([meta.name, *path])
                name = format_argument_path(argument_path)
                schema = cached_infer_dataclass_schema(obj, name)
                pass_ctx.register_runtime_dataclass_schema_tree(obj, schema, name)
                if ctx.kernel_compile_context.pruning.enforcing and not ctx.kernel_compile_context.pruning.is_used(
                    ctx.func.func_id, argument_path
                ):
                    continue

                FunctionDefTransformer._bind_dataclass(ctx, argument_path, schema, None, obj)
                pass_ctx.launch_infos_for_root_dataclasses_in_data_oriented.append(
                    (arg_idx, path, argument_path, schema)
                )

    @staticmethod
    def _transform_as_kernel(ctx: FuncCompilePassContext, node: ast.FunctionDef, args: ast.arguments) -> None:
        runtime_arg_metas = ctx.runtime_arg_metas
        assert ctx.func is not None
        assert ctx.arg_mem_spec_sigs is not None
        if node.returns is not None:
            if not isinstance(node.returns, ast.Constant):
                assert ctx.func.return_type is not None
                for return_type in ctx.func.return_type:
                    kernel_arguments.decl_ret(return_type)
        compiling_callable = impl.get_runtime().compiling_callable
        assert compiling_callable is not None
        compiling_callable.finalize_rets()

        for i in range(len(args.args)):
            runtime_arg_meta = runtime_arg_metas[i]
            FunctionDefTransformer._bind_kernel_arg(
                ctx,
                runtime_arg_meta.name,
                runtime_arg_meta.annotation,
                ctx.arg_mem_spec_sigs[i] if ctx.arg_mem_spec_sigs is not None else (),
                ctx.py_args[i] if ctx.py_args is not None else None,
            )

        ctx.kernel_compile_context.current_pass.register_outer_dataclass_schemas_in_data_oriented_args(
            ctx.py_args,
            runtime_arg_metas,
            ctx.kernel_compile_context.current_kernel._current_launch.outer_dataclass_schemas_in_data_oriented_args,
        )
        dataclass_members = collect_dataclasses_in_data_oriented_args(ctx.py_args, runtime_arg_metas)
        for arg_idx, path, dataclass_instance in dataclass_members:
            argument_path = create_argument_path_from_parts([runtime_arg_metas[arg_idx].name, *path])
            if ctx.kernel_compile_context.pruning.enforcing and not ctx.kernel_compile_context.pruning.is_used(
                ctx.func.func_id, argument_path
            ):
                continue
            schema_entry = ctx.kernel_compile_context.current_pass.runtime_schema_by_id.get(id(dataclass_instance))
            if schema_entry is None:
                # Discovery also visits unused dataclasses, so skip binding here and reject only if accessed.
                continue
            schema, _ = schema_entry
            FunctionDefTransformer._bind_dataclass(ctx, argument_path, schema, None, dataclass_instance)
            ctx.kernel_compile_context.current_pass.launch_infos_for_root_dataclasses_in_data_oriented.append(
                (arg_idx, path, argument_path, schema)
            )
        FunctionDefTransformer._bind_tuple_members(ctx)
        FunctionDefTransformer._declare_args_for_ndarrays_in_containers(ctx)
        compiling_callable.finalize_params()
        # remove original args
        node.args.args = []

    @staticmethod
    def _declare_args_for_ndarrays_in_containers(ctx: FuncCompilePassContext) -> None:
        """Walk template args that are structs and pre-declare any ``Ndarray`` attributes as kernel args (via
        ``decl_ndarray_arg``) so they are registered before ``finalize_params``. The resulting ``AnyArray`` objects are
        cached on the kernel compilation context for later lookup by ``build_Attribute``.

        At launch, the kernel uses the current pass's `argument_slots_and_paths_for_ndarrays_in_containers` entries to
        fill argument slots. Each entry contains `(arg_id, template_arg_idx, attr_chain)`.

        Pruning: the enforcing pass registers only the ndarrays the first pass saw accessed
        (``pruning.used_struct_ndarray_ids``), dropping the rest from the kernel's parameter list. The first pass must
        register everything, since that is what lets ``build_Attribute`` resolve the accesses that populate the set.
        """
        from quadrants.lang._pruning import Pruning  # pylint: disable=C0415
        from quadrants.lang.util import cook_dtype  # pylint: disable=C0415

        runtime_arg_metas = ctx.runtime_arg_metas
        cache = ctx.kernel_compile_context.current_pass.ndarray_to_any_array
        launch_info = ctx.kernel_compile_context.current_pass.argument_slots_and_paths_for_ndarrays_in_containers
        pruning = ctx.kernel_compile_context.pruning
        used_ids = getattr(pruning, "used_struct_ndarray_ids", None)
        prune = pruning.enforcing and used_ids is not None and getattr(pruning, "pass_0_ran", False)
        # A fastcache hit skips pass 0, so there are no ids to prune by - but the cached argument-path set describes the
        # same ndarrays, and must be used: registering every reachable ndarray instead would bind the kernel's arg slots
        # to different ndarrays than the compile that produced the artifact.
        prune_from_argument_paths = pruning.enforcing and not getattr(pruning, "pass_0_ran", False)
        kernel_used_argument_paths = (
            pruning.used_vars_by_func_id.get(Pruning.KERNEL_FUNC_ID, set()) if prune_from_argument_paths else None
        )

        # ``seen`` is required, not defensive: Genesis object graphs have cross-references (solver <-> scene <-> sim).
        # Sharing it across the whole arg is safe because the ndarray set rooted at a node does not depend on the path
        # taken to reach it.
        def _walk_obj(obj, arg_idx, path, seen):
            if isinstance(obj, BoundQuadrantsCallable):
                _walk_obj(obj.instance, arg_idx, (*path, "instance"), seen)
                return

            # Already handled by _bind_dataclass.
            if id(obj) in ctx.kernel_compile_context.current_pass.bound_dataclass_ids:
                return

            if isinstance(obj, QdTuple):
                for index, child in enumerate(obj):
                    if isinstance(child, _TensorClass):
                        child = child._unwrap()
                    if isinstance(child, _ndarray.Ndarray):
                        _register_ndarray(child, arg_idx, (*path, index))
                    elif (
                        isinstance(child, (QdTuple, BoundQuadrantsCallable))
                        or is_dataclass_instance(child)
                        or is_data_oriented(child)
                    ):
                        _walk_obj(child, arg_idx, (*path, index), seen)
                return

            if is_dataclass_instance(obj):
                for field in dataclasses.fields(obj):
                    child = getattr(obj, field.name)
                    if isinstance(child, _TensorClass):
                        child = child._unwrap()
                    if isinstance(child, _ndarray.Ndarray):
                        _register_ndarray(child, arg_idx, (*path, field.name))
                    elif is_dataclass_instance(child) or is_data_oriented(child):
                        child_id = id(child)
                        if child_id in seen:
                            continue
                        seen.add(child_id)
                        _walk_obj(child, arg_idx, (*path, field.name), seen)
            else:
                for attr_name, attr_val in vars(obj).items():
                    if isinstance(attr_val, _TensorClass):
                        attr_val = attr_val._unwrap()
                    if isinstance(attr_val, _ndarray.Ndarray):
                        _register_ndarray(attr_val, arg_idx, (*path, attr_name))
                    elif is_dataclass_instance(attr_val) or is_data_oriented(attr_val) or isinstance(attr_val, QdTuple):
                        attr_id = id(attr_val)
                        if attr_id in seen:
                            continue
                        seen.add(attr_id)
                        _walk_obj(attr_val, arg_idx, (*path, attr_name), seen)

        def _register_ndarray(nd, arg_idx, attr_chain):
            key = id(nd)
            if key in cache:
                return
            if prune and key not in used_ids:
                return
            if prune_from_argument_paths:
                if arg_idx < 0 or arg_idx >= len(runtime_arg_metas):
                    return
                arg_name = runtime_arg_metas[arg_idx].name
                if not arg_name:
                    return
                argument_path = (arg_name,)
                for attr in attr_chain:
                    argument_path = create_argument_path(argument_path, attr)
                if argument_path not in kernel_used_argument_paths:
                    return
            from quadrants._lib import core as _qd_core  # pylint: disable=C0415

            element_type = cook_dtype(nd.element_type)
            ndim = len(nd._physical_shape)
            needs_grad = nd.grad is not None
            layout = getattr(nd, "_qd_layout", None)
            name = f"__qd_struct_nd_{key}"
            arg_id_vec = impl.get_runtime().compiling_callable.insert_ndarray_param(
                element_type, ndim, name, needs_grad
            )
            arr = any_array.AnyArray(
                _qd_core.make_external_tensor_expr(element_type, ndim, arg_id_vec, needs_grad, BoundaryMode.UNSAFE),
                _qd_layout=layout,
            )
            # Lets ``_promote_ndarray_if_declared`` still mark the ndarray used when an access reaches it through this
            # proxy rather than the ndarray itself, as happens inside an inlined ``@qd.func`` body.
            arr._qd_source_ndarray_id = key
            cache[key] = arr
            launch_info.append((arg_id_vec[0], arg_idx, attr_chain))

        assert ctx.py_args is not None
        # Discover array members beneath template, tuple, and Tensor arguments and create their kernel parameters.
        for i, runtime_arg_meta in enumerate(runtime_arg_metas):
            anno = runtime_arg_meta.annotation
            is_template = anno is annotations.template or isinstance(anno, annotations.template)
            is_qd_tuple = isinstance(anno, QdTupleSchema)
            is_tensor_anno = anno is _TensorClass
            # This loop is only for template, tuple, and Tensor arguments.
            if is_runtime_dataclass_schema(anno):
                continue
            if not (is_template or is_qd_tuple or is_tensor_anno):
                continue
            val = ctx.py_args[i]
            if isinstance(val, _TensorClass):
                val = val._unwrap()
            if isinstance(val, _ndarray.Ndarray):
                continue
            if isinstance(val, QdTuple) or is_dataclass_instance(val):
                _walk_obj(val, i, (), {id(val)})
            elif hasattr(val, "__dict__"):
                _walk_obj(val, i, (), {id(val)})

    @staticmethod
    def _unwrap_tensor(data: Any) -> Any:
        """Unwrap a ``qd.Tensor`` wrapper to its bare impl, if needed."""
        if isinstance(data, _TensorClass):
            return data._unwrap()
        return data

    @staticmethod
    def _transform_func_arg(
        ctx: FuncCompilePassContext,
        argument_name: str,
        argument_type: Any,
        data: Any,
    ) -> None:
        # Lets `build_Name` seed `_qd_arg_path` for chains rooted at this param, so that a member read inside a
        # `@qd.func` (`static_rigid_sim_config.para_level`) reaches the kernel's pruning set - without it the args-
        # hasher never sees the value and configurations that differ only there collide in the fastcache key.
        ctx.fn_param_names.add(argument_name)
        if isinstance(argument_type, DeferredMemberType):
            # Preserve an existing deferred error's member path; otherwise attach the function parameter's name.
            # Store the error under the function parameter's name; raise only if compilation accesses that parameter.
            binding = data if isinstance(data, DeferredMemberError) else argument_type.bind(argument_name)
            ctx.create_variable(argument_name, binding)
            return None

        if is_runtime_dataclass_schema(argument_type):
            assert type(data) is argument_type._qd_underlying_dataclass
            ctx.create_variable(argument_name, data)
            return None

        # A ``Final[T]`` leaf @qd.func arg: ``data`` already carries the resolved Python value, so bind it directly for
        # ``qd.static(cfg.field)``. Before the ``annotations.template`` check (``Final[T]`` is not a ``template``).
        if is_final_annotation(argument_type):
            ctx.create_variable(argument_name, data)
            return None
        # Template and qd.Tuple arguments are passed by reference.
        if argument_type is annotations.Template or type(argument_type) in (annotations.template, QdTupleSchema):
            ctx.create_variable(argument_name, data)
            return None

        # qd.Tensor in @qd.func context: polymorphic pass-by-reference. Specialization signatures are only available for
        # top-level @qd.kernel args. Unwrap any Tensor wrapper, then create the variable directly - ndarray and field
        # impls are both valid pass-by-reference arguments.
        if argument_type is _TensorClass:
            data = FunctionDefTransformer._unwrap_tensor(data)
            promoted = ctx.kernel_compile_context.current_pass.ndarray_to_any_array.get(id(data))
            ctx.create_variable(argument_name, promoted if promoted is not None else data)
            return None

        # Ndarray arguments are passed by reference.
        if isinstance(argument_type, (ndarray_type.NdarrayType)):
            if not isinstance(
                data,
                (
                    _ndarray.ScalarNdarray,
                    matrix.VectorNdarray,
                    matrix.MatrixNdarray,
                    any_array.AnyArray,
                ),
            ):
                raise QuadrantsSyntaxError(f"Argument {argument_name} of type {argument_type} is not recognized.")
            argument_type.check_matched(data.get_type(), argument_name)
            ctx.create_variable(argument_name, data)
            return None

        # BufferView arguments are passed by reference. Dtype validation happens at the kernel boundary
        # (_kernel_specialization_mapper_hotpath._build_arg_mem_spec_sig), not here - data.arr is an Expr node
        # during func compilation, not a real Ndarray.
        if isinstance(argument_type, buffer_view_type.BufferViewType):
            if not isinstance(data, BufferView):
                raise QuadrantsSyntaxError(f"Argument {argument_name} expects a BufferView, got {type(data).__name__}")
            ctx.create_variable(argument_name, data)
            return None

        # Matrix arguments are passed by value.
        if isinstance(argument_type, (MatrixType)):
            # "data" is expected to be an Expr here,
            # so we simply call "impl.expr_init_func(data)" to perform:
            #
            # TensorType* t = alloca()
            # assign(t, data)
            #
            # We created local variable "t" - a copy of the passed-in argument "data"
            if not isinstance(data, expr.Expr) or not data.ptr.is_tensor():
                raise QuadrantsSyntaxError(
                    f"Argument {argument_name} of type {argument_type} is expected to be a Matrix, but got {type(data)}."
                )

            element_shape = data.ptr.get_rvalue_type().shape()
            if len(element_shape) != argument_type.ndim:
                raise QuadrantsSyntaxError(
                    f"Argument {argument_name} of type {argument_type} is expected to be a Matrix with ndim {argument_type.ndim}, but got {len(element_shape)}."
                )

            assert argument_type.ndim > 0
            if element_shape[0] != argument_type.n:
                raise QuadrantsSyntaxError(
                    f"Argument {argument_name} of type {argument_type} is expected to be a Matrix with n {argument_type.n}, but got {element_shape[0]}."
                )

            if argument_type.ndim == 2 and element_shape[1] != argument_type.m:
                raise QuadrantsSyntaxError(
                    f"Argument {argument_name} of type {argument_type} is expected to be a Matrix with m {argument_type.m}, but got {element_shape[0]}."
                )

            ctx.create_variable(argument_name, impl.expr_init_func(data))
            return None

        if id(argument_type) in primitive_types.type_ids:
            ctx.create_variable(argument_name, impl.expr_init_func(qd_ops.cast(data, argument_type)))
            return None
        # Create a copy for non-template arguments,
        # so that they are passed by value.
        var_name = argument_name
        ctx.create_variable(var_name, impl.expr_init_func(data))
        return None

    @staticmethod
    def _transform_as_func(ctx: FuncCompilePassContext, node: ast.FunctionDef, args: ast.arguments) -> None:
        # pylint: disable=import-outside-toplevel
        from quadrants.lang.kernel_impl import Func

        assert isinstance(ctx.func, Func)
        assert ctx.py_args is not None
        for py_arg_i, py_arg in enumerate(ctx.py_args):
            runtime_arg_meta = ctx.runtime_arg_metas[py_arg_i]
            FunctionDefTransformer._transform_func_arg(ctx, runtime_arg_meta.name, runtime_arg_meta.annotation, py_arg)

    @staticmethod
    def build_FunctionDef(
        ctx: FuncCompilePassContext,
        node: ast.FunctionDef,
        build_stmts: Callable[[FuncCompilePassContext, list[ast.stmt]], None],
    ) -> None:
        if ctx.visited_funcdef:
            raise QuadrantsSyntaxError(
                f"Function definition is not allowed in 'qd.{'kernel' if ctx.is_kernel else 'func'}'."
            )
        ctx.visited_funcdef = True

        args = node.args
        assert args.vararg is None
        assert args.kwonlyargs == []
        assert args.kw_defaults == []
        assert args.kwarg is None

        if ctx.is_kernel:  # qd.kernel
            FunctionDefTransformer._transform_as_kernel(ctx, node, args)

        if ctx.only_parse_function_def:
            return None

        if not ctx.is_kernel:  # qd.func
            assert ctx.py_args is not None
            assert ctx.func is not None
            if ctx.is_real_function:
                FunctionDefTransformer._transform_as_kernel(ctx, node, args)
            else:
                FunctionDefTransformer._transform_as_func(ctx, node, args)

        if ctx.is_kernel:
            FunctionDefTransformer._validate_stream_parallel_exclusivity(node.body, ctx.global_vars)
            FunctionDefTransformer._validate_graph_do_while_structure(node.body)
            kernel = ctx.kernel_compile_context.current_kernel
            if kernel is not None:
                # Reset before walking the body so re-materialisations (e.g. when a templated kernel is compiled with a
                # different argument shape) start from an empty list. Mirrors how `graph_do_while_arg` gets overwritten
                # unconditionally during AST traversal.
                kernel.checkpoint_yield_on_args = []
                kernel.checkpoint_yield_on_cpp_arg_ids = []
                kernel.checkpoint_user_labels_by_cp_id = []
                # Auto-wrap pass for `@qd.kernel(graph=True, checkpoints=True)` kernels. Mutates `node.body` in place so
                # every top-level for-loop (and every for-loop inside a `qd.graph_do_while` body) that the user did not
                # already wrap in a `with qd.checkpoint(...)` gets wrapped in a synthetic implicit no-yield checkpoint.
                # Implicit checkpoints share the same dense source-order internal cp_id space as explicit ones, but
                # carry `None` in `checkpoint_user_labels_by_cp_id` so they never appear in `GraphStatus.checkpoint` /
                # `kernel.resume(from_checkpoint=...)`. Runs here (after coverage instrumentation has already injected
                # its top-level `_qd_cov[i] = 1` probes, which are bare assigns that the wrap pass intentionally leaves
                # alone) so that the regular `build_stmts` walk below sees a uniform stream of `with qd.checkpoint(...)`
                # blocks and bare prologue stmts.
                if kernel.use_checkpoints:
                    node.body = CheckpointTransformer.auto_wrap_for_loops(node.body)

        with ctx.variable_scope_guard():
            build_stmts(ctx, node.body)

        return None

    @staticmethod
    def _is_stream_parallel_with(stmt: ast.stmt, global_vars: dict[str, Any]) -> bool:
        if not isinstance(stmt, ast.With):
            return False
        if len(stmt.items) != 1:
            return False
        item = stmt.items[0]
        if not isinstance(item.context_expr, ast.Call):
            return False
        func_node = item.context_expr.func
        if ASTResolver.resolve_to(func_node, stream_parallel, global_vars):
            return True
        resolved = ASTResolver.resolve_value(func_node, global_vars)
        if resolved is not None:
            return getattr(resolved, "__name__", None) == "stream_parallel" and getattr(
                resolved, "__module__", ""
            ).startswith("quadrants")
        if isinstance(func_node, ast.Attribute) and func_node.attr == "stream_parallel":
            return True
        if isinstance(func_node, ast.Name) and func_node.id == "stream_parallel":
            return True
        return False

    @staticmethod
    def _is_graph_do_while_while(stmt: ast.stmt) -> bool:
        """Syntactic check matching ASTTransformer._is_graph_do_while_call: a ``while qd.graph.do_while(var):`` loop (or
        the deprecated ``while qd.graph_do_while(var):``)."""
        if not isinstance(stmt, ast.While):
            return False
        if not isinstance(stmt.test, ast.Call):
            return False
        return graph_api.matches(stmt.test.func, "do_while")

    @staticmethod
    def _is_checkpoint_with(stmt: ast.With) -> bool:
        """Syntactic check matching CheckpointTransformer: a ``with qd.checkpoint(...):`` block. Accepted as a
        well-formed statement inside a graph_do_while body (the checkpoint itself enforces its own restrictions)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx = stmt.items[0].context_expr
        if not isinstance(ctx, ast.Call):
            return False
        func = ctx.func
        if isinstance(func, ast.Attribute) and func.attr == "checkpoint":
            return True
        if isinstance(func, ast.Name) and func.id == "checkpoint":
            return True
        return False

    @staticmethod
    def _is_loop_config_call(stmt: ast.stmt) -> bool:
        """A bare ``qd.loop_config(...)`` statement. It only configures the next for-loop (block_dim, serialize, ...) by
        mutating ast_builder state and emits no offloaded task, so it does not break graph_do_while level tagging and is
        allowed where bare statements otherwise are not."""
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            return False
        func = stmt.value.func
        if isinstance(func, ast.Attribute) and func.attr == "loop_config":
            return True
        if isinstance(func, ast.Name) and func.id == "loop_config":
            return True
        return False

    @staticmethod
    def _is_graph_parallel_context_with(stmt: ast.stmt) -> bool:
        """Syntactic check matching GraphParallelTransformer.is_graph_parallel_context_call: a
        ``with qd.graph.parallel_context():`` fork/join region (or the deprecated ``qd.graph_parallel_context()``)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx_expr = stmt.items[0].context_expr
        if not isinstance(ctx_expr, ast.Call):
            return False
        return graph_api.matches(ctx_expr.func, "parallel_context")

    @staticmethod
    def _is_parallel_section_with(stmt: ast.stmt) -> bool:
        """Syntactic check matching GraphParallelTransformer.is_parallel_section_call: a ``with qd.graph.parallel():``
        section of a ``qd.graph.parallel_context()`` region (or the deprecated ``qd.graph_parallel()``)."""
        if not isinstance(stmt, ast.With) or len(stmt.items) != 1:
            return False
        ctx_expr = stmt.items[0].context_expr
        if not isinstance(ctx_expr, ast.Call):
            return False
        return graph_api.matches(ctx_expr.func, "parallel")

    @staticmethod
    def _validate_graph_do_while_structure(body: list[ast.stmt]) -> None:
        """If a kernel uses qd.graph_do_while() anywhere, enforce the structural rules that remain after
        per-statement graph-region tagging landed (see the offloader's region-boundary flushing and
        ``GraphRegionTag`` in the C++ IR).

        Bare statements -- assignments, ``@qd.func`` calls, ``qd.loop_config(...)`` directives, ``if``
        branches -- are now legal at the kernel top level *and* inside graph_do_while bodies: each lowers to
        a serial task tagged with the graph_do_while level it was written at, so it runs exactly once at the
        kernel top level and every iteration inside a loop (issue #744). The old ``for _ in range(1):``
        wrapping is no longer required (it still works, since a one-trip for-loop is just an offloaded task).

        What this still checks is genuine well-formedness the offloader / runtime cannot express: a
        graph_do_while ``while``-loop may not carry an ``else`` clause, and a bare runtime ``while`` (other
        than ``qd.graph_do_while()``) is not a valid statement in a graph kernel. The placement rule that a
        graph_do_while loop may only sit at the kernel top level or directly inside another graph_do_while
        body (not inside a for-loop) is enforced elsewhere during lowering."""
        uses_gdw = any(FunctionDefTransformer._is_graph_do_while_while(n) for stmt in body for n in ast.walk(stmt))
        if not uses_gdw:
            return
        FunctionDefTransformer._validate_graph_do_while_stmt_list(body, is_kernel_top=True)

    @staticmethod
    def _validate_graph_do_while_stmt_list(stmts: list[ast.stmt], is_kernel_top: bool) -> None:
        for i, stmt in enumerate(stmts):
            if FunctionDefTransformer._is_docstring(stmt, i):
                continue
            if FunctionDefTransformer._is_coverage_probe(stmt):
                continue
            if FunctionDefTransformer._is_loop_config_call(stmt):
                # qd.loop_config(...) only tunes the next for-loop; it emits no serial task, so it is safe here.
                continue
            if isinstance(stmt, ast.For):
                # A for-loop is an offloaded task; its body is ordinary loop code (unrestricted).
                continue
            if FunctionDefTransformer._is_graph_do_while_while(stmt):
                if stmt.orelse:
                    raise QuadrantsSyntaxError("'else' clause for 'while' not supported in Quadrants kernels")
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=False)
                continue
            # Bare statements are now correctly region-tagged by the offloader, so they are permitted at the
            # kernel top level and inside graph_do_while bodies. `@qd.func` calls (bare `Expr`) inline at the
            # current level, keeping their internal parallel for-loops parallel; bare assignments / directives
            # lower to a serial task tagged at this level (run-once at the top level, every iteration inside a
            # loop).
            if isinstance(stmt, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign)):
                continue
            if isinstance(stmt, ast.If):
                # Recurse so a malformed graph_do_while nested inside an `if` is still caught.
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=is_kernel_top)
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.orelse, is_kernel_top=is_kernel_top)
                continue
            if isinstance(stmt, ast.With) and FunctionDefTransformer._is_checkpoint_with(stmt):
                # `with qd.checkpoint(...)` is a legal placement for graph kernels (the checkpoint may sit at the kernel
                # top level or inside any graph_do_while level). Recurse so a malformed graph_do_while nested inside a
                # checkpoint body is still caught; the checkpoint's own body restrictions are enforced by
                # `CheckpointTransformer.build_checkpoint_with`.
                FunctionDefTransformer._validate_graph_do_while_stmt_list(stmt.body, is_kernel_top=is_kernel_top)
                continue
            if FunctionDefTransformer._is_graph_parallel_context_with(stmt):
                # A `with qd.graph_parallel_context()` region groups concurrent `with qd.graph_parallel()`
                # sections; it is a legal sibling of for-loops / checkpoints. Its body must be
                # `qd.graph_parallel` section blocks (optionally under `if qd.static(...)`); the full check
                # is in GraphParallelTransformer.build_graph_parallel_context_with. Each `qd.graph_parallel` section's
                # body is task territory, validated here with the in-loop rules. Descend through `if` members
                # so `qd.graph_parallel` sections inside an optional `if qd.static(...)` are reached too.
                pending = list(stmt.body)
                while pending:
                    member = pending.pop()
                    if FunctionDefTransformer._is_parallel_section_with(member):
                        FunctionDefTransformer._validate_graph_do_while_stmt_list(member.body, is_kernel_top=False)
                    elif isinstance(member, ast.If):
                        pending.extend(member.body)
                        pending.extend(member.orelse)
                    elif isinstance(member, ast.For):
                        # `for ... in qd.static(...)` generates sections; descend so each unrolled section
                        # body is still validated with the in-loop rules (a runtime for here is rejected
                        # earlier by GraphParallelTransformer.build_graph_parallel_context_with).
                        pending.extend(member.body)
                continue
            where = "the kernel body" if is_kernel_top else "a qd.graph.do_while() body"
            raise QuadrantsSyntaxError(
                f"When a kernel uses qd.graph.do_while(), {where} may not contain a {type(stmt).__name__} "
                f"statement. Allowed: for-loops, qd.graph.do_while() while-loops, bare assignments, and "
                f"@qd.func calls (freely mixed and nested). [offending stmt {i}: {type(stmt).__name__}]"
            )

    @staticmethod
    def _is_docstring(stmt: ast.stmt, index: int) -> bool:
        return index == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)

    @staticmethod
    def _is_coverage_probe(stmt: ast.stmt) -> bool:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            return False
        target = stmt.targets[0]
        return (
            isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Name)
            and target.value.id.startswith("_qd_cov")
        )

    @staticmethod
    def _validate_stream_parallel_exclusivity(body: list[ast.stmt], global_vars: dict[str, Any]) -> None:
        if not any(FunctionDefTransformer._is_stream_parallel_with(s, global_vars) for s in body):
            return
        for i, stmt in enumerate(body):
            if FunctionDefTransformer._is_docstring(stmt, i):
                continue
            if FunctionDefTransformer._is_coverage_probe(stmt):
                continue
            if not FunctionDefTransformer._is_stream_parallel_with(stmt, global_vars):
                stmt_desc = f"{type(stmt).__name__}"
                if isinstance(stmt, ast.With) and stmt.items:
                    ctx_expr = stmt.items[0].context_expr
                    if isinstance(ctx_expr, ast.Call) and isinstance(ctx_expr.func, ast.Attribute):
                        stmt_desc += f"(with {ast.dump(ctx_expr.func)})"
                raise QuadrantsSyntaxError(
                    "When using qd.stream_parallel(), all top-level statements "
                    "in the kernel must be 'with qd.stream_parallel():' blocks. "
                    f"Move non-parallel code to a separate kernel. "
                    f"[stmt {i}: {stmt_desc}, body_len={len(body)}]"
                )
