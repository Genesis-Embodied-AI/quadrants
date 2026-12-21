"""Bind kernel and inline-function arguments to compiler values."""

# type: ignore

import dataclasses
from typing import Any, cast

from quadrants._lib.core.quadrants_python import (
    BoundaryMode,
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
    is_final_annotation,
)
from quadrants.lang._kernel_launch_plan import ContainerLaunchPlan, LeafLaunchPlan
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_arg_mem_spec_sig,
)
from quadrants.lang._name_utils import (
    ArgumentPath,
    create_argument_path,
    format_argument_path,
)
from quadrants.lang._optional_annotation import OPTIONAL_ABSENT
from quadrants.lang._runtime_typing.types import (
    DataclassSchema,
    DeferredMemberError,
    DeferredMemberType,
    is_runtime_dataclass_schema,
)
from quadrants.lang.ast.ast_transformer_utils import (
    FuncCompilePassContext,
    MemberBinding,
)
from quadrants.lang.exception import (
    QuadrantsSyntaxError,
)
from quadrants.lang.matrix import MatrixType
from quadrants.lang.struct import StructType
from quadrants.lang.util import (
    is_data_oriented,
    is_dataclass_instance,
    to_quadrants_type,
)
from quadrants.types import annotations, ndarray_type, primitive_types


def prepare_argument_declaration(
    ctx: FuncCompilePassContext,
    annotation: Any,
    name: str,
    # FIXME: Narrow this type to explicit signature variants.
    this_arg_mem_spec_sig: tuple[Any, ...] | None,
    prefix_name: str,
    py_value: Any = None,
) -> tuple[Any, LeafLaunchPlan | None]:
    """Return the compiler value and its leaf launch plan, or None when no native parameter is declared."""
    full_name = prefix_name + "_" + name
    if not isinstance(annotation, primitive_types.RefType):
        ctx.kernel_args.append(name)
    if this_arg_mem_spec_sig is OPTIONAL_ABSENT:
        return None, None

    if annotation is _TensorClass:
        assert this_arg_mem_spec_sig is not None
        marker = this_arg_mem_spec_sig[0]
        if marker == _TENSOR_T_FIELD_MARKER:
            return py_value._unwrap() if isinstance(py_value, _TensorClass) else py_value, None

        assert marker == _TENSOR_T_NDARRAY_MARKER, f"unknown qd.Tensor marker: {marker!r}"
        raw_element_type, ndim, needs_grad, boundary, layout = this_arg_mem_spec_sig[1:]
        value, slot = kernel_arguments.decl_ndarray_arg(
            to_quadrants_type(raw_element_type), ndim, full_name, needs_grad, BoundaryMode(boundary), layout
        )
    elif annotation == annotations.template or isinstance(annotation, annotations.template):
        return py_value, None

    elif isinstance(annotation, annotations.sparse_matrix_builder):
        value, slot = kernel_arguments.decl_sparse_matrix(to_quadrants_type(this_arg_mem_spec_sig), full_name)
    elif isinstance(annotation, ndarray_type.NdarrayType):
        assert this_arg_mem_spec_sig is not None
        raw_element_type, ndim, needs_grad, boundary, layout = this_arg_mem_spec_sig
        value, slot = kernel_arguments.decl_ndarray_arg(
            to_quadrants_type(raw_element_type), ndim, full_name, needs_grad, BoundaryMode(boundary), layout
        )
    elif isinstance(annotation, MatrixType):
        value, slot = kernel_arguments.decl_matrix_arg(annotation, name)
    elif isinstance(annotation, StructType):
        value, slot = kernel_arguments.decl_struct_arg(annotation, name)
    else:
        value, slot = kernel_arguments.decl_scalar_arg(annotation, name)
    return value, LeafLaunchPlan(annotation, slot)


def bind_kernel_arg(
    ctx: FuncCompilePassContext,
    argument_name: str,
    argument_type: Any,
    this_arg_mem_spec_sig: tuple[Any, ...] | None,
    arg_value: Any = None,
) -> LeafLaunchPlan | ContainerLaunchPlan:
    """Declare a direct kernel argument and return its leaf or container launch plan."""
    if is_runtime_dataclass_schema(argument_type):
        container_launch_plan = ContainerLaunchPlan(argument_type)
        decl_dataclass_args(
            ctx, (argument_name,), argument_type, this_arg_mem_spec_sig, container_launch_plan, arg_value
        )
        return container_launch_plan

    obj, argument_launch_plan = prepare_argument_declaration(
        ctx,
        argument_type,
        argument_name,
        this_arg_mem_spec_sig if ctx.arg_mem_spec_sigs is not None else None,
        "",
        arg_value,
    )
    ctx.create_variable(argument_name, obj)
    # If there is no argument slot, create an empty container plan in case runtime members are discovered later.
    # If none are added, the empty plan is removed before launch.
    return argument_launch_plan if argument_launch_plan is not None else ContainerLaunchPlan(argument_type)


def decl_dataclass_args(
    ctx: FuncCompilePassContext,
    parent_argument_path: ArgumentPath,
    dataclass_schema: DataclassSchema,
    this_arg_mem_spec_sig: tuple[Any, ...] | None,
    container_launch_plan: ContainerLaunchPlan,
    arg_value: Any = None,
) -> None:
    """Declare native arguments for a dataclass tree and record their launch slots during compilation.

    Return None. Populate the supplied container launch plan and register compiler variables in the compilation context.
    """
    container_launch_plan.annotation = dataclass_schema
    pruning = ctx.kernel_compile_context.pruning
    func_id = ctx.func.func_id
    ctx.create_variable(format_argument_path(parent_argument_path), arg_value)
    pass_ctx = ctx.kernel_compile_context.current_pass
    pass_ctx.bound_dataclass_ids.add(id(arg_value))
    # Register the full tree before pruning can skip unused nested dataclasses.
    pass_ctx.register_runtime_dataclass_schema_tree(
        arg_value, dataclass_schema, format_argument_path(parent_argument_path)
    )
    final_names = dataclass_schema.final_names
    binding_by_member = ctx.kernel_compile_context.current_pass.binding_by_member
    for field_idx, field in enumerate(dataclass_schema.fields.values()):
        argument_path = create_argument_path(parent_argument_path, field.name)
        if pruning.enforcing and argument_path not in pruning.used_vars_by_func_id[func_id]:
            continue
        member_key = (id(arg_value), field.name)
        existing = binding_by_member.get(member_key)
        if existing is not None:
            # This is an alias of a member already processed through another path. Any native arguments it needs
            # have already been added to the kernel.
            if existing.runtime_annotation is not field.type:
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
        elif is_runtime_dataclass_schema(field.type):
            decl_dataclass_args(
                ctx,
                argument_path,
                field.type,
                this_arg_mem_spec_sig[field_idx] if this_arg_mem_spec_sig is not None else None,
                container_launch_plan.get_container_member(field.name),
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
            value, argument_launch_plan = prepare_argument_declaration(
                ctx, field.type, format_argument_path(argument_path), field_mem_spec_sig, "", child
            )
            if argument_launch_plan is not None:
                container_launch_plan.members.append((field.name, argument_launch_plan))
        binding_by_member[member_key] = MemberBinding(argument_path, field.type, value)


def declare_args_for_ndarrays_in_containers(ctx: FuncCompilePassContext) -> None:
    """Walk template args that are structs and pre-declare any `Ndarray` attributes as kernel args (via
    `decl_ndarray_arg`) so they are registered before `finalize_params`. The resulting `AnyArray` objects are
    cached on the kernel compilation context for later lookup by `build_Attribute`.

    Record each array's native slot in the shared launch plan. Keep its argument path separately for pruning only.

    Pruning: the enforcing pass registers only the ndarrays the first pass saw accessed
    (`pruning.used_struct_ndarray_ids`), dropping the rest from the kernel's parameter list. The first pass must
    register everything, since that is what lets `build_Attribute` resolve the accesses that populate the set.
    """
    from quadrants.lang._pruning import Pruning  # pylint: disable=C0415
    from quadrants.lang.util import cook_dtype  # pylint: disable=C0415

    runtime_arg_metas = ctx.runtime_arg_metas
    cache = ctx.kernel_compile_context.current_pass.ndarray_to_any_array
    pass_ctx = ctx.kernel_compile_context.current_pass
    pruning = ctx.kernel_compile_context.pruning
    used_ids = pruning.used_struct_ndarray_ids
    prune = pruning.enforcing and pruning.pass_0_ran
    # A fastcache hit skips pass 0, so there are no ids to prune by - but the cached argument-path set describes the
    # same ndarrays, and must be used: registering every reachable ndarray instead would bind the kernel's arg slots
    # to different ndarrays than the compile that produced the artifact.
    prune_from_argument_paths = pruning.enforcing and not getattr(pruning, "pass_0_ran", False)
    kernel_used_argument_paths = (
        pruning.used_vars_by_func_id.get(Pruning.KERNEL_FUNC_ID, set()) if prune_from_argument_paths else None
    )

    # `seen` is required, not defensive: Genesis object graphs have cross-references (solver <-> scene <-> sim).
    # Sharing it across the whole arg is safe because the ndarray set rooted at a node does not depend on the path taken
    # to reach it.
    def _walk_obj(
        obj: Any, arg_idx: int, path: tuple[str, ...], seen: set[int], container_launch_plan: ContainerLaunchPlan
    ) -> None:
        # Already handled by decl_dataclass_args.
        if id(obj) in ctx.kernel_compile_context.current_pass.bound_dataclass_ids:
            return

        if is_dataclass_instance(obj):
            for field in dataclasses.fields(obj):
                child = getattr(obj, field.name)
                if isinstance(child, _TensorClass):
                    child = child._unwrap()
                if isinstance(child, _ndarray.Ndarray):
                    _register_ndarray(child, arg_idx, (*path, field.name), container_launch_plan, field.name)
                elif is_dataclass_instance(child) or is_data_oriented(child):
                    child_id = id(child)
                    if child_id in seen:
                        continue
                    seen.add(child_id)
                    _walk_obj(
                        child,
                        arg_idx,
                        (*path, field.name),
                        seen,
                        container_launch_plan.get_container_member(field.name),
                    )
        else:
            for attr_name, attr_val in vars(obj).items():
                if isinstance(attr_val, _TensorClass):
                    attr_val = attr_val._unwrap()
                if isinstance(attr_val, _ndarray.Ndarray):
                    _register_ndarray(attr_val, arg_idx, (*path, attr_name), container_launch_plan, attr_name)
                elif is_dataclass_instance(attr_val) or is_data_oriented(attr_val):
                    attr_id = id(attr_val)
                    if attr_id in seen:
                        continue
                    seen.add(attr_id)
                    _walk_obj(
                        attr_val,
                        arg_idx,
                        (*path, attr_name),
                        seen,
                        container_launch_plan.get_container_member(attr_name),
                    )

    def _register_ndarray(
        nd: _ndarray.Ndarray,
        arg_idx: int,
        attr_chain: tuple[str, ...],
        container_launch_plan: ContainerLaunchPlan,
        member_name: str,
    ) -> None:
        key = id(nd)
        if key in cache:
            return
        if prune and key not in used_ids:
            return
        if kernel_used_argument_paths is not None:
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
        ndim = len(cast(tuple[int, ...], nd._physical_shape))
        needs_grad = nd.grad is not None
        layout = getattr(nd, "_qd_layout", None)
        name = f"__qd_struct_nd_{key}"
        arg_id_vec = impl.get_runtime().compiling_callable.insert_ndarray_param(element_type, ndim, name, needs_grad)
        arr = any_array.AnyArray(
            _qd_core.make_external_tensor_expr(element_type, ndim, arg_id_vec, needs_grad, BoundaryMode.UNSAFE),
            _qd_layout=layout,
        )
        # Lets `_promote_ndarray_if_declared` still mark the ndarray used when an access reaches it through this proxy
        # rather than the ndarray itself, as happens inside an inlined `@qd.func` body.
        arr._qd_source_ndarray_id = key
        cache[key] = arr
        container_launch_plan.members.append(
            (member_name, LeafLaunchPlan(ndarray_type.NdarrayType(), slot=arg_id_vec[0]))
        )
        argument_path = (runtime_arg_metas[arg_idx].name, *attr_chain)
        # Record the ndarray path and each containing member path for pruning, excluding the bare argument name.
        # For example, ("sim", "state", "positions") adds ("sim", "state") and ("sim", "state", "positions").
        pass_ctx.ndarray_argument_paths.update(argument_path[:length] for length in range(2, len(argument_path) + 1))

    assert ctx.py_args is not None
    # Discover array members beneath template and Tensor arguments and create their kernel parameters.
    for i, runtime_arg_meta in enumerate(runtime_arg_metas):
        anno = runtime_arg_meta.annotation
        is_template = anno is annotations.template or isinstance(anno, annotations.template)
        is_tensor_anno = anno is _TensorClass
        # This loop is only for template and Tensor arguments.
        if is_runtime_dataclass_schema(anno):
            continue
        if not (is_template or is_tensor_anno):
            continue
        val = ctx.py_args[i]
        if isinstance(val, _TensorClass):
            val = val._unwrap()
        if isinstance(val, _ndarray.Ndarray):
            continue
        argument_launch_plan = pass_ctx.argument_launch_plans[i]
        assert isinstance(argument_launch_plan, ContainerLaunchPlan)
        if is_dataclass_instance(val):
            _walk_obj(val, i, (), {id(val)}, argument_launch_plan)
        elif hasattr(val, "__dict__"):
            _walk_obj(val, i, (), {id(val)}, argument_launch_plan)


def _unwrap_tensor(data: Any) -> Any:
    """Unwrap a `qd.Tensor` wrapper to its bare impl, if needed."""
    if isinstance(data, _TensorClass):
        return data._unwrap()
    return data


def bind_func_arg(
    ctx: FuncCompilePassContext,
    argument_name: str,
    argument_type: Any,
    data: Any,
) -> None:
    # Lets `build_Name` seed `_qd_arg_path` for chains rooted at this param, so that a member read inside a `@qd.func`
    # (`static_rigid_sim_config.para_level`) reaches the kernel's pruning set - without it the args- hasher never sees
    # the value and configurations that differ only there collide in the fastcache key.
    ctx.fn_param_names.add(argument_name)
    if isinstance(argument_type, DeferredMemberType):
        # Preserve an existing deferred error's member path; otherwise attach the function parameter's name. Store the
        # error under the function parameter's name; raise only if compilation accesses that parameter.
        binding = data if isinstance(data, DeferredMemberError) else argument_type.bind(argument_name)
        ctx.create_variable(argument_name, binding)
        return None

    if is_runtime_dataclass_schema(argument_type):
        assert type(data) is argument_type.dataclass_type
        ctx.create_variable(argument_name, data)
        return None

    # A `Final[T]` leaf @qd.func arg: `data` already carries the resolved Python value, so bind it directly for
    # `qd.static(cfg.field)`. Before the `annotations.template` check (`Final[T]` is not a `template`).
    if is_final_annotation(argument_type):
        ctx.create_variable(argument_name, data)
        return None
    # Template arguments are passed by reference.
    if argument_type is annotations.Template or type(argument_type) is annotations.template:
        ctx.create_variable(argument_name, data)
        return None

    # qd.Tensor in @qd.func context: polymorphic pass-by-reference. Specialization signatures are only available for
    # top-level @qd.kernel args. Unwrap any Tensor wrapper, then create the variable directly - ndarray and field impls
    # are both valid pass-by-reference arguments.
    if argument_type is _TensorClass:
        data = _unwrap_tensor(data)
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

    # Matrix arguments are passed by value.
    if isinstance(argument_type, (MatrixType)):
        # "data" is expected to be an Expr here, so we simply call "impl.expr_init_func(data)" to perform:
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
    # Create a copy for non-template arguments, so that they are passed by value.
    var_name = argument_name
    ctx.create_variable(var_name, impl.expr_init_func(data))
    return None
