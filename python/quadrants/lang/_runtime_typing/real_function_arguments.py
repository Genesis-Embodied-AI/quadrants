"""Pass runtime dataclass members across separately compiled function boundaries."""

import dataclasses
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from quadrants.lang import impl
from quadrants.lang._container_aliases import cached_get_container_alias_key
from quadrants.lang._final.final_dataclass_fields import final_field_names
from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_specialization_signature,
)
from quadrants.lang._runtime_typing.types import (
    DeferredMemberType,
    is_runtime_dataclass_schema,
)
from quadrants.lang.exception import QuadrantsRuntimeTypeError
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.types import Template, buffer_view_type, ndarray_type, primitive_types

if TYPE_CHECKING:
    from quadrants.lang.ast.ast_transformer_utils import KernelCompileContext
    from quadrants.lang.func import Func


def build_real_function_dataclass_signature(func: "Func", py_args: tuple[Any, ...]) -> tuple[int, tuple[Any, ...]]:
    """Specialize a real function using its inferred schemas and container aliases."""
    signatures = tuple(
        _build_argument_specialization_signature(
            impl.current_cfg().raise_on_templated_floats, py_arg, arg_meta.annotation, arg_meta.name
        )
        for py_arg, arg_meta in zip(py_args, func.arg_metas)
    )
    signature = signatures + (cached_get_container_alias_key(py_args),)
    return func.mapper.mapping.setdefault(signature, len(func.mapper.mapping)), signatures


def collect_real_function_dataclass_arguments(
    py_args: tuple[Any, ...], arg_metas: list[ArgMetadata], kernel_ctx: "KernelCompileContext"
) -> list[tuple[Any, Any]]:
    """Flatten dataclass parameters into caller compiler values, preserving shared-member identity."""
    arguments: list[tuple[Any, Any]] = []
    seen_members: set[tuple[int, str]] = set()
    for py_arg, arg_meta in zip(py_args, arg_metas):
        if is_runtime_dataclass_schema(arg_meta.annotation):
            arguments.extend(_collect_dataclass_members(py_arg, arg_meta.annotation, kernel_ctx, seen_members))
        else:
            arguments.append((arg_meta.annotation, py_arg))

    return arguments


def _collect_dataclass_members(
    dataclass_instance: Any,
    schema: type,
    kernel_ctx: "KernelCompileContext",
    seen_members: set[tuple[int, str]],
) -> Iterator[tuple[Any, Any]]:
    """Read each runtime member once from the caller's bindings and preserve its input during pruning."""
    final_names = final_field_names(schema)
    for field in dataclasses.fields(schema):
        member_key = (id(dataclass_instance), field.name)
        if member_key in seen_members:
            continue
        seen_members.add(member_key)
        annotation = field.type
        if field.name in final_names or isinstance(annotation, DeferredMemberType):
            continue
        binding = kernel_ctx.current_pass.binding_by_member.get(member_key)
        if binding is None:
            raise QuadrantsRuntimeTypeError(
                f"Dataclass member {schema.__name__}.{field.name} has no caller binding for @qd.real_func"
            )
        if not kernel_ctx.pruning.enforcing:
            kernel_ctx.pruning.mark_used(kernel_ctx.pruning.KERNEL_FUNC_ID, binding.name)
        if is_runtime_dataclass_schema(annotation):
            yield from _collect_dataclass_members(
                getattr(dataclass_instance, field.name), annotation, kernel_ctx, seen_members
            )
        elif isinstance(annotation, buffer_view_type.BufferViewType):
            value = binding.member_access_result
            yield ndarray_type.NdarrayType(), value.arr
            yield primitive_types.i32, value.offset
            yield primitive_types.i32, value.size
        elif (
            annotation is not Template
            and not isinstance(annotation, Template)
            and getattr(dataclass_instance, field.name) is not None
        ):
            yield annotation, binding.member_access_result


def create_real_function_compile_context(caller: "KernelCompileContext") -> "KernelCompileContext":
    """Give a real function its own member bindings and unpruned native parameter list."""
    # These modules import Func while initializing.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._pruning import Pruning
    from quadrants.lang.ast.ast_transformer_utils import (
        KernelCompileContext,
        KernelCompilePassContext,
    )

    context = KernelCompileContext(caller.current_kernel, Pruning(None), caller.currently_compiling_materialize_key)
    context.current_pass = KernelCompilePassContext(caller.current_pass.pass_idx)
    context.current_pass.caller_loop_depth = caller.current_pass.caller_loop_depth
    context.current_pass.caller_in_non_static_control_flow = caller.current_pass.caller_in_non_static_control_flow
    return context
