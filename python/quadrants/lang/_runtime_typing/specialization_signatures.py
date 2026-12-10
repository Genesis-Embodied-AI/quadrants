"""Prepare runtime dataclass arguments and build their specialization signatures."""

from typing import TYPE_CHECKING, Any

from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
)
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    collect_dataclass_schemas_in_data_oriented_args,
)
from quadrants.lang._runtime_typing.dataclass_schemas import (
    infer_kernel_dataclass_arg_types,
)
from quadrants.lang._runtime_typing.types import (
    FinalValueMemorySpecializationSignatureCache,
    is_runtime_dataclass_schema,
)
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import get_member_at_path

if TYPE_CHECKING:
    from quadrants.lang._fast_caching.args_hasher import (
        OuterDataclassSchemasInDataOrientedArgs,
    )
    from quadrants.lang.kernel import Kernel


def update_kernel_dataclass_metadata(
    kernel: "Kernel", py_objs: tuple[Any, ...]
) -> tuple[FinalValueMemorySpecializationSignatureCache, bool | None]:
    """Update kernel argument metadata and return the Final-value cache and initial mapping-cache policy."""
    # Per-launch cache: id(value) -> (value, specialization signature); retain the value to verify its identity.
    final_value_mem_spec_sig_by_value_id: (
        FinalValueMemorySpecializationSignatureCache
    ) = {}
    kernel._current_launch.runtime_arg_metas = infer_kernel_dataclass_arg_types(
        kernel._declared_arg_metas, py_objs, final_value_mem_spec_sig_by_value_id
    )
    has_deferred_error = False
    unstable = False
    for arg_meta in kernel._current_launch.runtime_arg_metas:
        schema = arg_meta.annotation
        if is_runtime_dataclass_schema(schema):
            has_deferred_error |= schema._qd_has_deferred_errors
            unstable |= schema._qd_needs_member_check
    kernel._current_launch.has_deferred_errors = has_deferred_error
    kernel._current_launch.runtime_template_slot_locations = [
        i
        for i in kernel._declared_template_slot_locations
        if not is_runtime_dataclass_schema(
            kernel._current_launch.runtime_arg_metas[i].annotation
        )
    ]
    tuple_slots = [
        i
        for i, meta in enumerate(kernel._current_launch.runtime_arg_metas)
        if hasattr(meta.annotation, "_qd_tuple_plan")
    ]
    for i in tuple_slots:
        plan = kernel._current_launch.runtime_arg_metas[i].annotation._qd_tuple_plan
        if kernel.raise_on_templated_floats:
            plan.validate_templated_floats()
        if i not in kernel._current_launch.runtime_template_slot_locations:
            kernel._current_launch.runtime_template_slot_locations.append(i)
    unstable |= bool(tuple_slots)
    # A dataclass's member types can change without changing the identity of the outer object.
    return final_value_mem_spec_sig_by_value_id, unstable or None


def build_nested_dataclass_mem_spec_sigs(
    raise_on_templated_floats: bool,
    py_args: tuple[Any, ...],
    arg_metas: list[ArgMetadata],
    runtime_template_slot_locations: list[int],
    final_value_mem_spec_sig_by_value_id: (
        FinalValueMemorySpecializationSignatureCache | None
    ),
) -> tuple[
    tuple[tuple[int, tuple[str, ...], Any], ...],
    "OuterDataclassSchemasInDataOrientedArgs",
    bool,
]:
    """Return nested dataclass specialization signatures, their schemas, and whether any schema has deferred errors."""
    outer_dataclass_schemas_in_data_oriented_args = (
        collect_dataclass_schemas_in_data_oriented_args(
            py_args,
            arg_metas,
            runtime_template_slot_locations,
            final_value_mem_spec_sig_by_value_id,
        )
    )
    has_deferred_errors = any(
        schema._qd_has_deferred_errors
        for _, _, schema in outer_dataclass_schemas_in_data_oriented_args
    )
    nested_signatures = tuple(
        (
            index,
            path,
            _build_argument_mem_spec_sig(
                raise_on_templated_floats,
                get_member_at_path(py_args[index], path),
                schema,
                ".".join((arg_metas[index].name, *path)),
                final_value_mem_spec_sig_by_value_id,
            ),
        )
        for index, path, schema in outer_dataclass_schemas_in_data_oriented_args
    )
    return (
        nested_signatures,
        outer_dataclass_schemas_in_data_oriented_args,
        has_deferred_errors,
    )
