"""Prepare runtime dataclass arguments and build their specialization signatures."""

from typing import TYPE_CHECKING, Any

from quadrants.lang._kernel_specialization_mapper_hotpath import (
    _build_argument_specialization_signature,
)
from quadrants.lang._runtime_typing.dataclass_in_data_oriented import (
    collect_dataclass_schemas_in_data_oriented_args,
)
from quadrants.lang._runtime_typing.dataclass_schemas import (
    infer_kernel_dataclass_arg_types,
)
from quadrants.lang._runtime_typing.types import FinalValueSpecializationSignatureCache
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import get_member_at_path

if TYPE_CHECKING:
    from quadrants.lang.kernel import Kernel


def update_kernel_and_mapper_dataclass_metadata(
    kernel: "Kernel", py_objs: tuple[Any, ...]
) -> FinalValueSpecializationSignatureCache:
    """Update kernel and specialization-launch metadata using the arriving dataclass arguments.

    Updates argument schemas, template slots, cache eligibility, and launch metadata.

    Returns a per-launch cache of validated Final specialization signatures.
    """
    mapper_current_launch = kernel.mapper.mapper_current_launch
    # Per-launch cache: id(value) -> (value, specialization signature); retain the value to verify its identity.
    final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache = {}
    kernel.current_launch.arg_metas = infer_kernel_dataclass_arg_types(
        kernel.orig_arguments, py_objs, final_value_specialization_signature_by_value_id
    )
    mapper_current_launch.arg_metas = kernel.current_launch.arg_metas
    has_deferred_error = False
    unstable = False
    for meta in kernel.current_launch.arg_metas:
        schema = meta.annotation
        if hasattr(schema, "_qd_underlying_dataclass"):
            has_deferred_error |= schema._qd_has_deferred_errors
            unstable |= schema._qd_needs_member_check
    kernel.current_launch.has_deferred_errors = has_deferred_error
    kernel.current_launch.runtime_template_slot_locations = [
        i
        for i in kernel.declared_template_slot_locations
        if not hasattr(kernel.current_launch.arg_metas[i].annotation, "_qd_underlying_dataclass")
    ]
    mapper_current_launch.runtime_template_slot_locations = kernel.current_launch.runtime_template_slot_locations
    # A dataclass's member types can change without changing the identity of the outer object.
    mapper_current_launch.mapping_cache_disabled = unstable or None

    return final_value_specialization_signature_by_value_id


def build_nested_dataclass_specialization_signatures(
    raise_on_templated_floats: bool,
    py_args: tuple[Any, ...],
    arg_metas: list[ArgMetadata],
    runtime_template_slot_locations: list[int],
    runtime_kernel: "Kernel | None",
    is_kernel: bool,
    final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache | None,
) -> tuple[tuple[int, tuple[str, ...], Any], ...]:
    """Collect nested dataclass schemas, update kernel metadata, and return their specialization signatures."""
    launch_arg_schemas = collect_dataclass_schemas_in_data_oriented_args(
        py_args, arg_metas, runtime_template_slot_locations, final_value_specialization_signature_by_value_id
    )
    if is_kernel:
        assert runtime_kernel is not None
        runtime_kernel.current_launch.launch_arg_schemas = launch_arg_schemas
        runtime_kernel.current_launch.has_deferred_errors |= any(
            schema._qd_has_deferred_errors for _, _, schema in launch_arg_schemas
        )

    return tuple(
        (
            index,
            path,
            _build_argument_specialization_signature(
                raise_on_templated_floats,
                get_member_at_path(py_args[index], path),
                schema,
                ".".join((arg_metas[index].name, *path)),
                final_value_specialization_signature_by_value_id,
            ),
        )
        for index, path, schema in launch_arg_schemas
    )
