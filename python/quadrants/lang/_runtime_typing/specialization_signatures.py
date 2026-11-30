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
    kernel: "Kernel", py_objs: tuple[Any, ...], args_hash: tuple[int, ...] | None = None
) -> FinalValueSpecializationSignatureCache | None:
    """Update kernel and mapper metadata using the arriving dataclass arguments.

    Updates argument schemas, template slots, cache eligibility, and launch metadata.
    Reuses existing metadata when the metadata-cache checks pass.

    Returns a per-call cache of validated Final specialization signatures, or None when existing metadata is reused.
    """
    compiler_settings = (id(kernel.runtime.default_ip), id(kernel.runtime.default_fp))
    # Reuse the existing schemas when the tuple of argument IDs and compiler settings match, and the mapper still
    # tracks a live cache entry for these arguments. Final fields in direct dataclass arguments, including nested
    # dataclasses, disable this shortcut by setting _runtime_metadata_args_hash to None.
    if (
        args_hash is not None
        and kernel._runtime_metadata_args_hash == args_hash
        and kernel._runtime_metadata_compiler_settings == compiler_settings
        and kernel.mapper._mapping_cache_tracker.get(args_hash)
    ):
        return None

    # Clear this kernel's cached specialization results when compiler settings change: the cache keys contain
    # argument identities, not compiler settings, so old results could select the wrong specialization. We assume
    # settings change infrequently; alternating settings between calls repeatedly clears the cache and reduces reuse.
    if (
        kernel._runtime_metadata_compiler_settings is not None
        and kernel._runtime_metadata_compiler_settings != compiler_settings
    ):
        kernel.mapper._mapping_cache.clear()
        kernel.mapper._mapping_cache_tracker.clear()
    kernel._launch_arg_schemas = ()
    # Per-call cache: id(value) -> (value, specialization signature); retain the value to verify its identity.
    final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache = {}
    kernel.arg_metas = infer_kernel_dataclass_arg_types(
        kernel.orig_arguments, py_objs, final_value_specialization_signature_by_value_id
    )
    kernel.mapper.arguments = kernel.arg_metas
    has_deferred_error = False
    unstable = False
    for meta in kernel.arg_metas:
        schema = meta.annotation
        if hasattr(schema, "_qd_underlying_dataclass"):
            has_deferred_error |= schema._qd_has_deferred_errors
            unstable |= schema._qd_needs_member_check
    kernel._runtime_has_deferred = has_deferred_error
    kernel.template_slot_locations = [
        i
        for i in kernel.original_template_slot_locations
        if not hasattr(kernel.arg_metas[i].annotation, "_qd_underlying_dataclass")
    ]
    kernel.mapper.template_slot_locations = kernel.template_slot_locations
    # A dataclass's member types can change without changing the identity of the outer object.
    kernel.mapper._mapping_cache_disabled = unstable or None
    kernel._runtime_metadata_args_hash = args_hash if not unstable and not has_deferred_error else None
    kernel._runtime_metadata_compiler_settings = compiler_settings

    return final_value_specialization_signature_by_value_id


def build_nested_dataclass_specialization_signatures(
    raise_on_templated_floats: bool,
    py_args: tuple[Any, ...],
    arg_metas: list[ArgMetadata],
    template_slot_locations: list[int],
    runtime_kernel: "Kernel | None",
    final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache | None,
) -> tuple[tuple[int, tuple[str, ...], Any], ...]:
    """Collect nested dataclass schemas, update kernel metadata, and return their specialization signatures."""
    launch_arg_schemas = collect_dataclass_schemas_in_data_oriented_args(
        py_args, arg_metas, template_slot_locations, final_value_specialization_signature_by_value_id
    )
    if runtime_kernel is not None:
        runtime_kernel._launch_arg_schemas = launch_arg_schemas
        runtime_kernel._runtime_has_deferred |= any(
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
