from functools import partial
from typing import TYPE_CHECKING, Any, TypeAlias
from weakref import ReferenceType

from quadrants.lang import impl
from quadrants.lang._runtime_typing.specialization_signatures import (
    build_nested_dataclass_mem_spec_sigs,
    update_kernel_dataclass_metadata,
)
from quadrants.lang._runtime_typing.types import (
    FinalValueMemorySpecializationSignatureCache,
)
from quadrants.lang.impl import Program
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.types import ndarray_type

from .. import _warnings
from ._container_aliases import cached_get_container_alias_key
from ._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
    _primitive_types,
)
from ._kernel_types import ArgsHash, KernelSpecializationLaunchContext
from ._optional_annotation import OPTIONAL_ABSENT

if TYPE_CHECKING:
    from quadrants.lang.kernel import Kernel

MemSpecSig: TypeAlias = tuple[Any, ...]


def _destroy_callback(specialization_mapper_ref: ReferenceType["KernelSpecializationMapper"], ref: ReferenceType):
    maybe_kernel_specialization_mapper = specialization_mapper_ref()
    if maybe_kernel_specialization_mapper is not None:
        maybe_kernel_specialization_mapper._mapping_cache.clear()
        maybe_kernel_specialization_mapper._prog_weakref = None


class KernelSpecializationMapper:
    """Map argument specialization signatures to kernel-specialization identifiers."""

    def __init__(
        self,
        declared_arg_metas: list[ArgMetadata],
        declared_template_slot_locations: list[int],
        *,
        is_kernel: bool = False,
    ) -> None:
        self.is_kernel = is_kernel
        self._declared_arg_metas: list[ArgMetadata] = declared_arg_metas
        self._declared_template_slot_locations: list[int] = declared_template_slot_locations
        self.mapping: dict[MemSpecSig, int] = {}
        self._mapping_cache: dict[
            ArgsHash,
            tuple[tuple[int, MemSpecSig], KernelSpecializationLaunchContext, list[ReferenceType]],
        ] = {}
        self._prog_weakref: ReferenceType[Program] | None = None
        self.mapper_current_launch: KernelSpecializationLaunchContext

    def _build_argument_mem_spec_sigs(
        self,
        py_args: tuple[Any, ...],
        final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
    ) -> MemSpecSig:
        """Build one specialization signature per direct argument, returning them as a tuple."""
        # Optional ndarray + None has a distinct signature; the ndarray branch otherwise reads .shape and raises.
        return tuple(
            [
                (
                    OPTIONAL_ABSENT
                    if py_arg is None
                    and kernel_arg.optional
                    and type(kernel_arg.annotation) is ndarray_type.NdarrayType
                    else _build_argument_mem_spec_sig(
                        py_arg,
                        kernel_arg.annotation,
                        kernel_arg.name,
                        final_value_mem_spec_sig_by_value_id,
                    )
                )
                for py_arg, kernel_arg in zip(py_args, self.mapper_current_launch.runtime_arg_metas)
            ]
        )

    def build_kernel_mem_spec_sig(
        self,
        args: tuple[Any, ...],
        final_value_mem_spec_sig_by_value_id: FinalValueMemorySpecializationSignatureCache | None = None,
        kernel: "Kernel | None" = None,
    ) -> tuple[int, MemSpecSig]:
        """Find or assign a specialization for the whole kernel call.

        Return (specialization_id, specialization_signature).
        """
        num_args = len(self._declared_arg_metas)
        if len(args) != num_args:
            raise TypeError(f"{num_args} argument(s) needed but {len(args)} provided.")

        # Keep track of quadrants runtime to automatically clear cache if destroyed
        if self._prog_weakref is None:
            prog = impl.get_runtime().prog
            assert prog is not None
            self._prog_weakref = ReferenceType(prog, partial(_destroy_callback, ReferenceType(self)))
        else:
            # Since we already store a weak reference to quadrants program, it is much faster to use it rather than
            # paying the overhead of calling pybind11 functions (~200ns vs 5ns).
            prog = self._prog_weakref()
        assert prog is not None

        # Use argument identities for the shortcut cache; misses fall back to the full specialization signature.
        args_hash: ArgsHash = tuple([id(arg) for arg in args])
        cached_entry = self._mapping_cache.get(args_hash)
        if cached_entry is not None:
            result, mapper_current_launch, _ = cached_entry
            self.mapper_current_launch = mapper_current_launch
            if self.is_kernel:
                assert kernel is not None
                kernel._current_launch.runtime_arg_metas = mapper_current_launch.runtime_arg_metas
                kernel._current_launch.has_deferred_errors = mapper_current_launch.has_deferred_errors
                kernel._current_launch.outer_dataclass_schemas_in_data_oriented_args = (
                    mapper_current_launch.outer_dataclass_schemas_in_data_oriented_args
                )
                kernel._current_launch.runtime_template_slot_locations = (
                    mapper_current_launch.runtime_template_slot_locations
                )
            return result

        arg_metas = self._declared_arg_metas
        runtime_template_slot_locations = self._declared_template_slot_locations
        if self.is_kernel:
            assert kernel is not None
            final_value_mem_spec_sig_by_value_id = update_kernel_dataclass_metadata(kernel, args)
            arg_metas = kernel._current_launch.runtime_arg_metas
            runtime_template_slot_locations = kernel._current_launch.runtime_template_slot_locations

        nested_signatures, outer_dataclass_schemas_in_data_oriented_args, has_deferred_errors = (
            build_nested_dataclass_mem_spec_sigs(
                args,
                arg_metas,
                runtime_template_slot_locations,
                final_value_mem_spec_sig_by_value_id,
            )
        )
        if self.is_kernel:
            assert kernel is not None
            kernel._current_launch.outer_dataclass_schemas_in_data_oriented_args = (
                outer_dataclass_schemas_in_data_oriented_args
            )
            kernel._current_launch.has_deferred_errors |= has_deferred_errors
            has_deferred_errors = kernel._current_launch.has_deferred_errors
        self.mapper_current_launch = mapper_current_launch = KernelSpecializationLaunchContext(
            arg_metas,
            runtime_template_slot_locations,
            has_deferred_errors,
            outer_dataclass_schemas_in_data_oriented_args,
        )
        specialization_signature = (
            self._build_argument_mem_spec_sigs(args, final_value_mem_spec_sig_by_value_id)
            + (cached_get_container_alias_key(args),)
            + nested_signatures
        )
        try:
            specialization_id = self.mapping[specialization_signature]
        except KeyError:
            specialization_id = self.mapping[specialization_signature] = len(self.mapping)

        def _evict_callback(ref: ReferenceType) -> None:
            """Remove the cache entry when a tracked argument is destroyed."""
            self._mapping_cache.pop(args_hash, None)

        try:
            # Primitive values cannot be weakly referenced; their identities distinguish them in the cache key.
            argument_weak_refs = [
                ReferenceType(arg, _evict_callback) for arg in args if type(arg) not in _primitive_types
            ]
            self._mapping_cache[args_hash] = (
                (specialization_id, specialization_signature),
                mapper_current_launch,
                argument_weak_refs,
            )
        except TypeError as e:
            _warnings.warn_uncacheable_weakref(e)

        return (specialization_id, specialization_signature)
