from functools import partial
from typing import Any, TypeAlias
from weakref import ReferenceType, WeakKeyDictionary

from quadrants.lang import impl
from quadrants.lang._runtime_typing.specialization_signatures import (
    build_nested_dataclass_specialization_signatures,
    update_kernel_and_mapper_dataclass_metadata,
)
from quadrants.lang._runtime_typing.types import FinalValueSpecializationSignatureCache
from quadrants.lang.impl import Program
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_data_oriented
from quadrants.types import ndarray_type

from .. import _warnings
from ._container_aliases import cached_get_container_alias_key
from ._kernel_specialization_mapper_hotpath import (
    _build_argument_specialization_signature,
    _primitive_types,
    _struct_nd_paths_for,
    annotation_has_final_subtree,
)
from ._kernel_types import ArgsHash, KernelSpecializationLaunchContext
from ._optional_annotation import OPTIONAL_ABSENT

# Whether an arg of this class contributes to the args_hash ndarray-id walk in
# ``KernelSpecializationMapper.build_kernel_specialization_signature``. Only the decision is per class; the paths
# themselves must stay per instance, since a @qd.data_oriented class can have a different attribute structure per
# instance (Genesis ``DataManager``). Weak keys avoid retaining user classes and their kernels, which can keep the
# runtime alive during shutdown.
_class_needs_ndarray_member_walk: WeakKeyDictionary[type, object] = WeakKeyDictionary()
_SKIP = object()
_PER_INSTANCE = object()


def _classify_disposition(arg: Any) -> object:
    """Return ``_SKIP`` (no per-call walk for this class) or ``_PER_INSTANCE``.

    ``_qd_stable_members`` promises ndarray members are never reassigned, so the walk can be skipped. It is a
    launch-time hint only and has no bearing on fastcache keys."""
    if not is_data_oriented(arg):
        return _SKIP
    if type(arg).__dict__.get("_qd_stable_members"):
        return _SKIP
    return _PER_INSTANCE


SpecializationSignature: TypeAlias = tuple[Any, ...]


def _destroy_callback(specialization_mapper_ref: ReferenceType["KernelSpecializationMapper"], ref: ReferenceType):
    maybe_kernel_specialization_mapper = specialization_mapper_ref()
    if maybe_kernel_specialization_mapper is not None:
        maybe_kernel_specialization_mapper._mapping_cache.clear()
        maybe_kernel_specialization_mapper._mapping_cache_tracker.clear()
        maybe_kernel_specialization_mapper._prog_weakref = None


class KernelSpecializationMapper:
    """Map argument specialization signatures to kernel-specialization identifiers."""

    def __init__(self, arguments: list[ArgMetadata], declared_template_slot_locations: list[int]) -> None:
        self._declared_arg_metas: list[ArgMetadata] = arguments
        self._declared_template_slot_locations: list[int] = declared_template_slot_locations
        self.mapping: dict[SpecializationSignature, int] = {}
        self._mapping_cache: dict[
            ArgsHash, tuple[tuple[int, SpecializationSignature], list[ArgMetadata] | None, list[int]]
        ] = {}
        self._mapping_cache_tracker: dict[ArgsHash, list[ReferenceType | None]] = {}
        self._mapping_cache_compiler_settings: tuple[int, int] | None = None
        self._prog_weakref: ReferenceType[Program] | None = None
        # Whether a Final-bearing argument disables the instance-keyed ``_mapping_cache`` (see
        # ``annotation_has_final_subtree``). Computed lazily on first ``build_kernel_specialization_signature`` so its
        # ``Final`` validation runs then.
        self._declared_args_disable_mapping_cache: bool | None = None
        self.mapper_current_launch = self.create_launch_context()

    def create_launch_context(self) -> KernelSpecializationLaunchContext:
        """Create per-launch metadata from declarations, reusing their cached Final classification."""
        return KernelSpecializationLaunchContext(
            self._declared_arg_metas, self._declared_template_slot_locations, self._declared_args_disable_mapping_cache
        )

    def _build_argument_specialization_signatures(
        self,
        raise_on_templated_floats: bool,
        args: tuple[Any, ...],
        final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache | None = None,
    ) -> SpecializationSignature:
        """Build one specialization signature per direct argument, returning them as a tuple."""
        # Optional ndarray + None has a distinct signature: the ndarray branch otherwise reads .shape and raises on None.
        return tuple(
            [
                (
                    OPTIONAL_ABSENT
                    if arg is None and kernel_arg.optional and type(kernel_arg.annotation) is ndarray_type.NdarrayType
                    else _build_argument_specialization_signature(
                        raise_on_templated_floats,
                        arg,
                        kernel_arg.annotation,
                        kernel_arg.name,
                        final_value_specialization_signature_by_value_id,
                    )
                )
                for arg, kernel_arg in zip(args, self.mapper_current_launch.arg_metas)
            ]
        )

    def build_kernel_specialization_signature(
        self,
        raise_on_templated_floats: bool,
        args: tuple[Any, ...],
        final_value_specialization_signature_by_value_id: FinalValueSpecializationSignatureCache | None = None,
        runtime_kernel=None,
    ) -> tuple[int, SpecializationSignature]:
        """Find or assign a specialization for the whole kernel call.

        Return (specialization_id, specialization_signature).
        """
        self.mapper_current_launch = self.create_launch_context()
        mapper_current_launch = self.mapper_current_launch

        num_args = len(mapper_current_launch.arg_metas)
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

        runtime = impl.get_runtime()
        compiler_settings = (id(runtime.default_ip), id(runtime.default_fp))
        # Clear this kernel's cached specialization results when compiler settings change: the cache keys contain
        # argument identities, not compiler settings, so old results could select the wrong specialization. We assume
        # settings change infrequently; alternating settings between calls repeatedly clears the cache and reduces reuse.
        if (
            self._mapping_cache_compiler_settings is not None
            and self._mapping_cache_compiler_settings != compiler_settings
        ):
            self._mapping_cache.clear()
            self._mapping_cache_tracker.clear()
        self._mapping_cache_compiler_settings = compiler_settings

        # Use argument identities for the shortcut cache; misses fall back to the full specialization signature.
        args_hash: ArgsHash = tuple([id(arg) for arg in args])
        # Include array-member identities so replacing an array cannot reuse a mapping for its previous dtype or rank.
        # Search template arguments, which include data-oriented objects.
        nd_ids: list = []
        for i in self._declared_template_slot_locations:
            arg = args[i]
            cls = type(arg)
            disposition = _class_needs_ndarray_member_walk.get(cls)
            if disposition is None:
                disposition = _classify_disposition(arg)
                _class_needs_ndarray_member_walk[cls] = disposition
            if disposition is _SKIP:
                continue
            # PERF: Inline the cached-path lookup to avoid a helper call on each launch.
            try:
                paths = arg.__dict__["_qd_nd_paths"]
            except (AttributeError, KeyError):
                paths = _struct_nd_paths_for(arg)
            if not paths:
                continue
            for chain in paths:
                v = arg
                for a in chain:
                    v = getattr(v, a)
                nd_ids.append(id(v))
        if nd_ids:
            args_hash = args_hash + tuple(nd_ids)
        # Entries are stored only when their specialization and metadata are reusable by argument identity.
        mapping_cache_tracker = self._mapping_cache_tracker.get(args_hash)
        if mapping_cache_tracker:
            result, arg_metas, runtime_template_slot_locations = self._mapping_cache[args_hash]
            if runtime_kernel is None or arg_metas is not None:
                if arg_metas is not None:
                    mapper_current_launch.arg_metas = arg_metas
                mapper_current_launch.runtime_template_slot_locations = runtime_template_slot_locations
                mapper_current_launch.mapping_cache_disabled = False
                if runtime_kernel is not None:
                    runtime_kernel.current_launch.arg_metas = arg_metas
                    runtime_kernel.current_launch.has_deferred_errors = False
                    runtime_kernel.current_launch.runtime_template_slot_locations = runtime_template_slot_locations
                return result

        if runtime_kernel is not None:
            final_value_specialization_signature_by_value_id = update_kernel_and_mapper_dataclass_metadata(
                runtime_kernel, args
            )

        # A Final-bearing argument disables this cache: reusing a cached specialization would skip
        # ``_build_argument_specialization_signatures()`` and
        # its per-launch ``validate_value_for_final_field_and_get_key`` revalidation. Final-free mappers are unaffected.
        cache_disabled = mapper_current_launch.mapping_cache_disabled
        if cache_disabled is None:
            cache_disabled = any(
                annotation_has_final_subtree(kernel_arg.annotation) for kernel_arg in mapper_current_launch.arg_metas
            )
            if mapper_current_launch.arg_metas is self._declared_arg_metas:
                self._declared_args_disable_mapping_cache = cache_disabled
        mapper_current_launch.mapping_cache_disabled = cache_disabled

        nested_signatures = build_nested_dataclass_specialization_signatures(
            raise_on_templated_floats,
            args,
            mapper_current_launch.arg_metas,
            mapper_current_launch.runtime_template_slot_locations,
            runtime_kernel,
            final_value_specialization_signature_by_value_id,
        )
        # This cache uses argument identities. A nested dataclass member can change type while the containing
        # data-oriented argument keeps the same identity.
        cache_disabled |= bool(nested_signatures)
        if runtime_kernel is not None:
            cache_disabled |= runtime_kernel.current_launch.has_deferred_errors
        mapper_current_launch.mapping_cache_disabled = cache_disabled
        specialization_signature = (
            self._build_argument_specialization_signatures(
                raise_on_templated_floats, args, final_value_specialization_signature_by_value_id
            )
            + (cached_get_container_alias_key(args),)
            + nested_signatures
        )
        try:
            specialization_id = self.mapping[specialization_signature]
        except KeyError:
            specialization_id = self.mapping[specialization_signature] = len(self.mapping)

        # Skip the store too when disabled, so the read above always misses and every launch revalidates.
        if not cache_disabled:
            # Note that it is important to prepend the cache tracker with 'None' to avoid misclassifying no argument with
            # expired cache entry caused by deallocated argument.
            mapping_cache_tracker_: list[ReferenceType | None] = [None]

            # Clear the tracker (original invalidation) and also remove the stale
            # dict entries so they do not accumulate indefinitely.
            def _evict_callback(ref, _tracker=mapping_cache_tracker_, _self=self, _hash=args_hash):
                _tracker.clear()
                _self._mapping_cache.pop(_hash, None)
                _self._mapping_cache_tracker.pop(_hash, None)

            try:
                # Note that it is necessary to handle primitive types separately because it does not make sense to use
                # these arguments to track the lifetime of the corresponding cache entry and taking weakref of primitive
                # types if forbidden anyway.
                mapping_cache_tracker_ += [
                    ReferenceType(arg, _evict_callback) for arg in args if type(arg) not in _primitive_types
                ]
                self._mapping_cache_tracker[args_hash] = mapping_cache_tracker_
                self._mapping_cache[args_hash] = (
                    (specialization_id, specialization_signature),
                    mapper_current_launch.arg_metas if runtime_kernel is not None else None,
                    mapper_current_launch.runtime_template_slot_locations,
                )
            except TypeError as e:
                _warnings.warn_uncacheable_weakref(e)

        return (specialization_id, specialization_signature)
