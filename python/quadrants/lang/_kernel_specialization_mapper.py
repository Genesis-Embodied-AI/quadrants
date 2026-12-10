from dataclasses import dataclass
from functools import partial
from typing import Any, TypeAlias
from weakref import ReferenceType, WeakKeyDictionary

from quadrants.lang import impl
from quadrants.lang.impl import Program
from quadrants.lang.kernel_arguments import ArgMetadata
from quadrants.lang.util import is_data_oriented
from quadrants.types import ndarray_type

from .. import _warnings
from ._container_aliases import get_container_alias_key
from ._kernel_specialization_mapper_hotpath import (
    _build_argument_mem_spec_sig,
    _primitive_types,
    _struct_nd_paths_for,
    annotation_has_final_subtree,
)
from ._kernel_types import ArgsHash
from ._optional_annotation import OPTIONAL_ABSENT

# Whether an arg of this class contributes to the args_hash ndarray-id walk in
# ``KernelSpecializationMapper.build_kernel_mem_spec_sig``. Only the decision is per class; the paths themselves must
# stay per instance, since a @qd.data_oriented class can have a different attribute structure per instance (Genesis
# ``DataManager``). Weak keys avoid retaining user classes and their kernels, which can keep the runtime alive during
# shutdown.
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


MemSpecSig: TypeAlias = tuple[Any, ...]


@dataclass
class _MappingCacheEntry:
    """Keep argument-lifetime tracking and used-reference registration with the existing mapping result."""

    result: tuple[int, MemSpecSig]
    argument_weak_refs: list[ReferenceType]
    references_frozen: bool = False


def _destroy_callback(specialization_mapper_ref: ReferenceType["KernelSpecializationMapper"], ref: ReferenceType):
    maybe_kernel_specialization_mapper = specialization_mapper_ref()
    if maybe_kernel_specialization_mapper is not None:
        maybe_kernel_specialization_mapper._mapping_cache.clear()
        maybe_kernel_specialization_mapper._prog_weakref = None


class KernelSpecializationMapper:
    """Map argument specialization signatures to kernel-specialization identifiers."""

    def __init__(self, declared_arg_metas: list[ArgMetadata], declared_template_slot_locations: list[int]) -> None:
        self._declared_arg_metas: list[ArgMetadata] = declared_arg_metas
        self.num_args: int = len(declared_arg_metas)
        self._declared_template_slot_locations: list[int] = declared_template_slot_locations
        self.mapping: dict[MemSpecSig, int] = {}
        self._mapping_cache: dict[ArgsHash, _MappingCacheEntry] = {}
        self._current_mapping_entry: _MappingCacheEntry | None = None
        self._prog_weakref: ReferenceType[Program] | None = None
        self._args_have_final_fields: bool | None = None

    def _build_argument_mem_spec_sigs(self, raise_on_templated_floats: bool, py_args: tuple[Any, ...]) -> MemSpecSig:
        # Optional ndarray + None gets its own mem_spec_sig: _build_argument_mem_spec_sig's NdarrayType branch reads
        # .shape and raises on None.
        return tuple(
            [
                (
                    OPTIONAL_ABSENT
                    if py_arg is None
                    and kernel_arg.optional
                    and type(kernel_arg.annotation) is ndarray_type.NdarrayType
                    else _build_argument_mem_spec_sig(
                        raise_on_templated_floats, py_arg, kernel_arg.annotation, kernel_arg.name
                    )
                )
                for py_arg, kernel_arg in zip(py_args, self._declared_arg_metas)
            ]
        )

    def build_kernel_mem_spec_sig(
        self, raise_on_templated_floats: bool, args: tuple[Any, ...]
    ) -> tuple[int, MemSpecSig]:
        self._current_mapping_entry = None
        if len(args) != self.num_args:
            raise TypeError(f"{self.num_args} argument(s) needed but {len(args)} provided.")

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
        # Final values need validation on every launch; a cache hit would skip it.
        cache_disabled = self._args_have_final_fields
        if cache_disabled is None:
            cache_disabled = self._args_have_final_fields = any(
                annotation_has_final_subtree(kernel_arg.annotation) for kernel_arg in self._declared_arg_metas
            )

        if not cache_disabled:
            cached_entry = self._mapping_cache.get(args_hash)
            if cached_entry is not None:
                self._current_mapping_entry = cached_entry
                return cached_entry.result

        # A new mapping can use references that earlier kernels left unused and therefore unfrozen.
        alias_key = get_container_alias_key(args, refresh=True)
        specialization_signature = self._build_argument_mem_spec_sigs(raise_on_templated_floats, args) + (alias_key,)
        try:
            specialization_id = self.mapping[specialization_signature]
        except KeyError:
            specialization_id = self.mapping[specialization_signature] = len(self.mapping)

        # Skip the store too when disabled, so the read above always misses and every launch revalidates.
        if not cache_disabled:

            def _evict_callback(ref: ReferenceType) -> None:
                """Remove the cache entry when a tracked argument is destroyed."""
                self._mapping_cache.pop(args_hash, None)

            try:
                # Note that it is necessary to handle primitive types separately because it does not make sense to use
                # these arguments to track the lifetime of the corresponding cache entry and taking weakref of primitive
                # types if forbidden anyway.
                argument_weak_refs = [
                    ReferenceType(arg, _evict_callback) for arg in args if type(arg) not in _primitive_types
                ]
                entry = _MappingCacheEntry((specialization_id, specialization_signature), argument_weak_refs)
                self._mapping_cache[args_hash] = entry
                self._current_mapping_entry = entry
            except TypeError as e:
                _warnings.warn_uncacheable_weakref(e)

        return (specialization_id, specialization_signature)
