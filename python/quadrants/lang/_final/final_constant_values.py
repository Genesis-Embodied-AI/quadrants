"""Validate scalar constant values and construct their specialization signatures."""

import enum
from typing import TYPE_CHECKING, Any

import numpy as np

from quadrants.lang._final.final_class_identity import (
    _is_supported_builtin_scalar_type,
    _pack_f64,
    _subclass_identity,
    _unpack_u64,
)
from quadrants.lang._final.final_enum_validation import _reject_stateful_enum_member
from quadrants.lang._kernel_types import SpecSigTarget

MEM_SPEC_SIG = SpecSigTarget.MEMORY

if TYPE_CHECKING:
    from quadrants.lang._runtime_typing.types import (
        ScalarConstantMemorySignatureCache,
    )

# Separate constants that Python considers equal, such as True, 1, and an IntEnum member.
_FLOAT_SPEC_SIG_TAG = "f64"
_ENUM_SPEC_SIG_TAG = "enum"
_SCALAR_SPEC_SIG_TAG = "scalar"


def _build_enum_member_map_spec_sig(cls: type, spec_sig_target: SpecSigTarget) -> tuple:
    """Build a specialization signature for every enum member's name and value.

    Include siblings because compiled code can access them through the selected member's class.
    """
    member_map = getattr(cls, "_member_map_", None)
    if not isinstance(member_map, dict):
        return ()
    return tuple(
        (name, get_constant_value_spec_sig(member.value, spec_sig_target, allow_numpy=False))
        for name, member in member_map.items()
    )


# FIXME: Cache enum validation and specialization signatures under the documented immutability assumption.
# Benchmark this before migrating frequently used Genesis Config objects to dataclass Final fields.
def get_constant_value_spec_sig(
    value: Any, spec_sig_target: SpecSigTarget, *, allow_numpy: bool = True
) -> tuple[Any, ...]:
    """Validate a scalar constant and build its specialization signature.

    Final callers and enum payloads disable NumPy support to retain their existing validation.

    MEMORY uses class identity. DISK requires classes to be resolvable by their module and qualified name; otherwise
    raise UncacheableFinalValueError so fastcache can skip this call.

    Keep distinct constants separate even when Python considers them equal, such as True and 1 or an IntEnum member and
    its integer value. Float keys preserve exact bits, including signed zero and NaN payloads.

    Revalidate on each launch so a later change to a constant's class cannot silently reuse compiled code.
    """
    if (
        allow_numpy
        and isinstance(value, np.generic)
        and type(value) is value.dtype.type
        and value.dtype.kind in ("b", "i", "u", "f")
        and value.dtype.itemsize <= 8
    ):
        return ("numpy", value.dtype.str, value.tobytes())

    if type(value) is float:
        return (_FLOAT_SPEC_SIG_TAG, _unpack_u64(_pack_f64(value))[0])
    if isinstance(value, enum.Enum):
        # Before the `float`/`int` branches so a mixed-in enum keys by identity, not value.
        _reject_stateful_enum_member(value)
        cls = type(value)
        value_spec_sig = get_constant_value_spec_sig(value.value, spec_sig_target, allow_numpy=False)
        member_map_spec_sig = _build_enum_member_map_spec_sig(cls, spec_sig_target)
        return (
            _ENUM_SPEC_SIG_TAG,
            *_subclass_identity(cls, spec_sig_target),
            value.name,
            value_spec_sig,
            member_map_spec_sig,
        )
    cls = type(value)
    if not _is_supported_builtin_scalar_type(cls):
        raise TypeError(
            f"Received {cls.__module__}.{cls.__qualname__}, which is not a supported "
            "compile-time constant. Use an exact builtin bool, int, float or str, or a supported enum member. "
            "Custom scalar subclasses are not supported. "
            + (
                "Only supported NumPy numeric scalars are accepted."
                if allow_numpy
                else "NumPy scalars are not supported."
            )
        )
    return (_SCALAR_SPEC_SIG_TAG, cls.__module__, cls.__qualname__, value)


def cached_get_final_value_mem_spec_sig(
    value: object, final_value_mem_spec_sig_by_value_id: "ScalarConstantMemorySignatureCache | None"
) -> tuple[Any, ...]:
    """Return a cached Final-value specialization signature, or validate, build, and cache it for this kernel call."""
    cached = (
        final_value_mem_spec_sig_by_value_id.get(id(value))
        if final_value_mem_spec_sig_by_value_id is not None
        else None
    )
    if cached is not None and cached[0] is value:
        return cached[1]
    mem_spec_sig = get_constant_value_spec_sig(value, spec_sig_target=MEM_SPEC_SIG, allow_numpy=False)
    if final_value_mem_spec_sig_by_value_id is not None:
        final_value_mem_spec_sig_by_value_id[id(value)] = (value, mem_spec_sig)
    return mem_spec_sig


def cached_get_constant_value_mem_spec_sig(
    value: object, final_value_mem_spec_sig_by_value_id: "ScalarConstantMemorySignatureCache | None"
) -> tuple[Any, ...]:
    """Return or cache a scalar constant's memory signature for this kernel call."""
    cached = (
        final_value_mem_spec_sig_by_value_id.get(id(value))
        if final_value_mem_spec_sig_by_value_id is not None
        else None
    )
    if cached is not None and cached[0] is value:
        return cached[1]

    spec_sig = get_constant_value_spec_sig(value, spec_sig_target=MEM_SPEC_SIG)
    if final_value_mem_spec_sig_by_value_id is not None:
        final_value_mem_spec_sig_by_value_id[id(value)] = (value, spec_sig)
    return spec_sig
