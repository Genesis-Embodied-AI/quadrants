"""Infer tuple schemas and retain stable descriptions through weak identity keys."""

from typing import TYPE_CHECKING

from quadrants._tuple import Tuple
from quadrants.lang import impl
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.types.annotations import template

if TYPE_CHECKING:
    from quadrants.lang._runtime_tuple_plan import TuplePlan

_schemas: WeakIdentityCache[dict[bool, "TuplePlan"]] = WeakIdentityCache()
_reset_registered = False


def create_tuple_annotation(value: Tuple, name: str, raise_on_templated_floats: bool = False) -> template:
    # Runtime schema inference and tuple schemas depend on each other.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._runtime_tuple_plan import TuplePlan

    global _reset_registered
    if not _reset_registered:
        impl.on_reset(_schemas.clear)
        _reset_registered = True
    entries = _schemas.get(value)
    plan = entries.get(raise_on_templated_floats) if entries is not None else None
    if plan is None:
        plan = TuplePlan(value, name, raise_on_templated_floats)
        if not plan.needs_member_check:
            if entries is None:
                entries = {}
                _schemas[value] = entries
            entries[raise_on_templated_floats] = plan
    annotation = template()
    annotation._qd_tuple_plan = plan
    return annotation
