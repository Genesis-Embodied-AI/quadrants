"""Infer tuple schemas and retain stable descriptions through weak identity keys."""

from typing import TYPE_CHECKING, Any, cast

from quadrants.lang import impl
from quadrants.lang._qd_tuples import Tuple
from quadrants.lang._weak_identity_cache import WeakIdentityCache
from quadrants.types.annotations import template

if TYPE_CHECKING:
    from quadrants.lang._runtime_tuple_plan import TuplePlan

_schemas: WeakIdentityCache["TuplePlan"] = WeakIdentityCache()
_reset_registered = False


def create_tuple_annotation(value: Tuple, name: str) -> template:
    # Runtime schema inference and tuple schemas depend on each other.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._runtime_tuple_plan import TuplePlan

    global _reset_registered
    if not _reset_registered:
        impl.on_reset(_schemas.clear)
        _reset_registered = True
    plan = _schemas.get(value)
    if plan is None:
        plan = TuplePlan(value, name)
        if not plan.needs_member_check:
            _schemas[value] = plan
    annotation = template()
    cast(Any, annotation)._qd_tuple_plan = plan
    return annotation
