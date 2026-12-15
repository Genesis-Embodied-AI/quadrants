"""Describe an arriving qd.Tuple for compilation and specialization."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quadrants.lang._runtime_tuple_plan import TuplePlan


class TupleAnnotation:
    """Carry the inferred structure of a qd.Tuple independently of its parameter annotation."""

    __slots__ = ("plan",)

    def __init__(self, plan: "TuplePlan") -> None:
        self.plan = plan
