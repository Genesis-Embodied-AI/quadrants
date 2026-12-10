"""Create annotations describing runtime tuple captures."""

from quadrants.types.annotations import template


def create_tuple_annotation(value: tuple, name: str, raise_on_templated_floats: bool = False) -> template:
    # Runtime schema inference and tuple plans depend on each other.
    # pylint: disable=import-outside-toplevel
    from quadrants.lang._runtime_tuple_plan import TuplePlan

    annotation = template()
    annotation._qd_tuple_plan = TuplePlan(value, name, raise_on_templated_floats)
    return annotation
