"""Check the warning for repeated tuple allocation."""

import warnings
from dataclasses import dataclass

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(arch=qd.cpu)
def test_tuple_recreation_warning() -> None:
    """Check that new tuples of identical members warn once, while reused tuples and equal but distinct members do not."""

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.kernel
    def run(values: tuple) -> qd.i32:
        return values[0].value + values[1].value

    members = [State(1), State(2)]
    original = tuple(members)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        assert run(original) == 3
        assert run(original) == 3
        members = [State(1), State(2)]
        assert run(tuple(members)) == 3
        assert not recorded
        assert run(tuple(members)) == 3
        assert len(recorded) == 1
        assert "new tuple for 'values' containing the same objects" in str(recorded[0].message)
        assert run(tuple(members)) == 3
        assert len(recorded) == 1
