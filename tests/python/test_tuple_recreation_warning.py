"""Check the optional warning for repeated tuple allocation."""

import warnings
from dataclasses import dataclass

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("enabled", [False, True])
@test_utils.test(arch=qd.cpu)
def test_tuple_recreation_warning(enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that only new tuples of identical members warn, once per kernel, when diagnostics are enabled."""
    monkeypatch.setenv("QD_WARN_RECREATED_TUPLES", str(int(enabled)))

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
        assert len(recorded) == int(enabled)
        if enabled:
            assert "new tuple for 'values' containing the same objects" in str(recorded[0].message)
        assert run(tuple(members)) == 3
        assert len(recorded) == int(enabled)
