import dataclasses

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("annotation", [object, int | str, tuple | None, "UnknownHandlerAnnotation"])
@test_utils.test()
def test_runtime_tuple_unrolling_and_calls(annotation: object) -> None:
    """Check that arriving tuples select their functions regardless of the declared parameter annotation."""

    @qd.func
    def add(value):
        return value + 1

    @qd.func
    def double(value):
        return value * 2

    @qd.kernel
    def run(handlers: annotation) -> qd.i32:
        value = 1
        for handler in handlers:
            value = handler(value)
        return value

    assert run(qd.Tuple(add, double)) == 4
    assert run(qd.Tuple(double, add)) == 3
    assert run(qd.Tuple()) == 1

    @qd.kernel
    def sum_nested(values: tuple) -> qd.i32:
        result = 0
        for group in values:
            for value in group:
                if qd.static(value == 2):
                    continue
                result += value
        return result

    assert sum_nested(qd.Tuple(qd.Tuple(1, 2), qd.Tuple(), qd.Tuple(3))) == 4


@test_utils.test(raise_on_templated_floats=True)
def test_runtime_handler_tuple_float_policy():
    from typing import Final

    @dataclasses.dataclass(frozen=True)
    class Data:
        bias: Final[float]

    @qd.kernel
    def run(values: tuple):
        for value in values:
            qd.static_print(value)

    with pytest.raises(ValueError, match="Floats not allowed"):
        run(qd.Tuple(Data(1.5)))


@test_utils.test()
def test_unannotated_dataclass_and_tuple_arguments() -> None:
    """Check that unannotated dataclass and tuple arguments use arriving values while scalar arguments still fail."""

    @dataclasses.dataclass
    class State:
        value: int

    @qd.func
    def double(value: qd.i32) -> qd.i32:
        return value * 2

    @qd.kernel
    def run(state, handlers) -> qd.i32:
        value = state.value
        for handler in handlers:
            value = handler(value)
        return value

    state = State(3)
    assert run(state, qd.Tuple(double)) == 6
    state.value = 5
    assert run(state, qd.Tuple()) == 5
    assert run(state, qd.Tuple(double)) == 10
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(3, qd.Tuple(double))
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(state, 3)
