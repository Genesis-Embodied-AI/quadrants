import dataclasses

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("callable_objects", [False, True])
@pytest.mark.parametrize("annotation", [object, int | str, tuple | None, "UnknownHandlerAnnotation"])
@test_utils.test()
def test_runtime_tuple_unrolling_and_calls(annotation: object, callable_objects: bool) -> None:
    """Check tuples call functions or data-oriented handlers with qd.func __call__, regardless of annotation.

    Each callable handler stores the function it forwards to. Reordering handlers changes the result, and an empty
    tuple leaves the value unchanged.
    """

    @qd.func
    def add(value):
        return value + 1

    @qd.func
    def double(value):
        return value * 2

    @qd.data_oriented
    class Handler:
        def __init__(self, function) -> None:
            self.function = function

        @qd.func
        def __call__(self, value):
            return self.function(value)

    add_handler = Handler(add) if callable_objects else add
    double_handler = Handler(double) if callable_objects else double

    @qd.kernel
    def run(handlers: annotation) -> qd.i32:
        value = 1
        for handler in handlers:
            value = handler(value)
        return value

    assert run(qd.Tuple(add_handler, double_handler)) == 4
    assert run(qd.Tuple(double_handler, add_handler)) == 3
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


@test_utils.test()
def test_unannotated_dataclass_and_tuple_arguments() -> None:
    """Check that unannotated dataclass and tuple arguments use arriving values while scalar arguments still fail."""

    @dataclasses.dataclass(frozen=True)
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
    state = State(5)
    assert run(state, qd.Tuple()) == 5
    assert run(state, qd.Tuple(double)) == 10
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(3, qd.Tuple(double))
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(state, 3)
