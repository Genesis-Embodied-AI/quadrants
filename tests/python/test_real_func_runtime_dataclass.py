from dataclasses import dataclass
from typing import Final

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("shared", [False, True])
@test_utils.test(arch=qd.cpu)
def test_real_func_runtime_dataclass(shared: bool) -> None:
    """Real functions receive live scalar and array members, including nested and aliased dataclasses."""

    @dataclass
    class State:
        value: str
        array: str

    @dataclass
    class Outer:
        state: State

    @qd.real_func
    def read(first: qd.RuntimeTyped, second: qd.RuntimeTyped) -> qd.f32:
        return first.state.value + second.state.value + first.state.array[0]

    @qd.func
    def forward(first: qd.RuntimeTyped, second: qd.RuntimeTyped):
        return read(first, second)

    @qd.kernel
    def run(first: qd.RuntimeTyped, second: qd.RuntimeTyped) -> qd.f32:
        return forward(first, second) + first.state.value

    array = qd.ndarray(qd.f32, shape=1)
    array[0] = 5
    first = Outer(State(3, array))
    second = first if shared else Outer(State(7, array))
    assert run(first, second) == 2 * first.state.value + second.state.value + 5
    first.state.value = 2.5
    array[0] = 9
    assert run(first, second) == 2 * first.state.value + second.state.value + 9


@test_utils.test(arch=qd.cpu)
def test_real_func_runtime_dataclass_final() -> None:
    """Final values specialize real functions, and nested real-function calls preserve runtime members."""

    @dataclass(frozen=True)
    class State:
        value: int
        scale: Final
        unused: object

    @qd.real_func
    def inner(state: qd.RuntimeTyped) -> qd.i32:
        return state.value * qd.static(state.scale)

    @qd.real_func
    def outer(state: qd.RuntimeTyped) -> qd.i32:
        return inner(state) + 1

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return outer(state)

    assert run(State(3, 2, set())) == 7
    assert run(State(4, 3, set())) == 13
