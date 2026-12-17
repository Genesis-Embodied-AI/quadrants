import dataclasses
import typing
from pathlib import Path

import numpy as np
import pytest
from pydantic import BaseModel

import quadrants as qd
from quadrants.lang.exception import QuadrantsRuntimeTypeError

from tests.helpers import test_utils
from tests.helpers.fastcache import run_in_fresh_process


@pytest.mark.parametrize("fastcache", [False, True])
@pytest.mark.parametrize("present_first", [False, True])
@test_utils.test(arch=qd.cpu)
def test_optional_dataclass_specialization(fastcache: bool, present_first: bool) -> None:
    """Check alternating absent and present arguments reuse two specializations and preserve following arguments."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: qd.Tensor
        scale: float

    @qd.kernel(fastcache=fastcache)
    def add(first: float, state: State | None, out: qd.Tensor, last: float) -> None:
        for i in range(out.shape[0]):
            out[i] = first + last
            if qd.static(state is not None):
                out[i] += state.value[i] * state.scale
            if qd.static(None is state):
                out[i] += 1.0

    out = qd.ndarray(qd.f32, shape=4)
    first = qd.ndarray(qd.f32, shape=4)
    second = qd.ndarray(qd.f32, shape=4)
    first.fill(3)
    second.fill(5)
    states = [None, State(first, 2.0), None, State(second, 4.0), None]
    if present_first:
        states = states[1:] + states[:1]
    for state in states:
        add(2.0, state, out, 7.0)
        expected = 10 if state is None else 9 + state.value[0] * state.scale
        np.testing.assert_array_equal(out.to_numpy(), np.full(4, expected))
    assert len(add._primal._mapper.mapping) == 2


@test_utils.test()
def test_optional_dataclass_absent_branch_is_not_traced() -> None:
    """Check an absent optional dataclass skips member access in an untaken static branch."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: qd.Tensor

    @qd.kernel
    def absent(state: typing.Optional[State], out: qd.Tensor) -> None:
        if qd.static(state is not None):
            out[0] = state.does_not_exist[0]
        else:
            out[0] = 42

    out = qd.ndarray(qd.i32, shape=1)
    absent(None, out)
    assert out[0] == 42


@test_utils.test()
def test_required_dataclass_still_rejects_none() -> None:
    """Check a required dataclass parameter still rejects None."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: qd.Tensor

    @qd.kernel
    def required(state: State) -> None:
        pass

    with pytest.raises(QuadrantsRuntimeTypeError, match="requires a Python dataclass instance"):
        required(None)


class OptionalDataclassCacheArgs(BaseModel):
    cache_path: str
    expect_hit: bool


def check_optional_dataclass_cache_child(args: OptionalDataclassCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @dataclasses.dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel(fastcache=True)
    def read(state: State | None, out: qd.Tensor, offset: int) -> None:
        out[0] = offset
        if qd.static(state is not None):
            out[0] += state.value[0]

    out = qd.ndarray(qd.i32, shape=1)
    value = qd.ndarray(qd.i32, shape=1)
    value[0] = 19 if args.expect_hit else 12
    states = [None, State(value)]
    if args.expect_hit:
        states.reverse()
    for state in states:
        read(state, out, 5)
        assert out[0] == (5 if state is None else 5 + value[0])
        observations = read._primal.src_keyed_cache_observations
        assert observations.cache_loaded == args.expect_hit, observations
        assert observations.cache_loaded or observations.cache_stored, observations
    qd.reset()


@test_utils.test(arch=qd.cpu)
def test_optional_dataclass_cache_across_processes(tmp_path: Path) -> None:
    """Check absent and present specializations reload from disk in reverse order and read current array contents."""
    for expect_hit in (False, True):
        run_in_fresh_process(
            check_optional_dataclass_cache_child,
            OptionalDataclassCacheArgs(cache_path=str(tmp_path), expect_hit=expect_hit),
        )
