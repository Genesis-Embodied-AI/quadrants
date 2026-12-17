from dataclasses import dataclass
from inspect import Parameter
from pathlib import Path

import pytest
from pydantic import BaseModel

import quadrants as qd

from tests.helpers import test_utils
from tests.helpers.fastcache import run_in_fresh_process


@pytest.mark.parametrize("annotation_kind", ["missing", "scalar", "dataclass", "optional", "unrelated", "unresolved"])
@test_utils.test(arch=qd.cpu)
def test_runtime_none_dataclass(annotation_kind: str) -> None:
    """Check None and dataclasses override parameter annotations and preserve later scalar arguments."""

    @dataclass(frozen=True)
    class State:
        value: float

    annotation = {
        "missing": Parameter.empty,
        "scalar": qd.f32,
        "dataclass": State,
        "optional": State | None,
        "unrelated": object,
        "unresolved": "UnknownState",
    }[annotation_kind]

    @qd.kernel
    def read(first: qd.i32, state: annotation, last: qd.i32) -> qd.f32:
        result = qd.cast(first + last, qd.f32)
        if qd.static(state is not None):
            result += state.value
        if qd.static(None is state):
            result += 10
        return result

    for state, expected in ((None, 15), (State(2.5), 7.5), (None, 15), (State(4.5), 9.5)):
        assert read(2, state, 3) == expected
    assert len(read._primal._mapper.mapping) == 2
    if annotation_kind == "missing":
        with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
            read(2, 1, 3)


class NoneCacheArgs(BaseModel):
    cache_path: str
    expect_hit: bool


def check_runtime_none_cache_child(args: NoneCacheArgs) -> None:
    qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=args.cache_path, src_keyed_cache=True)

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel(fastcache=True)
    def read(state, out: qd.Tensor, offset: int) -> None:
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
def test_runtime_none_disk_cache(tmp_path: Path) -> None:
    """Check absent and present unannotated arguments reload from disk and use current array contents."""
    for expect_hit in (False, True):
        run_in_fresh_process(
            check_runtime_none_cache_child,
            NoneCacheArgs(cache_path=str(tmp_path), expect_hit=expect_hit),
        )
