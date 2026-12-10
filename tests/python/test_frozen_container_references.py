from dataclasses import dataclass
from pathlib import Path

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("data_oriented", [False, True])
@test_utils.test(arch=qd.cpu)
def test_freeze_only_used_container_references(data_oriented: bool, tmp_path: Path) -> None:
    """Check used references through helpers, unused replacements, fresh instances and restored disk caches."""
    for iteration in range(2):
        qd.init(arch=qd.cpu, offline_cache=True, offline_cache_file_path=str(tmp_path))

        @dataclass
        class State:
            value: int

        @dataclass
        class Pair:
            first: State
            second: State

        @qd.data_oriented
        class Owner:
            def __init__(self) -> None:
                self.first = State(3)
                self.second = self.first
                self.unused_collection = []

        annotation = qd.Template if data_oriented else Pair

        @qd.func
        def read(state: State) -> int:
            return state.value

        @qd.kernel(fastcache=True)
        def read_first(pair: annotation) -> int:
            return read(pair.first)

        @qd.kernel(fastcache=True)
        def read_both(pair: annotation) -> int:
            return read(pair.first) + read(pair.second)

        for _ in range(2):
            state = State(3)
            pair = Owner() if data_oriented else Pair(state, state)
            assert read_first(pair) == 3
            if iteration:
                assert read_first._primal.src_keyed_cache_observations.cache_loaded
            pair.first.value = 4
            pair.first = pair.first
            pair.second = State(9)
            pair.added = State(11)
            del pair.added
            assert read_first(pair) == 4
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match="first.*frozen"):
                pair.first = State(5)
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match="first.*frozen"):
                del pair.first
            assert read_both(pair) == 13
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match="second.*frozen"):
                pair.second = State(12)


@test_utils.test(arch=qd.cpu)
def test_freeze_used_tuple_reference() -> None:
    """Check that used tuple references freeze while unused mutable collections remain replaceable."""

    @qd.data_oriented
    class Owner:
        def __init__(self) -> None:
            self.used = (2, 3)
            self.unused = []

    @qd.kernel
    def read(owner: qd.Template) -> int:
        return owner.used[0]

    owner = Owner()
    assert read(owner) == 2
    owner.unused = {"value": 4}
    del owner.unused
    assert read(owner) == 2
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="used.*frozen"):
        owner.used = (4, 5)
