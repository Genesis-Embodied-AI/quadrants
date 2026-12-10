from dataclasses import dataclass
from pathlib import Path

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("data_oriented", [False, True])
@pytest.mark.parametrize("select_second", [False, True])
@test_utils.test(arch=qd.cpu)
def test_freeze_only_used_container_references(data_oriented: bool, select_second: bool, tmp_path: Path) -> None:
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
        def read_selected(pair: annotation, second: qd.Template) -> int:
            if qd.static(second):
                return read(pair.second)

            return read(pair.first)

        @qd.kernel(fastcache=True)
        def read_both(pair: annotation) -> int:
            return read(pair.first) + read(pair.second)

        for _ in range(2):
            state = State(3)
            pair = Owner() if data_oriented else Pair(state, state)
            used = "second" if select_second else "first"
            unused = "first" if select_second else "second"
            assert read_selected(pair, select_second) == 3
            if iteration:
                assert read_selected._primal.src_keyed_cache_observations.cache_loaded
            getattr(pair, used).value = 4
            setattr(pair, used, getattr(pair, used))
            setattr(pair, unused, State(9))
            pair.added = State(11)
            del pair.added
            assert read_selected(pair, select_second) == 4
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match=f"{used}.*frozen"):
                setattr(pair, used, State(5))
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match=f"{used}.*frozen"):
                delattr(pair, used)
            assert read_both(pair) == 13
            with pytest.raises(qd.QuadrantsRuntimeTypeError, match=f"{unused}.*frozen"):
                setattr(pair, unused, State(12))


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

    mutable = Owner()
    mutable.used = (2, [])
    for _ in range(2):
        with pytest.raises(qd.QuadrantsRuntimeTypeError, match="Mutable Python collections"):
            read(mutable)


@test_utils.test(arch=qd.cpu)
def test_used_data_oriented_alias_with_array() -> None:
    """Check that nested scalar and array inputs use the accessed alias while another alias remains replaceable."""

    @qd.data_oriented(template_primitives=False)
    class Child:
        def __init__(self, value: int) -> None:
            self.value = value
            self.array = qd.ndarray(qd.i32, shape=1)
            self.array[0] = value

    @qd.data_oriented(template_primitives=False)
    class Owner:
        def __init__(self) -> None:
            self.first = Child(3)
            self.second = self.first

    @qd.kernel
    def read(owner: qd.Template) -> int:
        return owner.second.value + owner.second.array[0]

    owner = Owner()
    assert read(owner) == 6
    owner.first = Child(9)
    owner.second.value = 4
    assert read(owner) == 7
    owner.second.array = qd.ndarray(qd.i32, shape=1)
    owner.second.array[0] = 5
    assert read(owner) == 9
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="second.*frozen"):
        owner.second = Child(12)
