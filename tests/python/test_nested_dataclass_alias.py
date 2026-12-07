from dataclasses import dataclass

import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(offline_cache=True)
def test_unused_nested_dataclass_alias_is_harmless() -> None:
    """Unaccessed aliased scalar members must not prevent compilation."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            """Store an unused alias beside an independent dataclass."""
            self.first = State(3)
            self.second = self.first
            self.used = State(9)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        """Read only the independent dataclass."""
        return data_oriented_obj.used.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 9
    new_data_oriented_obj = DataOriented()
    new_data_oriented_obj.used.value = 15
    assert read(new_data_oriented_obj) == 15
    assert read._primal.src_ll_cache_observations.cache_loaded
    data_oriented_obj.used.value = 11
    assert read(data_oriented_obj) == 11


@test_utils.test(offline_cache=True)
def test_nested_dataclass_alias_uses_distinct_disk_cache_entry() -> None:
    """A cache entry compiled with distinct objects must not omit an aliased scalar argument."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, aliased: bool) -> None:
            """Choose distinct or shared dataclasses without changing their inferred types."""
            self.first = State(3)
            self.second = self.first if aliased else State(7)

    @qd.kernel(fastcache=True)
    def read(data_oriented_obj: qd.Template, output: qd.types.ndarray()) -> None:
        """Read the path that an identity-only lookup can confuse with first."""
        output[0] = data_oriented_obj.second.value

    output = qd.ndarray(qd.i32, shape=1)
    original = DataOriented(False)
    read(original, output)
    assert output[0] == 7
    aliased = DataOriented(True)
    read(aliased, output)
    assert output[0] == 3
    assert not read._primal.src_ll_cache_observations.cache_loaded


@pytest.mark.parametrize("fastcache", [False, True])
@test_utils.test(arch=qd.cpu, offline_cache=True)
def test_fixed_aliases(fastcache: bool) -> None:
    """Read live scalars through stored aliases and nested tuple aliases."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, shared: bool) -> None:
            self.first = State(3)
            self.second = self.first if shared else State(7)
            self.states = ((self.second,),)

    @qd.kernel(fastcache=fastcache)
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.first.value + data_oriented_obj.second.value + data_oriented_obj.states[0][0].value

    distinct = DataOriented(False)
    assert read(distinct) == 17
    shared = DataOriented(True)
    assert read(shared) == 9
    shared.first.value = 5
    assert read(shared) == 15
    fresh = DataOriented(True)
    assert read(fresh) == 9


@test_utils.test(arch=qd.cpu)
def test_alias_key_tracks_whole_argument_combination() -> None:
    """Switch between combinations sharing a dataclass and combinations with independent dataclasses."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.kernel
    def read(first: qd.Template, second: qd.Template) -> qd.i32:
        return first.state.value + second.state.value

    first = DataOriented(State(3))
    shared = DataOriented(first.state)
    independent = DataOriented(State(7))
    assert read(first, shared) == 6
    assert read(first, independent) == 10
    first.state.value = 5
    assert read(first, shared) == 10
    assert read(first, independent) == 12
