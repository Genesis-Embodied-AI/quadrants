"""Dataclass scalar parameters retain live values and compatible alias bindings inside data-oriented objects."""

from dataclasses import dataclass
from typing import Final

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test(offline_cache=False)
def test_nested_scalar_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared and separate containers use compatible kernels; warmed calls reuse the alias key."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, shared: bool) -> None:
            self.first = State(3)
            self.second = self.first if shared else State(7)
            self.aliases = (self.second,)

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> int:
        return data_oriented_obj.first.value + data_oriented_obj.aliases[0].value

    for shared in (False, True, False, True):
        data_oriented_obj = DataOriented(shared)
        assert read(data_oriented_obj) == (6 if shared else 3 + 7)
        data_oriented_obj.second.value = 11
        count = len(read._primal._materialized_kernels)
        assert read(data_oriented_obj) == (22 if shared else 3 + 11)
        assert len(read._primal._materialized_kernels) == count

    def unexpected_walk(args: tuple[object, ...]) -> None:
        raise AssertionError("A warmed call must reuse its cached alias key")

    monkeypatch.setattr("quadrants.lang._container_aliases.get_container_alias_key", unexpected_walk)
    assert read(data_oriented_obj) == 22


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(require=qd.extension.data64)
def test_dataclass_preserves_i64(in_data_oriented: bool) -> None:
    """Check that an i64 dataclass member preserves values above the i32 range, directly and inside a data-oriented
    argument.
    """

    @dataclass
    class State:
        value: qd.i64

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    argument_type = qd.Template if in_data_oriented else State

    @qd.kernel
    def read(arg: argument_type) -> qd.i64:
        if qd.static(in_data_oriented):
            return arg.state.value
        return arg.value

    state = State(np.int64(2**33))
    assert read(DataOriented(state) if in_data_oriented else state) == 2**33


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu)
def test_dataclass_scalar_static_constants(in_data_oriented: bool) -> None:
    """Check that Final dataclass members work in qd.static, directly and inside a data-oriented argument."""

    @dataclass(frozen=True)
    class State:
        count: Final[int]
        enabled: Final[bool]
        value: float

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state
            self.offset = 4

    argument_type = qd.Template if in_data_oriented else State

    @qd.kernel
    def read(arg: argument_type) -> qd.f32:
        result = 0.0
        if qd.static(in_data_oriented):
            if qd.static(arg.state.enabled):
                for _ in qd.static(range(arg.state.count)):
                    result += arg.state.value
            return result + qd.static(arg.offset)
        if qd.static(arg.enabled):
            for _ in qd.static(range(arg.count)):
                result += arg.value
        return result + 4

    state = State(3, True, 2.5)
    assert read(DataOriented(state) if in_data_oriented else state) == 11.5


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu)
def test_dataclass_runtime_scalar_rejects_static(in_data_oriented: bool) -> None:
    """A runtime dataclass scalar cannot control a static expression."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    argument_type = qd.Template if in_data_oriented else State

    @qd.kernel
    def read(arg: argument_type) -> qd.i32:
        if qd.static(in_data_oriented):
            return qd.static(arg.state.value)
        return qd.static(arg.value)

    state = State(3)
    with pytest.raises(qd.QuadrantsSyntaxError, match=r"qd\.static"):
        read(DataOriented(state) if in_data_oriented else state)


@test_utils.test(arch=qd.cpu)
def test_data_oriented_shared_child_keeps_runtime_primitive_opt_in() -> None:
    """Data-oriented objects sharing a child must each respect their template_primitives setting."""

    @qd.data_oriented
    class Child:
        def __init__(self) -> None:
            self.value = 3

    @qd.data_oriented
    class DefaultDataOriented:
        def __init__(self, child: Child) -> None:
            self.child = child

    @qd.data_oriented(template_primitives=False)
    class RuntimeDataOriented:
        def __init__(self, child: Child) -> None:
            self.child = child

    @qd.kernel
    def read(default: qd.Template, runtime: qd.Template) -> qd.i32:
        return runtime.child.value

    child = Child()
    default, runtime = DefaultDataOriented(child), RuntimeDataOriented(child)
    assert read(default, runtime) == 3
    child.value = 7
    assert read(default, runtime) == 7


@pytest.mark.parametrize("shared", [False, True])
@test_utils.test(offline_cache=False, require=qd.extension.data64)
def test_direct_dataclasses_and_dataclasses_in_data_oriented_share_binding(shared: bool) -> None:
    """Check that a kernel reads scalar and array members correctly when a direct dataclass argument also appears
    inside a data-oriented argument.
    """

    @dataclass
    class Child:
        count: qd.i64
        array: qd.Tensor

    @dataclass
    class State:
        unused: int
        child: Child

    @qd.data_oriented(template_primitives=False)
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state
            self.offset = 2

    @qd.kernel
    def read(first: State, data_oriented_obj: qd.Template, last: qd.i64) -> qd.i64:
        return (
            first.child.count
            + data_oriented_obj.state.child.count
            + data_oriented_obj.state.child.array[0]
            + data_oriented_obj.offset
            + last
        )

    array = qd.ndarray(qd.i64, shape=1)
    array[0] = 5
    first = State(0, Child(np.int64(2**33), array))
    data_oriented_obj = DataOriented(State(1, first.child if shared else Child(np.int64(7), array)))
    for count in (9, 11):
        data_oriented_obj.state.child.count = np.int64(count)
        assert read(first, data_oriented_obj, 13) == first.child.count + count + 20
        data_oriented_obj.offset += 1
        array[0] -= 1


@pytest.mark.parametrize("in_data_oriented", [False, True])
@pytest.mark.parametrize("frozen,unsafe_hash", [(False, False), (True, False), (False, True)])
@test_utils.test(arch=qd.cpu)
def test_dataclass_launch_cache(in_data_oriented: bool, frozen: bool, unsafe_hash: bool) -> None:
    """Check that mutable dataclasses supply updated scalar values, while frozen or unsafe_hash dataclasses reuse
    cached launch buffers.
    """

    @dataclass(frozen=frozen, unsafe_hash=unsafe_hash)
    class State:
        array: qd.Tensor
        count: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    argument_type = qd.Template if in_data_oriented else State

    @qd.kernel
    def read(arg: argument_type) -> qd.i32:
        if qd.static(in_data_oriented):
            return arg.state.array[0] + arg.state.count
        return arg.array[0] + arg.count

    state = State(qd.ndarray(qd.i32, shape=1), 3)
    arg = DataOriented(state) if in_data_oriented else state
    state.array[0] = 2
    assert read(arg) == 5
    immutable = frozen or unsafe_hash
    assert bool(read._primal._launch_context_buffer_cache._launch_ctx_cache) is immutable
    state.array[0] = 7
    if not immutable:
        state.count = 9
    assert read(arg) == (10 if immutable else 16)


@pytest.mark.parametrize("route", ["closure", "module", "attribute", "index", "func", "class"])
@test_utils.test(arch=qd.cpu, offline_cache=False)
def test_captured_dataclass_is_rejected(route: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a kernel rejects a dataclass captured from Python scope instead of passed as an argument."""
    import sys
    from types import SimpleNamespace

    @dataclass
    class State:
        value: int = 3

    state = State(3)
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "captured_state", state, raising=False)
    holder = SimpleNamespace(state=state)
    states = (state,)

    @qd.func
    def read(state: State):
        return state.value

    @qd.kernel
    def run() -> int:
        if qd.static(route == "closure"):
            return state.value
        elif qd.static(route == "module"):
            return module.captured_state.value
        elif qd.static(route == "attribute"):
            return holder.state.value
        elif qd.static(route == "index"):
            return states[0].value
        elif qd.static(route == "class"):
            return State.value
        else:
            return read(state)

    with pytest.raises(qd.QuadrantsSyntaxError, match="Captured Python dataclasses are unsupported"):
        run()


@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test(arch=qd.cpu, offline_cache=False)
def test_func_accepts_unused_dataclass_argument(in_data_oriented: bool) -> None:
    """Check that a function accepts a dataclass argument whose members it does not use."""

    @dataclass
    class State:
        value: int

    @dataclass
    class Outer:
        used: State
        unused: State

    @qd.data_oriented
    class DataOriented:
        def __init__(self, outer: Outer) -> None:
            self.outer = outer

    @qd.func
    def read(used: State, unused: State):
        return used.value

    argument_type = qd.Template if in_data_oriented else Outer

    @qd.kernel
    def run(arg: argument_type) -> int:
        if qd.static(in_data_oriented):
            return read(arg.outer.used, arg.outer.unused)
        return read(arg.used, arg.unused)

    outer = Outer(State(3), State(9))
    arg = DataOriented(outer) if in_data_oriented else outer
    assert run(arg) == 3


@pytest.mark.parametrize("fastcache", [False, True])
@test_utils.test(arch=qd.cpu, offline_cache=True)
def test_dataclass_live_scalars_through_stored_and_nested_tuple_aliases(fastcache: bool) -> None:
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
def test_kernel_handles_shared_and_independent_dataclasses_across_arguments() -> None:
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
