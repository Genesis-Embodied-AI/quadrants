"""Check immutable tuple inputs and their runtime schema cache."""

import gc
import pickle
import weakref
from dataclasses import FrozenInstanceError, dataclass, is_dataclass

import pytest

import quadrants as qd
from quadrants.lang._runtime_typing import qd_tuple_schemas

from tests.helpers import test_utils


@test_utils.test(arch=qd.cpu)
def test_tuple_identity_cache_and_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check A/B/A cache reuse, fresh tuple wrappers sharing the same data-oriented instance, and weak cleanup."""

    @qd.data_oriented
    class State:
        def __init__(self, value: int) -> None:
            self.value = value

    @qd.kernel
    def read(values) -> qd.i32:
        return values[0].value

    first = qd.Tuple(*(State(value) for value in range(3, 13)))
    state = State(7)
    second = qd.Tuple(state)
    assert read(first) == 3
    assert read(second) == 7
    count = len(read._primal._materialized_kernels)
    assert read(qd.Tuple(state)) == 7
    assert len(read._primal._materialized_kernels) == count

    def reject_discovery(*args: object, **kwargs: object) -> None:
        pytest.fail("A stable tuple was rediscovered")

    with monkeypatch.context() as patch:
        patch.setattr(qd_tuple_schemas, "cached_infer_qd_tuple_schema", reject_discovery)
        from quadrants.lang._runtime_typing import argument_types

        patch.setattr(argument_types, "infer_kernel_runtime_arg_metas", reject_discovery)
        from quadrants.lang._runtime_typing import specialization_signatures

        patch.setattr(specialization_signatures, "infer_kernel_runtime_arg_metas", reject_discovery)
        assert read(first) == 3
        assert read(second) == 7
        assert read(first) == 3
    reference = weakref.ref(first)
    identity = id(first)
    launch_cache = read._primal._launch_context_buffer_cache._launch_ctx_cache
    assert any(identity in key for key in launch_cache)
    del first
    gc.collect()
    assert reference() is None
    assert identity not in qd_tuple_schemas._schemas._entries
    assert all(identity not in key for key in launch_cache)
    qd.reset()
    assert not qd_tuple_schemas._schemas._entries


@test_utils.test(arch=qd.cpu)
def test_tuple_python_sequence() -> None:
    """Check identity equality, indexing, slicing, unpacking, pickling, weak references, and immutable storage."""
    values = qd.Tuple(1, 2)
    assert not is_dataclass(values)
    assert repr(values) == "Tuple(_items=(1, 2))"
    assert values != qd.Tuple(1, 2)
    assert hash(values) == object.__hash__(values)
    assert tuple(values) == (1, 2)
    assert tuple(pickle.loads(pickle.dumps(values))) == (1, 2)
    assert values[-1] == 2
    assert isinstance(values[:1], qd.Tuple)
    assert tuple(values[:1]) == (1,)
    assert weakref.ref(values)() is values
    with pytest.raises(FrozenInstanceError):
        values._items = (3,)
    with pytest.raises(FrozenInstanceError):
        del values._items
    with pytest.raises(TypeError, match="reinitialized"):
        values.__init__(3)


def test_tuple_cannot_be_data_oriented() -> None:
    """Check that qd.data_oriented rejects the qd.Tuple class."""
    with pytest.raises(qd.QuadrantsSyntaxError, match="qd.Tuple cannot be decorated"):
        qd.data_oriented(qd.Tuple)


@test_utils.test()
def test_tuple_shared_data_oriented_and_arrays() -> None:
    """Check nested tuples forward shared data-oriented objects, with live arrays and frozen used attributes."""

    @qd.data_oriented
    class State:
        def __init__(self, values: object, scale: float) -> None:
            self.values = values
            self.scale = scale
            self.unused = 1

    @qd.func
    def add(state):
        return state.values[0] * state.scale

    @qd.func
    def forward(state):
        return add(state)

    @qd.kernel
    def run(groups: "UnresolvedAnnotation") -> qd.f32:
        result = 0.0
        for group in groups:
            result += forward(*group)
        return result

    array = qd.ndarray(qd.f32, shape=1)
    array[0] = 2
    state = State(array, 3.0)
    group = qd.Tuple(state)
    groups = qd.Tuple(group, group)
    assert run(groups) == 12
    array[0] = 5
    assert run(groups) == 30
    assert run(qd.Tuple()) == 0
    state.unused = 2
    with pytest.raises(qd.QuadrantsFrozenAttributeError):
        state.scale = 4.0


@test_utils.test()
def test_tuple_data_oriented_dataclass_members() -> None:
    """Check dataclass attributes beneath data-oriented tuple elements supply current scalar values and types."""

    @dataclass(frozen=True)
    class Child:
        value: object

    @qd.data_oriented
    class State:
        def __init__(self, child: Child, bias: int) -> None:
            self.child = child
            self.bias = bias

    @qd.kernel
    def read(values) -> qd.f32:
        return values[0].child.value + values[0].bias

    child = Child(2)
    values = qd.Tuple(State(child, 1))
    assert read(values) == 3
    child = Child(4)
    values = qd.Tuple(State(child, 1))
    assert read(values) == 5
    child = Child(2.5)
    values = qd.Tuple(State(child, 1))
    assert read(values) == 3.5
    assert read(qd.Tuple(State(child, 7))) == 9.5


@pytest.mark.parametrize("kind", ["nested_plain", "dataclass", "nested_dataclass", "bound_method", "function"])
@test_utils.test(arch=qd.cpu)
def test_tuple_rejects_unsupported_sequences(kind: str) -> None:
    """Check that tuple elements reject Python tuples, dataclasses, functions, and bound methods."""

    @qd.data_oriented
    class Object:
        @qd.func
        def method(self):
            return 1

    @qd.kernel
    def read(values) -> qd.i32:
        return 1

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.func
    def function() -> int:
        return 1

    instance = Object()
    values = {
        "nested_plain": qd.Tuple(qd.Tuple((1, 2))),
        "dataclass": qd.Tuple(State(1)),
        "nested_dataclass": qd.Tuple(qd.Tuple(State(1))),
        "bound_method": qd.Tuple(instance.method),
        "function": qd.Tuple(function),
    }
    message = (
        "Python tuple" if "plain" in kind else "dataclass" if "dataclass" in kind else "functions and bound methods"
    )
    with pytest.raises(Exception, match=message):
        read(values[kind])


@test_utils.test(arch=qd.cpu)
def test_tuple_stored_on_data_oriented_requires_direct_argument() -> None:
    """Check that a stored tuple works as a direct kernel argument, but cannot be read through its data-oriented
    parent.
    """

    @qd.data_oriented
    class State:
        def __init__(self, values: qd.Tuple) -> None:
            self.values = values

        @qd.kernel
        def read(self) -> qd.i32:
            return self.values[0] + self.values[1]

    @qd.kernel
    def read_direct(values) -> qd.i32:
        return values[0] + values[1]

    state = State(qd.Tuple(3, 4))
    assert read_direct(state.values) == 7
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="Pass the qd.Tuple directly"):
        state.read()


@pytest.mark.parametrize("location", ["name", "attribute", "item"])
@test_utils.test(arch=qd.cpu)
def test_tuple_capture_is_rejected(location: str) -> None:
    """Check that kernels reject tuples captured directly or through a Python attribute or collection."""
    from types import SimpleNamespace

    values = qd.Tuple(3, 4)
    holder = SimpleNamespace(values=values)
    collection = [values]

    @qd.kernel
    def read() -> qd.i32:
        if qd.static(location == "name"):
            return values[0]
        elif qd.static(location == "attribute"):
            return holder.values[0]
        else:
            return collection[0][0]

    with pytest.raises(qd.QuadrantsSyntaxError, match="Captured qd.Tuple"):
        read()
