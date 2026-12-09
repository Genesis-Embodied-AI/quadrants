from dataclasses import dataclass

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize(
    "unused, frozen",
    [
        ("application notes", False),
        ({1, 2}, False),
        (object(), False),
        ([1, 2], False),
        pytest.param("data_oriented", False, id="mutable-data-oriented-member"),
        pytest.param("data_oriented", True, id="frozen-data-oriented-member"),
    ],
)
@test_utils.test()
def test_unused_runtime_member(unused: object, frozen: bool) -> None:
    """Check that unused application data, including data-oriented instances, allows reading a scalar sibling."""

    if isinstance(unused, str) and unused == "data_oriented":

        @qd.data_oriented
        class DataOriented:
            pass

        unused = DataOriented()

    @dataclass(frozen=frozen)
    class State:
        value: str
        unused: int

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return state.value

    for value in (7, 9):
        assert read(State(value, unused)) == value


@pytest.mark.parametrize("route", ["positional", "keyword", "bound_method"])
@test_utils.test()
def test_unused_runtime_member_through_nested_func(route: str) -> None:
    """Allow unused unsupported members through nested function calls with positional, keyword or bound-method
    arguments.
    """

    @dataclass
    class Inner:
        value: object
        unused: object

    @dataclass(frozen=True)
    class Outer:
        inner: object

    @qd.func
    def read(renamed: qd.RuntimeTyped):
        return renamed.value

    @qd.data_oriented
    class Reader:
        @qd.func
        def read(self, renamed: qd.RuntimeTyped):
            return renamed.value

    reader = Reader()

    @qd.func
    def forward(container: qd.RuntimeTyped):
        if qd.static(route == "bound_method"):
            return reader.read(renamed=container.inner)

        elif qd.static(route == "keyword"):
            return read(renamed=container.inner)
        else:
            return read(container.inner)

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return forward(state)

    child = Inner(7, object())
    state = Outer(child)
    assert run(state) == 7
    child.value = 9
    child.unused = {1, 2}
    assert run(state) == 9


@pytest.mark.parametrize("nested", [False, True])
@test_utils.test()
def test_unused_member_type_changes_preserve_kernel_results(nested: bool) -> None:
    """Check that changing unused member types preserves correct results from supported members."""

    @dataclass
    class State:
        value: object
        unused: object

    @dataclass(frozen=True)
    class Outer:
        inner: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        if qd.static(nested):
            return state.inner.value

        return state.value

    state = State(1.5 if nested else 7, 1)
    py_arg = Outer(state) if nested else state
    assert read(py_arg) == state.value
    for ignored in (object(), object(), 2, {1, 2}, {3}, 3):
        state.unused = ignored
        state.value += 1
        assert read(py_arg) == state.value
    state.value = 42
    assert read(py_arg) == 42


@test_utils.test()
def test_inactive_static_branch_allows_unsupported_member() -> None:
    """Check that an unsupported member in an inactive static branch does not prevent a valid calculation."""

    from typing import Final

    @dataclass(frozen=True)
    class State:
        enabled: Final[bool]
        unused: object

    @qd.func
    def conditional(renamed: qd.RuntimeTyped):
        result = 7
        if qd.static(renamed.enabled):
            result = renamed.unused
        return result

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return conditional(state)

    assert run(State(False, object())) == 7


@test_utils.test()
def test_unused_final_below_mutable_ancestor() -> None:
    """Check that an unused Final member beneath a mutable ancestor does not prevent reading a valid sibling."""

    from typing import Final

    @dataclass(frozen=True)
    class Inner:
        value: object
        unused: Final[int]

    @dataclass
    class Outer:
        child: object

    @qd.func
    def read(renamed: qd.RuntimeTyped):
        return renamed.value

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return read(state.child)

    state = Outer(Inner(7, 1))
    assert run(state) == 7


@test_utils.test()
def test_unused_final_on_mutable_carrier() -> None:
    """Check that an unused Final member on a mutable dataclass does not prevent reading a valid sibling."""

    from typing import Final

    @dataclass
    class State:
        value: object
        unused: Final[int]

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return state.value

    state = State(7, 1)
    assert run(state) == 7
    state.unused = 2
    assert run(state) == 7


@test_utils.test()
def test_kernel_method_accepts_dataclass_with_unused_member() -> None:
    """Check that a data-oriented kernel method reads a stored dataclass with an unused application member."""

    @dataclass(frozen=True)
    class State:
        value: object
        unused: object

    @qd.func
    def read(state: qd.RuntimeTyped):
        return state.value[0]

    @qd.data_oriented
    class Reader:
        def __init__(self, state: "State") -> None:
            self.state = state

        @qd.kernel
        def run(self) -> qd.i32:
            return read(self.state)

    values = qd.ndarray(qd.i32, shape=1)
    values[0] = 9
    assert Reader(State(values, object())).run() == 9


@test_utils.test(arch=[qd.cpu], debug=True)
def test_deferred_debug_type_names_do_not_retain_application_class() -> None:
    """Check that cached descriptions retain type names without keeping application objects or classes alive."""

    import gc
    import weakref

    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )

    @dataclass(frozen=True)
    class State:
        value: object

    class Unsupported:
        pass

    value = Unsupported()
    class_ref = weakref.ref(Unsupported)
    value_ref = weakref.ref(value)
    schema = cached_infer_dataclass_schema(State(value), "state")
    description = schema.__dataclass_fields__["value"].type
    expected_name = f"{Unsupported.__module__}.{Unsupported.__qualname__}"
    del value, Unsupported
    gc.collect()
    assert value_ref() is None
    assert class_ref() is None
    assert description.runtime_type_names is not None
    assert ".".join(description.runtime_type_names) == expected_name
