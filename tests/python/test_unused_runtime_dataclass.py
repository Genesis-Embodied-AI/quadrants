from dataclasses import dataclass

import numpy as np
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
        pytest.param(np.complex64(1 + 2j), False, id="numpy-complex"),
        pytest.param(np.datetime64("2026-01-01"), False, id="numpy-datetime"),
        pytest.param(np.timedelta64(1, "D"), False, id="numpy-timedelta"),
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


@pytest.mark.parametrize(
    "member, in_data_oriented",
    [
        pytest.param({1, 2}, False, id="direct-set"),
        pytest.param({1, 2}, True, id="nested-set"),
        pytest.param(np.complex64(1 + 2j), False, id="numpy-complex"),
        pytest.param(np.datetime64("2026-01-01"), False, id="numpy-datetime"),
        pytest.param(np.timedelta64(1, "D"), False, id="numpy-timedelta"),
    ],
)
@test_utils.test()
def test_used_unsupported_runtime_member_reports_original_path(member: object, in_data_oriented: bool) -> None:
    """Report the kernel argument member path for an unsupported direct or data-oriented dataclass member, including
    inlined access.
    """

    @dataclass
    class State:
        value: object

    @qd.func
    def read(renamed: qd.RuntimeTyped):
        return renamed.value

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    annotation = qd.Template if in_data_oriented else qd.RuntimeTyped

    @qd.kernel
    def run(state: annotation) -> qd.i32:
        if qd.static(in_data_oriented):
            return len(state.state.value)

        return read(renamed=state)

    state = State(member)
    path = r"state\.state\.value" if in_data_oriented else r"state\.value"
    with pytest.raises(Exception, match=path + ".*unsupported runtime type " + type(member).__name__):
        run(DataOriented(state) if in_data_oriented else state)


@pytest.mark.parametrize("constructor", ["dataclass", "typed_struct", "struct"])
@test_utils.test(arch=qd.cpu)
def test_python_dataclass_rejects_quadrants_struct_member(constructor: str) -> None:
    """Check that accessing a Quadrants Struct through a Python dataclass raises an unsupported-member error.

    The restriction applies to values created by qd.dataclass, qd.types.struct, and qd.Struct.
    """

    @dataclass
    class State:
        member: object

    if constructor == "dataclass":

        @qd.dataclass
        class Value:
            value: qd.i32

        member = Value(value=1)
    elif constructor == "typed_struct":
        member = qd.types.struct(value=qd.i32)(value=1)
    else:
        member = qd.Struct(value=1)

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return state.member.value

    with pytest.raises(qd.QuadrantsRuntimeTypeError, match=r"state\.member.*unsupported runtime type Struct"):
        read(State(member))


@pytest.mark.parametrize("nested", [False, True])
@test_utils.test()
def test_runtime_deferred_member_type_transitions(nested: bool) -> None:
    """Allow changes to unused member types, reject unsupported used values, and accept valid values afterward."""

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
    state.value = [] if nested else object()
    path = r"state\.inner\.value" if nested else r"state\.value"
    member_type = "list" if nested else "object"
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match=path + ".*unsupported runtime type " + member_type):
        read(py_arg)
    state.value = 42
    assert read(py_arg) == 42


@test_utils.test()
def test_runtime_deferred_static_and_runtime_branches() -> None:
    """Ignore unsupported members in inactive static branches but reject them in runtime branches."""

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
    with pytest.raises(Exception, match=r"state.unused.*unsupported runtime type object"):
        run(State(True, object()))
    assert run(State(False, object())) == 7

    @qd.kernel
    def runtime_branch(state: qd.RuntimeTyped, enabled: qd.i32) -> qd.i32:
        result = 7
        if enabled:
            result = state.unused
        return result

    with pytest.raises(Exception, match=r"state.unused.*unsupported runtime type object"):
        runtime_branch(State(False, object()), 0)


@pytest.mark.parametrize("invalid_annotation, in_data_oriented", [(False, False), (True, False), (True, True)])
@test_utils.test()
def test_used_unsupported_final_member_is_rejected(invalid_annotation: bool, in_data_oriented: bool) -> None:
    """Check that accessing an unsupported Final member raises, directly or beneath a data-oriented argument."""

    from typing import Final

    @dataclass(frozen=not in_data_oriented)
    class Config:
        value: object if in_data_oriented else Final[int]
        unused: Final[list] if invalid_annotation else Final[int]

    @qd.data_oriented
    class DataOriented:
        def __init__(self, config: Config) -> None:
            self.config = config

    annotation = qd.Template if in_data_oriented else qd.RuntimeTyped

    @qd.kernel
    def use_invalid(config: annotation) -> qd.i32:
        if qd.static(in_data_oriented):
            return qd.static(config.config.unused[0])

        return qd.static(config.unused[0])

    with pytest.raises(Exception, match=r"config(?:\.config)?\.unused.*Final"):
        config = Config(7, [1, 2])
        use_invalid(DataOriented(config) if in_data_oriented else config)


@test_utils.test()
def test_unused_final_below_mutable_ancestor() -> None:
    """Allow an unused Final member beneath a mutable dataclass ancestor, but reject access to it."""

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

    @qd.kernel
    def use_invalid(state: qd.RuntimeTyped) -> qd.i32:
        return qd.static(state.child.unused)

    with pytest.raises(Exception, match=r"state.child.unused.*not frozen but reaches"):
        use_invalid(state)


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


@test_utils.test()
def test_unused_final_on_mutable_carrier() -> None:
    """Allow an unused Final member on a mutable dataclass, but reject access to it."""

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

    @qd.kernel
    def use_invalid(state: qd.RuntimeTyped) -> qd.i32:
        return qd.static(state.unused)

    with pytest.raises(Exception, match=r"state.unused.*not frozen"):
        use_invalid(state)


@pytest.mark.parametrize("debug_settings", [(False, True, False), (True, False, True)])
@pytest.mark.parametrize("member_kind", ["ordinary", "final_value", "final_container"])
@test_utils.test(arch=[qd.cpu])
def test_deferred_runtime_type_debug_cache_isolation(debug_settings: tuple[bool, ...], member_kind: str) -> None:
    """Check that reinitializing debug mode updates diagnostics for the same dataclass instance."""

    from typing import Final

    @dataclass(frozen=member_kind != "final_container")
    class Inner:
        value: Final if member_kind != "ordinary" else object

    @dataclass(frozen=True)
    class Outer:
        child: object
        valid: object

    value = 1 if member_kind == "final_container" else {1, 2}
    state = Outer(Inner(value), 7)
    for debug in debug_settings:
        qd.init(arch=qd.cpu, debug=debug, offline_cache=False)

        @qd.kernel
        def read_valid(state: qd.RuntimeTyped) -> qd.i32:
            return state.valid

        @qd.kernel
        def read_invalid(state: qd.RuntimeTyped) -> qd.i32:
            return state.child.value

        # An unused invalid member remains harmless, including after cached launches and runtime resets.
        assert read_valid(state) == 7
        assert read_valid(state) == 7
        with pytest.raises(Exception, match=r"state.child.value") as error:
            read_invalid(state)
        message = str(error.value)
        expected_type = "builtins.int" if member_kind == "final_container" else "builtins.set"
        assert (f"(runtime type: {expected_type})" in message) == debug
        expected_error = {
            "ordinary": "unsupported runtime type set",
            "final_value": "Final",
            "final_container": "not frozen",
        }[member_kind]
        assert expected_error in message


@test_utils.test(arch=[qd.cpu], debug=True)
def test_deferred_debug_type_names_do_not_retain_application_class() -> None:
    """Keep runtime type names in error messages without retaining unsupported objects or their classes."""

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
    with pytest.raises(Exception) as error:
        description.bind("state.value").raise_invalid_member_exception()
    assert f"(runtime type: {expected_name})" in str(error.value)


@pytest.mark.parametrize(
    "flat_name, dotted_argument_path",
    [
        ("__qd_state__qd_velocity", "state.velocity"),
        ("__qd_state__qd_inner__qd_velocity", "state.inner.velocity"),
        ("state", "state"),
    ],
)
def test_deferred_error_dotted_argument_path(flat_name: str, dotted_argument_path: str) -> None:
    """Report dotted argument paths in member errors and preserve paths passed directly to the error description."""

    from quadrants.lang._name_utils import dotted_argument_path_from_flat_name
    from quadrants.lang._runtime_typing.types import DeferredMemberType

    description = DeferredMemberType(TypeError, "unsupported member")
    assert dotted_argument_path_from_flat_name(flat_name) == dotted_argument_path
    error = description.bind(dotted_argument_path)
    assert error.member_type is description
    assert error.dotted_argument_path == dotted_argument_path
    with pytest.raises(TypeError) as raised:
        error.raise_invalid_member_exception()
    assert str(raised.value) == f"Dataclass member {dotted_argument_path!r}: unsupported member"
    # bind() stores its input unchanged; compiler-name conversion belongs to the caller.
    assert description.bind("state.literal__qd_name").dotted_argument_path == "state.literal__qd_name"


@test_utils.test(arch=qd.cpu)
def test_cached_metadata_preserves_unsupported_member_error() -> None:
    """Check that repeated attempts to use an unsupported dataclass member raise an error even with cached mapper
    metadata.
    """

    @dataclass(frozen=True)
    class State:
        value: object
        unused: object

    @qd.kernel
    def invalid(state: qd.RuntimeTyped) -> None:
        print(state.unused)

    state = State(3, set())
    for _ in range(2):
        with pytest.raises(Exception, match="unused"):
            invalid(state)
        assert invalid._primal._mapper._mapping_cache


@pytest.mark.parametrize("frozen", [False, True])
@test_utils.test(arch=qd.cpu)
def test_custom_tensor_subclass_member_is_rejected(frozen: bool) -> None:
    """Check that kernels reject custom Tensor subclass members, but allow leaving them unused.

    This applies to both frozen and non-frozen Python dataclasses.
    """

    class CustomTensor(qd.Tensor):
        pass

    @dataclass(frozen=frozen)
    class State:
        array: object
        value: int

    @qd.kernel
    def read_value(state: qd.RuntimeTyped) -> qd.i32:
        return state.value

    @qd.kernel
    def read_array(state: qd.RuntimeTyped) -> qd.f32:
        return state.array[0]

    state = State(CustomTensor(qd.ndarray(qd.f32, shape=1)), 7)
    assert read_value(state) == 7
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match=r"state\.array.*unsupported runtime type CustomTensor"):
        read_array(state)
