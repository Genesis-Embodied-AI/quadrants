from dataclasses import dataclass
from typing import Final

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete", "scalar"])
@pytest.mark.parametrize("bound", [False, True])
@test_utils.test()
def test_runtime_dataclass_default_requires_explicit_argument(annotation_kind: str, bound: bool) -> None:
    """Check that qd.func dataclass arguments must be passed explicitly rather than taken from instance defaults.

    This applies to functions and bound methods, regardless of whether the annotation describes a dataclass or scalar.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    default_state = State(3)
    annotation = {"marker": qd.RuntimeTyped, "concrete": State, "scalar": qd.i32}[annotation_kind]

    @qd.func
    def read(state: annotation = default_state, bias: qd.i32 = 1):
        return state.value + bias

    @qd.data_oriented
    class Reader:
        @qd.func
        def read(self, state: annotation = default_state, bias: qd.i32 = 1):
            return state.value + bias

    target = Reader().read if bound else read

    @qd.kernel
    def omitted() -> qd.i32:
        return target()

    with pytest.raises(
        qd.QuadrantsTypeError,
        match="Omitted dataclass defaults are not supported in @qd.func. Pass 'state' explicitly.",
    ):
        omitted()


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete"])
@test_utils.test(arch=qd.cpu)
def test_dataclass_annotation_rejects_none_default(annotation_kind: str) -> None:
    """Check that a parameter requiring a dataclass rejects None even when it comes from an omitted default argument.

    Both qd.RuntimeTyped and concrete dataclass annotations require an arriving dataclass instance.
    """

    @dataclass(frozen=True)
    class State:
        value: int

    annotation = qd.RuntimeTyped if annotation_kind == "marker" else State

    @qd.func
    def read(state: annotation = None):
        return 1

    @qd.kernel
    def run() -> qd.i32:
        return read()

    with pytest.raises(qd.QuadrantsTypeError, match="requires a Python dataclass instance, got NoneType"):
        run()


@pytest.mark.parametrize(
    "location, in_func, annotation_kind, template_primitives",
    [
        pytest.param("direct", False, "marker", True, id="direct-kernel"),
        pytest.param("direct", True, "marker", True, id="direct-func-runtime-typed"),
        pytest.param("direct", True, "concrete", True, id="direct-func-concrete"),
        pytest.param("direct", True, "unrelated", True, id="direct-func-unrelated"),
        pytest.param("direct", True, "scalar", True, id="direct-func-scalar-annotation"),
        pytest.param("direct", True, "ndarray", True, id="direct-func-ndarray-annotation"),
        pytest.param("frozen_dataclass", False, "marker", True, id="frozen-parent-kernel"),
        pytest.param("frozen_dataclass", True, "marker", True, id="frozen-parent-func"),
        pytest.param("data_oriented", False, "marker", True, id="data-oriented-kernel"),
        pytest.param("data_oriented", False, "marker", False, id="data-oriented-runtime-primitives"),
        pytest.param("data_oriented", True, "marker", True, id="data-oriented-func"),
    ],
)
@test_utils.test()
def test_frozen_dataclass_values_select_and_reuse_compiled_kernels(
    location: str, in_func: bool, annotation_kind: str, template_primitives: bool
) -> None:
    """Check that new frozen dataclass arguments supply current values and select kernels by constant type and value.

    Direct arguments and nested dataclass arguments reuse compiled kernels for the same types and values. New data-
    oriented arguments may compile separately because their identities differ. Reads also work through nested qd.func
    calls.
    """

    @dataclass(frozen=True)
    class State:
        value: str
        unused: str

    @dataclass(frozen=True)
    class Unrelated:
        missing: int

    @dataclass(frozen=True)
    class FrozenParent:
        state: object

    @qd.data_oriented(template_primitives=template_primitives)
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    dataclass_annotation = {
        "marker": qd.RuntimeTyped,
        "concrete": State,
        "unrelated": Unrelated,
        "scalar": qd.f32,
        "ndarray": qd.types.ndarray(),
    }[annotation_kind]
    argument_annotation = qd.Template if location == "data_oriented" else dataclass_annotation

    @qd.func
    def read_value(state: dataclass_annotation):
        return state.value

    @qd.func
    def read_twice(arg: argument_annotation):
        if qd.static(location == "direct"):
            return read_value(arg) + read_value(state=arg)

        return read_value(arg.state) + read_value(state=arg.state)

    @qd.kernel
    def run(arg: argument_annotation) -> qd.f32:
        if qd.static(in_func):
            return read_twice(arg)
        elif qd.static(location == "direct"):
            return arg.value * 2
        else:
            return arg.state.value * 2

    arguments = []
    for value, expected_compiled_variants in ((3, 1), (8, 2), (2.5, 3), (7, 4), (3, 4)):
        state = State(value, [])
        if location == "direct":
            py_arg = state
        elif location == "frozen_dataclass":
            py_arg = FrozenParent(state)
        else:
            py_arg = DataOriented(state)
        arguments.append(py_arg)
        assert run(py_arg) == value * 2
        if location != "data_oriented":
            assert len(run._primal._materialized_kernels) == expected_compiled_variants


@test_utils.test()
def test_runtime_unrelated_dataclass_classes() -> None:
    """Check that one runtime-typed kernel parameter accepts unrelated dataclass classes and reads their values.

    This includes a slotted dataclass and a later call using the first class again.
    """

    @dataclass(frozen=True)
    class First:
        value: object

    @dataclass(slots=True, frozen=True)
    class Second:
        value: float

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.value

    assert read(First(1.5)) == 1.5
    assert read(Second(2.5)) == 2.5
    assert read(First(3.5)) == 3.5


@test_utils.test()
def test_runtime_dataclass_array_dtype_and_rank_changes_across_instances() -> None:
    """Check that new frozen dataclass instances let a kernel write arrays with different dtypes and ranks.

    Switching back to the original array must also write correctly.
    """

    @dataclass(frozen=True)
    class State:
        array: object

    @qd.kernel
    def fill(state: qd.RuntimeTyped):
        for i in qd.grouped(state.array):
            state.array[i] = 7

    state = State(qd.ndarray(qd.i32, shape=2))
    first = state.array
    fill(state)
    np.testing.assert_array_equal(first.to_numpy(), [7, 7])
    state = State(qd.ndarray(qd.f32, shape=(2, 3)))
    fill(state)
    np.testing.assert_array_equal(state.array.to_numpy(), np.full((2, 3), 7))
    first.fill(0)
    state = State(first)
    fill(state)
    np.testing.assert_array_equal(first.to_numpy(), [7, 7])


@test_utils.test()
def test_runtime_external_array_and_field() -> None:
    """Check that runtime typing binds dataclass members to their actual NumPy array or Quadrants Field storage.

    Writes through the same kernel must update the supplied storage in both cases.
    """

    @dataclass(frozen=True)
    class State:
        array: object

    @qd.kernel
    def write(state: qd.RuntimeTyped):
        state.array[0] = 9

    array = np.zeros(2, dtype=np.float32)
    write(State(array))
    assert array[0] == 9
    field = qd.field(qd.i32, shape=2)
    write(State(field))
    assert field[0] == 9


@test_utils.test()
def test_runtime_final_through_nested_func() -> None:
    """Check that a nested Final member selects the correct static branch through qd.func alongside ordinary scalars.

    Different Final values must select different branches, and the selected branch must use the supplied scalar value.
    """

    @dataclass(frozen=True)
    class Config:
        enabled: Final[bool]
        scale: object

    @dataclass(frozen=True)
    class State:
        config: object

    @qd.func
    def apply(config: qd.RuntimeTyped):
        result = 0.0
        if qd.static(config.enabled):
            result = config.scale
        return result

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.f32:
        return apply(state.config)

    assert run(State(Config(True, 2.5))) == 2.5
    assert run(State(Config(False, 2.5))) == 0
    assert run(State(Config(True, 3.5))) == 3.5


@test_utils.test(require=qd.extension.data64, default_ip=qd.i64, default_fp=qd.f64)
def test_runtime_scalar_precision() -> None:
    """Check that runtime typing preserves Python and NumPy scalar precision despite conflicting member annotations.

    With 64-bit numeric defaults, an i32 annotation must not truncate large integers or high-precision floats.
    """

    @dataclass(frozen=True)
    class State:
        value: qd.i32

    @qd.kernel
    def integer(state: qd.RuntimeTyped) -> qd.i64:
        return state.value

    @qd.kernel
    def real(state: qd.RuntimeTyped) -> qd.f64:
        return state.value

    assert integer(State(2**40)) == 2**40
    assert integer(State(np.int64(2**40))) == 2**40
    assert real(State(1.0 + 2**-40)) == 1.0 + 2**-40
    assert real(State(np.float64(1.0 + 2**-40))) == 1.0 + 2**-40


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete"])
@test_utils.test()
def test_dataclass_parameters_reject_non_dataclass_arguments(annotation_kind: str) -> None:
    """Check that dataclass parameters reject non-dataclass arguments in kernels and qd.func calls.

    Both qd.RuntimeTyped and concrete dataclass annotations require a dataclass instance.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    annotation = qd.RuntimeTyped if annotation_kind == "marker" else State

    @qd.kernel
    def read(state: annotation) -> qd.i32:
        return state.value

    @qd.func
    def from_func(state: annotation):
        return state.value

    @qd.kernel
    def invalid_func_argument() -> qd.i32:
        return from_func(1)

    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="Argument 'state' requires a Python dataclass instance"):
        read(1)
    with pytest.raises(qd.QuadrantsTypeError, match="Argument 'state' requires a Python dataclass instance"):
        invalid_func_argument()


@test_utils.test()
def test_runtime_dataclass_cycles_are_rejected() -> None:
    """Check that a cycle in a dataclass argument raises an error identifying the cyclic member."""

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return state.value

    cyclic = State(None)
    object.__setattr__(cyclic, "value", cyclic)
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match=r"state\.value.*cycle"):
        read(cyclic)


@pytest.mark.parametrize(
    "value, expected",
    [
        pytest.param(True, 1.0, id="python-true"),
        pytest.param(False, 0.0, id="python-false"),
        pytest.param(np.bool_(True), 1.0, id="numpy-true"),
        pytest.param(np.bool_(False), 0.0, id="numpy-false"),
        pytest.param(-3, -3.0, id="python-int"),
        pytest.param(np.int32(7), 7.0, id="numpy-int"),
        pytest.param(1.25, 1.25, id="python-float"),
        pytest.param(np.float32(-2.5), -2.5, id="numpy-float"),
        pytest.param((1, 2), 2.0, id="vector"),
    ],
)
@test_utils.test()
def test_runtime_dataclass_member_values(
    value: bool | int | float | np.generic | tuple[int, int], expected: float
) -> None:
    """Check that a kernel reads Python and NumPy scalars and vector elements stored in a Python dataclass.

    Boolean cases preserve both true and false. Fractional float values must not be truncated to integers.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    is_vector = isinstance(value, tuple)
    member = qd.Vector(value, dt=qd.i32) if isinstance(value, tuple) else value

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        if qd.static(is_vector):
            return qd.cast(state.value[1], qd.f32)

        else:
            return qd.cast(state.value, qd.f32)

    assert read(State(member)) == expected


@test_utils.test()
def test_runtime_unresolved_member_annotations() -> None:
    """Check that nested dataclass member types come from arriving values without requiring resolvable annotations.

    String annotations naming unavailable types must not prevent the kernel from reading the actual member value.
    """

    @dataclass(frozen=True)
    class Inner:
        value: "NotImported"

    @dataclass(frozen=True)
    class Outer:
        inner: "AlsoNotImported"

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.inner.value

    assert read(Outer(Inner(2.5))) == 2.5


@test_utils.test()
def test_runtime_optional_member() -> None:
    """Check that static None comparisons select the correct branch for the current dataclass member value.

    Both direct kernel access and qd.func access must handle the sequence None, array, then None again.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.func
    def from_func(state: qd.RuntimeTyped):
        result = 7
        if qd.static(state.value is not None):
            result = state.value[0]
        return result

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.i32:
        result = 7
        if qd.static(state.value is not None):
            result = state.value[0]
        return result + from_func(state)

    state = State(None)
    assert read(state) == 14
    state = State(qd.ndarray(qd.i32, shape=1))
    state.value[0] = 9
    assert read(state) == 18
    state = State(None)
    assert read(state) == 14


@test_utils.test()
def test_kernel_parameter_alternates_between_scalar_and_dataclass() -> None:
    """Check that runtime dataclass inference preserves declared scalar handling on later calls to the same kernel.

    The parameter alternates between scalars and dataclasses, using the appropriate handling on each call.
    """

    @dataclass(frozen=True)
    class State:
        value: int

    @qd.kernel
    def run(value: qd.f32, is_container: qd.Template) -> qd.f32:
        if qd.static(is_container):
            return value.value
        else:
            return value

    assert run(2, False) == 2
    assert run(State(3.5), True) == 3.5
    assert run(4, False) == 4
    assert run(State(5.5), True) == 5.5


@test_utils.test()
def test_runtime_subclass_fields_visible_through_base_annotation() -> None:
    """Check that base-annotated kernels and qd.func calls can read fields supplied by the actual dataclass subclass.

    The subclass field uses its arriving type despite a conflicting annotation; an unsupported Final list stays unused.
    """

    @dataclass(frozen=True)
    class Base:
        value: int

    @dataclass(frozen=True)
    class Derived(Base):
        extra: str
        unused: Final[list]

    @qd.func
    def read(state: Base):
        return state.value + state.extra

    @qd.kernel
    def run(state: Base) -> qd.f32:
        return read(state)

    assert run(Derived(2, 3.5, [1, 2])) == 5.5


@pytest.mark.parametrize("in_data_oriented", [False, True])
@pytest.mark.parametrize("value", [3, 2.5])
@test_utils.test()
def test_dataclass_scalar_presence_checks(in_data_oriented: bool, value: int | float) -> None:
    """Check that direct and data-oriented-nested dataclasses support scalar presence checks in static scope.

    Kernel and qd.func accesses handle new frozen instances with None, a scalar, then None again. Both operand orders
    and both identity operators select the same branches, including a chained presence comparison.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.data_oriented
    class Container:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.func
    def check(state: qd.RuntimeTyped):
        result = 0
        if qd.static(state.value is not None):
            result += 1
        if qd.static(None is not state.value):
            result += 2
        if qd.static(None is state.value is None):
            result += 4
        return result

    @qd.kernel
    def read(arg: qd.Template if in_data_oriented else qd.RuntimeTyped) -> qd.i32:
        result = 0
        if qd.static(in_data_oriented):
            result = check(arg.state)
            if qd.static(arg.state.value is None):
                result += 8
        else:
            result = check(arg)
            if qd.static(arg.value is None):
                result += 8
        return result

    for member, expected in ((None, 12), (value, 3), (None, 12)):
        state = State(member)
        assert read(Container(state) if in_data_oriented else state) == expected


@pytest.mark.parametrize("location", ["direct", "dataclass", "data_oriented"])
@pytest.mark.parametrize("options", [{}, {"frozen": True}, {"unsafe_hash": True}])
@test_utils.test(arch=qd.cpu)
def test_kernel_dataclasses_require_frozen_or_unsafe_hash(location: str, options: dict[str, bool]) -> None:
    """Check that kernels accept frozen or unsafe_hash dataclasses and reject non-frozen dataclasses.

    The requirement applies to direct arguments and children of dataclass or data-oriented arguments.
    """

    @dataclass(**options)
    class State:
        value: int

    @dataclass(frozen=True)
    class Parent:
        state: object

    @qd.data_oriented
    class Container:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.func
    def read_state(state: qd.RuntimeTyped):
        return state.value

    @qd.kernel
    def read(arg: qd.Template if location == "data_oriented" else qd.RuntimeTyped) -> qd.i32:
        if qd.static(location == "direct"):
            return read_state(arg)
        return read_state(arg.state)

    state = State(7)
    arg = state if location == "direct" else Parent(state) if location == "dataclass" else Container(state)
    if options:
        assert read(arg) == 7
        assert read(arg) == 7
    else:
        with pytest.raises(qd.QuadrantsRuntimeTypeError, match="must use frozen=True or unsafe_hash=True"):
            read(arg)
