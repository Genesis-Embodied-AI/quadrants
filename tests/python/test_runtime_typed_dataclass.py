from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete", "scalar"])
@pytest.mark.parametrize("bound", [False, True])
@test_utils.test()
def test_runtime_dataclass_default_requires_explicit_argument(annotation_kind: str, bound: bool) -> None:
    """Reject omitted dataclass defaults in functions and methods while accepting explicitly passed instances."""

    @dataclass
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

    @qd.kernel
    def explicit(state: qd.RuntimeTyped) -> qd.i32:
        return target(state) + target(state=state)

    with pytest.raises(
        qd.QuadrantsRuntimeTypeError,
        match="Omitted dataclass defaults are not supported in @qd.func. Pass 'state' explicitly.",
    ):
        omitted()
    assert explicit(default_state) == 8
    assert explicit(State(5)) == 12


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete"])
@test_utils.test(arch=qd.cpu)
def test_dataclass_annotation_rejects_none_default(annotation_kind: str) -> None:
    """Reject an omitted None default when the function parameter requires a dataclass."""

    @dataclass
    class State:
        value: int

    annotation = qd.RuntimeTyped if annotation_kind == "marker" else State

    @qd.func
    def read(state: annotation = None):
        return 1

    @qd.kernel
    def run() -> qd.i32:
        return read()

    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="requires a Python dataclass instance, got NoneType"):
        run()


@pytest.mark.parametrize("annotation_kind", ["marker", "concrete", "unrelated", "scalar", "ndarray"])
@test_utils.test()
def test_runtime_members_ignore_annotations(annotation_kind: str) -> None:
    """Infer actual dataclass member types despite conflicting annotations and reuse code when only values change."""

    @dataclass
    class State:
        values: str
        increment: str

    @dataclass
    class Unrelated:
        missing: int

    annotation = {
        "marker": qd.RuntimeTyped,
        "concrete": State,
        "unrelated": Unrelated,
        "scalar": qd.f32,
        "ndarray": qd.types.ndarray(),
    }[annotation_kind]

    @qd.func
    def amount(state: annotation):
        return state.increment

    @qd.kernel
    def advance(state: annotation):
        state.values[0] += amount(state=state)

    values = qd.ndarray(qd.f32, shape=1)
    state = State(values, 1.25)
    advance(state)
    assert values[0] == 1.25
    compiled = len(advance._primal._materialized_kernels)
    state.increment = 2.5
    advance(state)
    assert values[0] == 3.75
    assert len(advance._primal._materialized_kernels) == compiled
    state.increment = 3
    advance(state)
    assert values[0] == 6.75
    assert len(advance._primal._materialized_kernels) == compiled + 1
    state.increment = 1.25
    advance(state)
    assert values[0] == 8
    assert len(advance._primal._materialized_kernels) == compiled + 1


@test_utils.test()
def test_runtime_nested_func_calls_and_pruning() -> None:
    """Read updated nested dataclass scalars through inlined calls that leave an array member unused."""

    @dataclass
    class Inner:
        value: object
        unused: object

    @dataclass(frozen=True)
    class Outer:
        inner: object

    @qd.func
    def read(inner: qd.RuntimeTyped):
        return inner.value

    @qd.func
    def forward(outer: qd.RuntimeTyped):
        return read(inner=outer.inner) + read(outer.inner)

    @qd.kernel
    def run(outer: qd.RuntimeTyped) -> qd.f32:
        return forward(outer)

    inner = Inner(1.25, qd.ndarray(qd.i32, shape=1))
    outer = Outer(inner)
    assert run(outer) == 2.5
    inner.value = 3.5
    assert run(outer) == 7
    inner.value = 4
    assert run(outer) == 8


@test_utils.test()
def test_runtime_unrelated_dataclass_classes() -> None:
    """Accept instances of unrelated dataclass classes, including a slotted class, in the same kernel."""

    @dataclass
    class First:
        value: object

    @dataclass(slots=True)
    class Second:
        value: float

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.value

    assert read(First(1.5)) == 1.5
    assert read(Second(2.5)) == 2.5
    assert read(First(3.5)) == 3.5


@test_utils.test()
def test_runtime_array_dtype_and_rank_changes() -> None:
    """Read the current array after a mutable dataclass member is replaced with arrays of different dtype and rank."""

    @dataclass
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
    state.array = qd.ndarray(qd.f32, shape=(2, 3))
    fill(state)
    np.testing.assert_array_equal(state.array.to_numpy(), np.full((2, 3), 7))
    first.fill(0)
    state.array = first
    fill(state)
    np.testing.assert_array_equal(first.to_numpy(), [7, 7])


@test_utils.test()
def test_runtime_external_array_and_field() -> None:
    """Write to NumPy arrays and Quadrants Fields stored as dataclass members using the same kernel."""

    @dataclass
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
    """Use a nested dataclass Final member to select a static branch inside an inlined function."""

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
    """Preserve Python and NumPy scalar precision despite a conflicting member annotation."""

    @dataclass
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
def test_runtime_bad_inputs(annotation_kind: str) -> None:
    """Reject non-dataclass arguments, accessed unsupported members, and cycles while accepting valid dataclasses."""

    @dataclass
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
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="Argument 'state' requires a Python dataclass instance"):
        invalid_func_argument()
    with pytest.raises(Exception, match="state.value.*unsupported runtime type"):
        read(State(object()))
    cyclic = State(None)
    cyclic.value = cyclic
    with pytest.raises(Exception, match="state.value.*cycle"):
        read(cyclic)
    assert read(State(2)) == 2


@test_utils.test(require=qd.extension.data64)
def test_runtime_matrix_and_quadrants_struct_members() -> None:
    """Read vector and Quadrants struct members, including a struct returned from another kernel."""

    @qd.dataclass
    class Pair:
        count: qd.i64
        weight: qd.f64

    @dataclass
    class State:
        vector: object
        pair: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f64:
        return state.vector[1] + state.pair.weight + state.pair.count

    state = State(qd.Vector([1, 2], dt=qd.i32), Pair(count=2**40, weight=0.5))
    assert read(state) == 2**40 + 2.5

    @qd.kernel
    def make_pair() -> Pair:
        return Pair(count=qd.i64(1) << 40, weight=qd.f64(0.5))

    state.pair = make_pair()
    assert read(state) == 2**40 + 2.5


@test_utils.test()
def test_runtime_bool_members() -> None:
    """Read Python and NumPy boolean dataclass members as runtime values."""

    @dataclass
    class State:
        enabled: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.i32:
        return qd.cast(state.enabled, qd.i32)

    for value in (True, False, np.bool_(True), np.bool_(False)):
        assert read(State(value)) == int(value)


@test_utils.test()
def test_runtime_offline_cache(tmp_path: Path) -> None:
    """Compute current scalar and Final values across runtime resets with disk caching enabled."""

    @dataclass(frozen=True)
    class Config:
        bias: Final[int]
        value: object

    @dataclass(frozen=True)
    class State:
        config: object
        output: object
        unused: object

    arch = qd.lang.impl.current_cfg().arch
    for bias, value in ((3, 1.25), (3, 2.5), (7, 2.5), (7, 2), (3, 1.25)):
        qd.init(arch=arch, offline_cache=True, offline_cache_file_path=str(tmp_path))

        @qd.func
        def calculate(config: qd.RuntimeTyped):
            return qd.static(config.bias) + config.value

        @qd.kernel(fastcache=True)
        def run(state: qd.RuntimeTyped):
            state.output[0] = calculate(state.config)

        output = qd.ndarray(qd.f32, shape=1)
        run(State(Config(bias, value), output, qd.ndarray(qd.i32, shape=2)))
        assert output[0] == bias + value


@test_utils.test()
def test_runtime_unresolved_member_annotations() -> None:
    """Read nested dataclass members without resolving their string annotations."""

    @dataclass
    class Inner:
        value: "NotImported"

    @dataclass
    class Outer:
        inner: "AlsoNotImported"

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.inner.value

    assert read(Outer(Inner(2.5))) == 2.5


@test_utils.test()
def test_runtime_optional_member() -> None:
    """Handle a member changing between None and an ndarray in both a kernel and an inlined function."""

    @dataclass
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
    state.value = qd.ndarray(qd.i32, shape=1)
    state.value[0] = 9
    assert read(state) == 18
    state.value = None
    assert read(state) == 14


@test_utils.test()
def test_runtime_dataclass_then_scalar_restores_annotation() -> None:
    """Use the declared scalar annotation again after the same parameter receives a dataclass."""

    @dataclass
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
    """Read subclass-only members through kernel and function parameters annotated with the base dataclass."""

    @dataclass
    class Base:
        value: int

    @dataclass
    class Derived(Base):
        extra: str

    @qd.func
    def read(state: Base):
        return state.value + state.extra

    @qd.kernel
    def run(state: Base) -> qd.f32:
        return read(state)

    assert run(Derived(2, 3.5)) == 5.5


@test_utils.test()
def test_runtime_frozen_wrapper_and_nested_scalar_changes() -> None:
    """Read mutable child scalars beneath a frozen dataclass and specialize again only when their type changes."""

    @dataclass
    class Inner:
        increment: object

    @dataclass(frozen=True)
    class State:
        array: object
        inner: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.array[0] + state.inner.increment

    array = qd.ndarray(qd.f32, shape=1)
    array[0] = 2
    wrapped = qd.Tensor(array)
    inner = Inner(1.5)
    state = State(wrapped, inner)
    assert read(state) == 3.5
    compiled = len(read._primal._materialized_kernels)
    inner.increment = 2.5
    assert read(state) == 4.5
    assert len(read._primal._materialized_kernels) == compiled
    inner.increment = 3
    assert read(state) == 5
    assert len(read._primal._materialized_kernels) == compiled + 1
    inner.increment = 1.5
    assert read(state) == 3.5
    assert len(read._primal._materialized_kernels) == compiled + 1


@test_utils.test()
def test_frozen_dataclass_rejects_unsupported_value_in_mutable_child() -> None:
    """Check that replacing a mutable child's scalar with a list raises, even inside a frozen dataclass."""

    @dataclass
    class Inner:
        value: object

    @dataclass(frozen=True)
    class Outer:
        inner: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.inner.value

    child = Inner(1.5)
    state = Outer(child)
    assert read(state) == 1.5
    child.value = []
    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="state.inner.value.*unsupported runtime type list"):
        read(state)
    child.value = 2
    assert read(state) == 2
