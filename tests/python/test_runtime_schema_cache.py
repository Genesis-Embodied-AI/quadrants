import typing
from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._runtime_typing import dataclass_schemas, specialization_signatures
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)

from tests.helpers import test_utils


def _create_member_for_schema_reuse_test(member_kind: str) -> object:
    """It creates **one representative member value for the selected schema-reuse case**.

    For example:

        _create_member_for_schema_reuse_test("numpy_array")
        _create_member_for_schema_reuse_test("frozen_dataclass")

    The first returns a NumPy array. The second returns a frozen dataclass.

    Only the selected case creates its arrays or other member objects. **This helper constructs inputs; it makes no
    assertions about schema reuse.**
    """

    @dataclass(frozen=True)
    class Frozen:
        value: object

    @dataclass(unsafe_hash=True)
    class UnsafeHash:
        value: object

    @dataclass(frozen=True)
    class FinalChild:
        value: typing.Final[int]

    match member_kind:
        case "none":
            return None

        case "int":
            return 1

        case "float":
            return 1.0

        case "numpy_scalar":
            return np.int32(1)

        case "numpy_array":
            return np.zeros(2)

        case "tensor":
            return qd.tensor(qd.f32, shape=2, backend=qd.Backend.NDARRAY)

        case "ndarray":
            return qd.ndarray(qd.f32, shape=2)

        case "matrix":
            return qd.Matrix([[1, 2]], dt=qd.i32)

        case "vector":
            return qd.Vector([1, 2])

        case "buffer_view":
            return qd.BufferView(qd.ndarray(qd.f32, shape=2), offset=0, size=2)

        case "frozen_dataclass":
            return Frozen(1)

        case "unsafe_hash_dataclass":
            return UnsafeHash(1)

        case "final_dataclass":
            return FinalChild(1)

        case "unsupported_list":
            return []

    raise ValueError(f"Unknown schema-reuse test member kind: {member_kind}")


@pytest.mark.parametrize(
    "member_kind",
    [
        "none",
        "int",
        "float",
        "numpy_scalar",
        "numpy_array",
        "tensor",
        "ndarray",
        "matrix",
        "vector",
        "buffer_view",
        "frozen_dataclass",
        "unsafe_hash_dataclass",
        "final_dataclass",
        "unsupported_list",
    ],
)
@test_utils.test(arch=qd.cpu)
def test_supported_frozen_dataclass_members_reuse_schema(member_kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that supported members and unused unsupported values permit frozen dataclass schema reuse."""

    @dataclass(frozen=True)
    class State:
        value: object

    state = State(_create_member_for_schema_reuse_test(member_kind))
    infer_members = Mock(wraps=dataclass_schemas._infer_dataclass_runtime_member_types)
    monkeypatch.setattr(dataclass_schemas, "_infer_dataclass_runtime_member_types", infer_members)
    schema = cached_infer_dataclass_schema(state, "state")
    infer_members.reset_mock()
    assert cached_infer_dataclass_schema(state, "state") is schema
    infer_members.assert_not_called()


@pytest.mark.parametrize("member_kind", ["tensor", "buffer_view"])
@test_utils.test(arch=qd.cpu)
def test_frozen_dataclass_reuses_schema_without_member_checks(member_kind: str) -> None:
    """It checks that **a frozen dataclass containing certain compound values reuses its schema without member checks**.

    The structure is:

        @dataclass(frozen=True)
        class State:
            value: object

    The test runs with a built-in Tensor wrapper and a BufferView. It infers the schema twice for the same instance
    and checks:

    - The schema says that no member checks are required.
    - Both requests return the same schema object.

    **It does not mutate these values or run a kernel.** It checks the schema's reuse requirement and identity.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    state = State(_create_member_for_schema_reuse_test(member_kind))
    schema = cached_infer_dataclass_schema(state, "state")
    assert cached_infer_dataclass_schema(state, "state") is schema


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@test_utils.test(arch=qd.cpu)
def test_array_members_do_not_need_schema_checks(backend: str) -> None:
    """Check that array element changes preserve the cached schema of a frozen dataclass."""

    @dataclass(frozen=True)
    class State:
        array: object
        other: object

    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.zeros(4)
    else:
        array = np.zeros(4, dtype=np.float32)
    state = State(array, None)
    schema = cached_infer_dataclass_schema(state, "state")
    array[:] = 7
    assert cached_infer_dataclass_schema(state, "state") is schema


@pytest.mark.parametrize("matrix_type", [qd.Matrix, qd.Vector], ids=["matrix", "vector"])
@test_utils.test(arch=qd.cpu)
def test_matrix_float_inputs_preserve_declared_integer_dtype(matrix_type: type[qd.Matrix]) -> None:
    """It checks that **a Matrix or Vector declared as `i32` is still inferred as `i32` when supplied float values**.

    The test stores the Matrix or Vector in a frozen dataclass. For the Matrix case, the inputs are:

        matrix = qd.Matrix([[1.5, 2.5]], dt=qd.i32)
        state = State(matrix)

    It infers the dataclass schema, fills the same Matrix or Vector with `3.5`, and infers the schema again.

    - The initial inferred member dtype must be `qd.i32`.
    - After the update, the inferred member dtype must still be `qd.i32`.

    Float inputs are converted to integers when stored. **The test checks the inferred dtype, not schema identity or
    how inference obtains that dtype.** It runs once with a Matrix and once with a Vector.
    """

    @dataclass(frozen=True)
    class State:
        matrix: object

    matrix = matrix_type([[1.5, 2.5]] if matrix_type is qd.Matrix else [1.5, 2.5], dt=qd.i32)
    state = State(matrix)
    schema = cached_infer_dataclass_schema(state, "state")
    assert schema.__dataclass_fields__["matrix"].type.dtype == qd.i32
    matrix.fill(3.5)
    schema = cached_infer_dataclass_schema(state, "state")
    assert schema.__dataclass_fields__["matrix"].type.dtype == qd.i32


@test_utils.test()
def test_two_kernels_reuse_in_memory_frozen_dataclass_arg_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """It checks that **two kernels reuse inferred argument types for the same frozen dataclass while reading current
    array contents, even when the dataclass has an unused unsupported member**.

    Both kernels receive one dataclass containing a Tensor-backed ndarray and an unused list:

        first[0] = 3
        assert read(state) == 3
        assert twice(state) == 6

    After those calls, the test replaces argument-type inference with a function that raises if called. It changes the
    array element to `9` and calls both kernels again.

    - The results must be `9` and `18`.
    - Neither call may repeat argument-type inference.

    **This checks in-memory argument-type reuse and live array reads. It does not test disk-cache reuse.**
    """

    @dataclass(frozen=True)
    class State:
        tensor: object
        unused: object

    @qd.kernel
    def read(state: State) -> qd.i32:
        return state.tensor[0]

    @qd.kernel
    def twice(state: State) -> qd.i32:
        return state.tensor[0] * 2

    first = qd.ndarray(qd.i32, shape=1)
    first[0] = 3
    wrapped = qd.Tensor(first)
    state = State(wrapped, [])
    assert read(state) == 3
    assert twice(state) == 6

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("unchanged arguments should reuse inferred metadata")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    first[0] = 9
    assert read(state) == 9
    assert twice(state) == 18


@test_utils.test(arch=qd.cpu, require=qd.extension.data64)
def test_reinitialization_clears_cached_dataclass_schemas() -> None:
    """Check that reinitialization clears cached schemas so the same dataclass instance uses new numeric defaults."""

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel
    def read(state: State) -> qd.f64:
        return state.value

    state = State(1.0 + 2**-30)
    assert read(state) == 1.0
    qd.init(arch=qd.cpu, default_fp=qd.f64)
    assert read(state) == state.value
    assert len(read._primal._materialized_kernels) == 1


@pytest.mark.parametrize("frozen", [False, True])
@test_utils.test(arch=qd.cpu)
def test_unchanged_dataclasses_reuse_schema(frozen: bool) -> None:
    """It checks that **repeated kernel calls with an unchanged dataclass use the same inferred schema object**.

    The dataclass is stored on a data-oriented argument:

        state = State(3)
        container = Container(state)
        assert read(container) == 3

    The test records the schema attached to the first launch, then calls the kernel again.

    - Both calls return `3`.
    - Both locate the dataclass at argument index `0`, attribute path `("state",)`.
    - Both use the same schema object.

    It runs with frozen and unsafe_hash dataclasses. **Schema identity alone does not show whether member-type inference
    was skipped; inference can rediscover the same types and return a shared schema.**
    """

    @dataclass(frozen=frozen, unsafe_hash=not frozen)
    class State:
        value: object

    @qd.data_oriented
    class Container:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.kernel
    def read(container: qd.Template) -> qd.f32:
        return container.state.value

    state = State(3)
    container = Container(state)
    assert read(container) == 3
    [(index, path, schema)] = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    assert (index, path) == (0, ("state",))
    assert read(container) == 3
    [(next_index, next_path, next_schema)] = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    assert (next_index, next_path) == (index, path)
    assert next_schema is schema


@pytest.mark.parametrize("frozen", [False, True])
@test_utils.test(arch=qd.cpu)
def test_frozen_dataclasses_skip_repeated_member_type_inference(frozen: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that repeated calls skip member-type inference for frozen and unsafe_hash dataclasses."""

    @dataclass(frozen=frozen, unsafe_hash=not frozen)
    class State:
        value: object

    @qd.data_oriented
    class Container:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.kernel
    def read(container: qd.Template) -> qd.f32:
        return container.state.value

    infer_member_type = Mock(wraps=dataclass_schemas.infer_member_type)
    monkeypatch.setattr(dataclass_schemas, "infer_member_type", infer_member_type)
    state = State(3)
    container = Container(state)
    assert read(container) == 3
    assert any(call.args[0] is state.value for call in infer_member_type.call_args_list)

    infer_member_type.reset_mock()
    assert read(container) == 3
    infer_member_type.assert_not_called()


@test_utils.test(arch=qd.cpu)
def test_alternating_frozen_dataclasses_reuse_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """It checks that **alternating between two frozen dataclass arguments reuses each argument's inferred types**,
    rather
    than remembering only the most recent call.

    The sequence is:

        read(integer_state)  # 3.0
        read(float_state)    # 7.5
        read(integer_state)  # 3.0
        read(float_state)    # 7.5

    After the first two calls, the test makes argument-type inference raise if invoked again. It also saves each call's
    mapper launch object, which holds the inferred argument types and other per-launch selection information.

    - The later calls must return the correct values without repeating inference.
    - Each later call must reuse its own earlier mapper launch object.

    **This exercises the cache keyed by argument-ID tuples, not disk caching or just the most-recent-call case.**
    """

    @dataclass(frozen=True)
    class State:
        value: object

    @qd.kernel
    def read(state: qd.RuntimeTyped) -> qd.f32:
        return state.value

    integer_state = State(3)
    float_state = State(7.5)
    assert read(integer_state) == 3.0
    integer_launch = read._primal._mapper.mapper_current_launch
    assert read(float_state) == 7.5
    float_launch = read._primal._mapper.mapper_current_launch

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("cached argument combinations should reuse their metadata")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    assert read(integer_state) == 3.0
    assert read._primal._mapper.mapper_current_launch is integer_launch
    assert read(float_state) == 7.5
    assert read._primal._mapper.mapper_current_launch is float_launch
