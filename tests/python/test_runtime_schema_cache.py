import gc
import typing
import weakref
from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._runtime_typing import dataclass_schemas, specialization_signatures
from quadrants.lang._runtime_typing.dataclass_schemas import (
    _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path,
    cached_infer_dataclass_schema,
    infer_member_type,
)
from quadrants.lang._runtime_typing.types import SchemaNeedingMemberChecks

from tests.helpers import test_utils


@pytest.mark.parametrize("slots", [False, True])
@pytest.mark.parametrize("unsafe_hash", [False, True])
@test_utils.test(arch=qd.cpu)
def test_schema_cache_does_not_modify_instances(slots: bool, unsafe_hash: bool) -> None:
    """Reuse inferred schemas without adding attributes to dataclass instances, including slotted instances."""

    @dataclass(frozen=not unsafe_hash, unsafe_hash=unsafe_hash, slots=slots)
    class State:
        value: object

    state = State(1)
    before = dict(vars(state)) if not slots else None
    first = cached_infer_dataclass_schema(state, "state")
    assert first.__dataclass_params__.frozen is True
    assert first.__dataclass_params__.unsafe_hash is False
    assert cached_infer_dataclass_schema(state, "state") is first
    if slots:
        assert _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(state) is None
    else:
        assert vars(state) == before
        assert _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(state) is not None
    assert not hasattr(state, "_qd_runtime_schemas")
    assert not hasattr(state, "_qd_runtime_guarded_schemas")


@test_utils.test(arch=qd.cpu)
def test_guard_cache_does_not_retain_parent_through_child() -> None:
    """Check that the schema cache allows the parent dataclass to be garbage-collected after application references
    are deleted, even when its child references it.
    """

    @dataclass
    class Child:
        value: int = 0

    @dataclass(frozen=True)
    class State:
        child: object

    child = Child()
    state = State(child)
    child.parent = state
    before = dict(vars(state))
    schema = cached_infer_dataclass_schema(state, "state")
    assert cached_infer_dataclass_schema(state, "state") is schema
    assert vars(state) == before
    assert _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(state) is not None
    key_id = id(state)
    ref = weakref.ref(state)
    del state, child, before
    gc.collect()
    assert ref() is None
    assert key_id not in _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path._entries


def _create_member_for_schema_reuse_test(member_kind: str) -> object:
    """Construct only the member value selected by a schema-reuse test case."""

    @dataclass(frozen=True)
    class Frozen:
        value: object

    @dataclass
    class Mutable:
        value: object

    @dataclass(unsafe_hash=True)
    class UnsafeHash:
        value: object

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

        case "tensor_subclass":

            class CustomTensor(qd.Tensor):
                pass

            return CustomTensor(qd.ndarray(qd.f32, shape=2))

        case "ndarray":
            return qd.ndarray(qd.f32, shape=2)

        case "vector":
            return qd.Vector([1, 2])

        case "undeclared_struct":
            return qd.Struct(value=1)

        case "declared_struct":
            return qd.types.struct(value=qd.i32)(value=1)

        case "buffer_view":
            return qd.BufferView(qd.ndarray(qd.f32, shape=2), offset=0, size=2)

        case "frozen_dataclass":
            return Frozen(1)

        case "unsafe_hash_dataclass":
            return UnsafeHash(1)

        case "unsafe_hash_with_mutable_child":
            return UnsafeHash(Mutable(1))

        case "mutable_dataclass":
            return Mutable(1)

        case "frozen_with_mutable_child":
            return Frozen(Mutable(1))

        case "unsupported_list":
            return []

    raise ValueError(f"Unknown schema-reuse test member kind: {member_kind}")


@pytest.mark.parametrize(
    "member_kind, expected_needs_member_check",
    [
        ("none", False),
        ("int", False),
        ("float", False),
        ("numpy_scalar", False),
        ("numpy_array", False),
        ("tensor", False),
        ("tensor_subclass", False),
        ("ndarray", False),
        ("vector", False),
        ("undeclared_struct", True),
        ("declared_struct", False),
        ("buffer_view", False),
        ("frozen_dataclass", False),
        ("unsafe_hash_dataclass", False),
        ("unsafe_hash_with_mutable_child", True),
        ("mutable_dataclass", True),
        ("frozen_with_mutable_child", True),
        ("unsupported_list", False),
    ],
)
@test_utils.test(arch=qd.cpu)
def test_member_values_require_type_rechecks_for_schema_reuse(
    member_kind: str, expected_needs_member_check: bool
) -> None:
    """Check whether each kind of dataclass member requires its type to be rechecked before reusing a cached schema."""
    member = _create_member_for_schema_reuse_test(member_kind)
    _, needs_member_check = infer_member_type(member, "state.value", frozenset())
    assert needs_member_check is expected_needs_member_check


@pytest.mark.parametrize("member_kind", ["tensor_subclass", "declared_struct", "buffer_view"])
@test_utils.test(arch=qd.cpu)
def test_frozen_dataclass_reuses_schema_without_member_checks(member_kind: str) -> None:
    """Check that a frozen dataclass containing a Tensor subclass, declared struct, or buffer view reuses the same
    schema without member checks.
    """

    @dataclass(frozen=True)
    class State:
        value: object

    state = State(_create_member_for_schema_reuse_test(member_kind))
    schema = cached_infer_dataclass_schema(state, "state")
    assert not schema._qd_needs_member_check
    assert cached_infer_dataclass_schema(state, "state") is schema


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@test_utils.test(arch=qd.cpu)
def test_array_members_do_not_need_schema_checks(backend: str) -> None:
    """Check that array members reuse their inferred schemas without member checks, even when another dataclass member
    needs checking.
    """

    @dataclass
    class Mutable:
        value: object

    @dataclass(frozen=True)
    class State:
        array: object
        other: object

    if backend == "torch":
        torch = pytest.importorskip("torch")
        array = torch.zeros(4)
    else:
        array = np.zeros(4, dtype=np.float32)
    _, needs_member_check = infer_member_type(array, "state.array", frozenset())
    assert not needs_member_check
    state = State(array, None)
    schema = cached_infer_dataclass_schema(state, "state")
    assert not schema._qd_needs_member_check
    array[:] = 7
    assert cached_infer_dataclass_schema(state, "state") is schema

    guarded = State(array, Mutable(1))
    cached_infer_dataclass_schema(guarded, "state")
    entries = _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(guarded)
    assert entries is not None
    entry = next(iter(entries.values()))
    assert isinstance(entry, SchemaNeedingMemberChecks)
    assert [name for name, _ in entry.member_guards] == ["other"]


@pytest.mark.parametrize("matrix_type", [qd.Matrix, qd.Vector], ids=["matrix", "vector"])
@test_utils.test(arch=qd.cpu)
def test_matrix_value_changes_preserve_dtype_and_cached_schema(
    matrix_type: type[qd.Matrix], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that changing Matrix or Vector values preserves the inferred dtype and reuses the same cached schema."""

    @dataclass(frozen=True)
    class State:
        matrix: object

    monkeypatch.setattr(
        qd.Matrix, "to_numpy", Mock(side_effect=AssertionError("Schema inference must not read matrix values"))
    )
    matrix = matrix_type([[1, 2]] if matrix_type is qd.Matrix else [1, 2], dt=qd.i32)
    state = State(matrix)
    schema = cached_infer_dataclass_schema(state, "state")
    assert schema.__dataclass_fields__["matrix"].type.dtype == qd.i32
    assert not schema._qd_needs_member_check
    matrix.fill(3)
    assert cached_infer_dataclass_schema(state, "state") is schema


@pytest.mark.parametrize("matrix_type", [qd.Matrix, qd.Vector], ids=["matrix", "vector"])
@test_utils.test(arch=qd.cpu)
def test_schema_member_checks_only_include_mutable_dataclass_sibling(matrix_type: type[qd.Matrix]) -> None:
    """Check that a cached schema's member checks include the mutable dataclass sibling but exclude the Matrix or
    Vector member.
    """

    @dataclass
    class Mutable:
        value: object

    @dataclass(frozen=True)
    class State:
        matrix: object
        other: object

    matrix = matrix_type([[1, 2]] if matrix_type is qd.Matrix else [1, 2], dt=qd.i32)
    state = State(matrix, Mutable(1))
    cached_infer_dataclass_schema(state, "state")
    entries = _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(state)
    assert entries is not None
    entry = next(iter(entries.values()))
    assert isinstance(entry, SchemaNeedingMemberChecks)
    assert [name for name, _ in entry.member_guards] == ["other"]


@test_utils.test(arch=qd.cpu)
def test_deferred_error_schemas_are_cached() -> None:
    """Check that schemas with deferred member errors are cached while mutable child dataclasses still trigger member
    checks.
    """

    @dataclass
    class Mutable:
        value: object

    @dataclass(frozen=True)
    class State:
        unsupported: object
        other: object

    state = State([], None)
    schema = cached_infer_dataclass_schema(state, "state")
    assert schema._qd_has_deferred_errors
    assert not schema._qd_needs_member_check
    entries = _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(state)
    assert entries is not None
    assert next(iter(entries.values())) is schema
    state.unsupported.append(1)
    assert cached_infer_dataclass_schema(state, "state") is schema

    child = Mutable([])
    guarded = State([], child)
    first = cached_infer_dataclass_schema(guarded, "guarded")
    entries = _schema_by_dataclass_instance_then_compiler_settings_and_ancestor_path.get(guarded)
    assert entries is not None
    entry = next(iter(entries.values()))
    assert isinstance(entry, SchemaNeedingMemberChecks)
    assert [name for name, _ in entry.member_guards] == ["other"]
    child.value = 1
    assert cached_infer_dataclass_schema(guarded, "guarded") is not first


@test_utils.test()
def test_two_kernels_reuse_in_memory_frozen_dataclass_arg_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that two kernels skip repeated argument-type inference for the same frozen dataclass while reading updated
    array contents.
    """

    @dataclass(frozen=True)
    class State:
        tensor: object

    @qd.kernel
    def read(state: State) -> qd.i32:
        return state.tensor[0]

    @qd.kernel
    def twice(state: State) -> qd.i32:
        return state.tensor[0] * 2

    first = qd.ndarray(qd.i32, shape=1)
    first[0] = 3
    wrapped = qd.Tensor(first)
    state = State(wrapped)
    assert read(state) == 3
    assert twice(state) == 6

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("unchanged arguments should reuse inferred metadata")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    first[0] = 9
    assert read(state) == 9
    assert twice(state) == 18


@test_utils.test(arch=qd.cpu, require=qd.extension.data64)
def test_in_memory_schema_cache_respects_reinitialized_numeric_defaults() -> None:
    """Check that reinitializing Quadrants changes the inferred floating-point precision for the same frozen dataclass."""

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
    """Check that repeated calls with unchanged frozen or mutable dataclasses reuse the same schema object."""

    @dataclass(frozen=frozen)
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


@test_utils.test(arch=qd.cpu)
def test_mutable_dataclass_type_changes_select_matching_schema() -> None:
    """Check that changing a mutable member from int to float selects a different schema, and changing it back to int
    reuses the original schema object.
    """

    @dataclass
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
    [(_, _, integer_schema)] = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    state.value = 4.5
    assert read(container) == 4.5
    [(_, _, float_schema)] = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    assert float_schema is not integer_schema
    state.value = 7
    assert read(container) == 7
    [(_, _, restored_schema)] = read._primal._current_launch.outer_dataclass_schemas_in_data_oriented_args
    assert restored_schema is integer_schema


@pytest.mark.parametrize("frozen", [False, True])
@test_utils.test(arch=qd.cpu)
def test_frozen_dataclasses_skip_repeated_member_type_inference(frozen: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that a second call with unchanged values skips member-type inference for frozen dataclasses but repeats
    it for mutable dataclasses.
    """

    @dataclass(frozen=frozen)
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
    if frozen:
        infer_member_type.assert_not_called()
    else:
        assert any(call.args[0] is state.value for call in infer_member_type.call_args_list)


@test_utils.test(arch=qd.cpu)
def test_alternating_frozen_dataclasses_reuse_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that alternating between frozen dataclasses with integer and float members skips repeated argument-type
    inference.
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


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_reuse_mapper_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that changing an unused set member of a frozen dataclass still lets repeated calls skip argument-type
    inference and reuse launch metadata.
    """

    @dataclass(frozen=True)
    class State:
        output: object
        unused: object

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> None:
        state.output[0] += 1

    output = qd.ndarray(qd.i32, shape=1)
    output[0] = 0
    state = State(output, set())
    run(state)
    assert output[0] == 1
    launch = run._primal._mapper.mapper_current_launch
    assert run._primal._mapper._mapping_cache
    assert launch.has_deferred_errors

    def reject_inference(*args: object, **kwargs: object) -> typing.NoReturn:
        raise AssertionError("mapper cache should skip inference")

    monkeypatch.setattr(specialization_signatures, "infer_kernel_dataclass_arg_types", reject_inference)
    state.unused.add(4)
    run(state)
    assert output[0] == 2
    assert run._primal._mapper.mapper_current_launch is launch
    assert run._primal._current_launch.has_deferred_errors
