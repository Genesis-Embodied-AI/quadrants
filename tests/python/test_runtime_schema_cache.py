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
    """It checks that **schema caching leaves the supplied dataclass unchanged**, including when it uses slots.

    The test creates a dataclass containing one integer:

    ```python
    state = State(1)
    first = cached_infer_dataclass_schema(state, "state")
    second = cached_infer_dataclass_schema(state, "state")
    ```

    It asserts that both requests return the same schema object and that no schema-cache attributes appear on `state`.

    - For ordinary instances, the instance cache contains an entry and `vars(state)` is unchanged.
    - For slotted instances without weak-reference support, the instance cache has no entry, but schema reuse still
      works.
    - Both `frozen=True` and `unsafe_hash=True` produce a schema marked frozen, without propagating `unsafe_hash=True`.

    **Returning the same schema does not prove that member-type inference was skipped.** This test runs no kernel.
    """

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
    """It checks that **the schema cache does not keep a dataclass alive through a child that refers back to it**.

    The references form this cycle:

    ```python
    child = Child()
    state = State(child)
    child.parent = state
    ```

    `State` is frozen, but `Child` is mutable. The extra `parent` attribute is not a declared dataclass field.

    The test caches the schema, verifies reuse, and deletes the application's references to both objects. It then runs
    Python's garbage collector, which frees unreachable objects, including reference cycles.

    - A weak reference to `state` must report that the object is gone.
    - Its instance-cache entry must also be gone.

    **The cache must not turn this otherwise collectible cycle into a memory leak.** This test runs no kernel.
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
    """It creates **one representative member value for the selected schema-reuse case**.

    For example:

    ```python
    _create_member_for_schema_reuse_test("numpy_array")
    _create_member_for_schema_reuse_test("frozen_with_mutable_child")
    ```

    The first returns a NumPy array. The second returns a frozen dataclass containing a mutable dataclass.

    Only the selected case creates its arrays or other member objects. **This helper constructs inputs; it makes no
    assertions about schema reuse.**
    """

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
    """It checks **which member values require their inferred type to be checked again before schema reuse**.

    For each representative value, the test asks inference for its type and its check requirement:

    ```python
    member = _create_member_for_schema_reuse_test(member_kind)
    _, needs_member_check = infer_member_type(member, "state.value", frozenset())
    ```

    - Mutable dataclasses and undeclared Struct values require checks.
    - Frozen or `unsafe_hash` dataclasses containing mutable children also require checks.
    - The tested scalars, arrays, Tensor wrappers, Vector, declared Struct, and BufferView do not require checks.
    - An unsupported list produces a reusable deferred error description rather than a member-check requirement.

    **This tests classification, not whether changing a member later produces the correct kernel result.** It runs no
    kernel.
    """
    member = _create_member_for_schema_reuse_test(member_kind)
    _, needs_member_check = infer_member_type(member, "state.value", frozenset())
    assert needs_member_check is expected_needs_member_check


@pytest.mark.parametrize("member_kind", ["tensor_subclass", "declared_struct", "buffer_view"])
@test_utils.test(arch=qd.cpu)
def test_frozen_dataclass_reuses_schema_without_member_checks(member_kind: str) -> None:
    """It checks that **a frozen dataclass containing certain compound values reuses its schema without member checks**.

    The structure is:

    ```python
    @dataclass(frozen=True)
    class State:
        value: object
    ```

    The test runs with a Tensor subclass, a declared Struct, and a BufferView. It infers the schema twice for the same
    instance and checks:

    - The schema says that no member checks are required.
    - Both requests return the same schema object.

    **It does not mutate these values or run a kernel.** It checks the schema's reuse requirement and identity.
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
    """It checks that **changing array contents does not invalidate a frozen dataclass's schema**, and that an array
    does
    not add checks when a mutable dataclass sibling does.

    The test uses this structure:

    ```python
    @dataclass(frozen=True)
    class State:
        array: object
        other: object
    ```

    It first caches the schema for `State(array, None)`, fills the array with sevens, and checks that the same schema is
    returned without member checks.

    It then infers a schema for `State(array, Mutable(1))` and inspects the cached entry:

    - `array` is not in the member-check list.
    - `other` is the only member in that list.

    It runs with NumPy and Torch arrays, skipping Torch when unavailable. **It does not run a kernel or change the
    array's
    shape or dtype.**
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
    """It checks that **changing Matrix or Vector elements preserves the inferred dtype and reuses the cached schema**.

    The test puts an integer Matrix or Vector in a frozen dataclass:

    ```python
    state = State(matrix)
    schema = cached_infer_dataclass_schema(state, "state")
    matrix.fill(3)
    ```

    It checks that the member's inferred dtype is `qd.i32`, the schema needs no member checks, and inference after
    `fill`
    returns the same schema object.

    The test also replaces `Matrix.to_numpy` with a function that raises if called. This checks that schema inference
    uses
    the recorded type rather than converting the elements to a NumPy array.

    **It tests schema inference and reuse, not a compiled kernel's Matrix or Vector calculations.**
    """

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
    """It checks that **a frozen dataclass containing a Matrix/Vector and a mutable child dataclass only rechecks the
    mutable child's member types**.

    The structure is roughly:

    ```python
    @dataclass
    class Mutable:
        value: object

    @dataclass(frozen=True)
    class State:
        matrix: object
        other: Mutable
    ```

    The test infers and caches a schema for `State(matrix, Mutable(1))`. It then inspects the cached entry and asserts
    that
    its member-check list contains only `"other"`.

    - `matrix` needs no check: its shape and dtype are treated as invariant.
    - `other` needs checking: freezing `State` prevents replacing `state.other`, but `state.other.value` can still
      change
      type.

    It runs once with a Matrix and once with a Vector. **It tests which checks are recorded, not whether a later type
    change produces the correct kernel result.**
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
    """It checks that **an unsupported member does not prevent schema reuse**, while mutable children still receive the
    checks they need.

    The test uses two frozen dataclasses:

    ```python
    state = State([], None)
    child = Mutable([])
    guarded = State([], child)
    ```

    A deferred error is a stored description of an unsupported member, raised only if compilation accesses that member.

    - For `state`, the cache stores the schema directly. Appending to the unsupported list still returns that schema.
    - For `guarded`, the cache stores a schema with checks for `"other"`, the mutable child.
    - Changing `child.value` from a list to an integer causes inference to return a different schema.

    **It checks caching and type-change detection without running a kernel or accessing the unsupported list in one.**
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
    """It checks that **two kernels reuse inferred argument types for the same frozen dataclass while reading current
    array contents**.

    Both kernels receive one dataclass containing a Tensor-backed ndarray:

    ```python
    first[0] = 3
    assert read(state) == 3
    assert twice(state) == 6
    ```

    After those calls, the test replaces argument-type inference with a function that raises if called. It changes the
    array element to `9` and calls both kernels again.

    - The results must be `9` and `18`.
    - Neither call may repeat argument-type inference.

    **This checks in-memory argument-type reuse and live array reads. It does not test disk-cache reuse.**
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
    """It checks that **reinitializing Quadrants with a different default float type changes inference for the same
    frozen dataclass instance**.

    The value needs more precision than a 32-bit float can retain:

    ```python
    state = State(1.0 + 2**-30)
    ```

    The kernel returns a 64-bit float, so its output exposes the precision chosen for the input member.

    - With the initial default float type, the result rounds to `1.0`.
    - After `qd.init(default_fp=qd.f64)`, the result preserves `state.value`.
    - After reinitialization and the second call, the kernel has one compiled variant in its current collection.

    **This checks that in-memory reuse does not preserve an obsolete inferred type across reinitialization. It does not
    check either disk cache.**
    """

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

    ```python
    state = State(3)
    container = Container(state)
    assert read(container) == 3
    ```

    The test records the schema attached to the first launch, then calls the kernel again.

    - Both calls return `3`.
    - Both locate the dataclass at argument index `0`, attribute path `("state",)`.
    - Both use the same schema object.

    It runs with frozen and mutable dataclasses. **Schema identity alone does not show whether member-type inference was
    skipped; inference can rediscover the same types and return a shared schema.**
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
    """It checks that **a mutable scalar's type selects the matching schema, including reuse when its original type
    returns**.

    A data-oriented argument holds the dataclass, and the kernel reads its `value` member. The calls follow this
    sequence:

    ```python
    state.value = 3
    state.value = 4.5
    state.value = 7
    ```

    There is a kernel call after each assignment.

    - The results must be `3`, `4.5`, and `7`.
    - The float call must use a different schema from the first integer call.
    - The final integer call must reuse the original integer schema object.

    **It checks schema selection and numerical results, not how many compiled kernel variants were created.**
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
    """It checks that **a repeated call skips member-type inference for a frozen dataclass but repeats it for a mutable
    one**.

    The kernel reads a dataclass stored on a data-oriented argument:

    ```python
    state = State(3)
    container = Container(state)
    assert read(container) == 3
    assert read(container) == 3
    ```

    A wrapper records calls to `infer_member_type` while allowing inference to run normally. The test clears that record
    between the two kernel calls.

    - The first call must infer the scalar member's type.
    - The second call must make no member-type inference calls for a frozen dataclass.
    - The second call must infer the scalar again for a mutable dataclass.

    **Unlike checking schema identity alone, this directly checks whether inference work was skipped.**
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
    """It checks that **alternating between two frozen dataclass arguments reuses each argument's inferred types**,
    rather
    than remembering only the most recent call.

    The sequence is:

    ```python
    read(integer_state)  # 3.0
    read(float_state)    # 7.5
    read(integer_state)  # 3.0
    read(float_state)    # 7.5
    ```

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


@test_utils.test(arch=qd.cpu)
def test_unused_deferred_members_reuse_mapper_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """It checks that **mutating an unused set does not prevent reuse of a frozen dataclass's argument types**, while
    the
    kernel continues updating its output array.

    The dataclass contains:

    ```python
    state = State(output, set())
    ```

    The kernel increments `output[0]` without accessing the set. After the first call, the test disables argument-type
    inference, adds `4` to the set, and calls the kernel again.

    - The output advances from `0` to `1`, then to `2`.
    - The second call reuses the first mapper launch object and does not repeat inference.
    - The launch still records that an unused member has a deferred error, a description of why that member is
      unsupported.

    **This checks the argument-ID tuple cache and live output writes. It does not test disk-cache reuse or access to the
    set from a kernel.**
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
