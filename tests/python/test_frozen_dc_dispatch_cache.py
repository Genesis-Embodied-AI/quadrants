"""Tests for frozen-dataclass dispatch caching.

Verifies that the per-launch field plan cache (`_frozen_dc_plans`) and the per-instance unwrapped-value cache
(stored outside the instance) in `_func_base._recursive_set_args` work correctly for frozen dataclasses with ndarray
fields. The caching must be transparent: calling a kernel multiple times with the same frozen struct instance must
produce identical results, and the cached values must not interfere when the same struct type is used with different
kernel instances or when a new struct instance is created.
"""

import dataclasses

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._func_base import _frozen_dc_plans, _get_frozen_dc_plan
from quadrants.lang._runtime_typing.dataclass_schemas import (
    cached_infer_dataclass_schema,
)

from tests.helpers import test_utils

_M, _N = 3, 4


# ---------------------------------------------------------------------------
# Basic: frozen dataclass with ndarray fields, called multiple times.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_cache_basic_ndarray():
    """Calling a kernel with a frozen-dataclass struct arg multiple times produces correct results each time."""

    @dataclasses.dataclass(frozen=True)
    class State:
        a: qd.types.NDArray[qd.i32, 2]

    @qd.kernel
    def fill(state: State):
        for i, j in qd.ndrange(_M, _N):
            state.a[i, j] = i * 100 + j

    a = qd.ndarray(qd.i32, shape=(_M, _N))
    state = State(a=a)

    fill(state)
    expected = np.array([[i * 100 + j for j in range(_N)] for i in range(_M)], dtype=np.int32)
    np.testing.assert_array_equal(a.to_numpy(), expected)

    fill(state)
    np.testing.assert_array_equal(a.to_numpy(), expected)

    fill(state)
    np.testing.assert_array_equal(a.to_numpy(), expected)


# ---------------------------------------------------------------------------
# Multi-field: struct with many ndarray fields (mirrors Genesis pattern).
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_cache_multi_field():
    """A frozen dataclass with multiple ndarray fields, all used in the same kernel."""

    @dataclasses.dataclass(frozen=True)
    class State:
        pos: qd.types.NDArray[qd.f32, 1]
        vel: qd.types.NDArray[qd.f32, 1]
        acc: qd.types.NDArray[qd.f32, 1]

    @qd.kernel
    def step(state: State, dt: float):
        for i in range(4):
            state.vel[i] += state.acc[i] * dt
            state.pos[i] += state.vel[i] * dt

    pos = qd.ndarray(qd.f32, shape=(4,))
    vel = qd.ndarray(qd.f32, shape=(4,))
    acc = qd.ndarray(qd.f32, shape=(4,))

    acc.from_numpy(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))

    state = State(pos=pos, vel=vel, acc=acc)
    dt = 0.1

    step(state, dt)
    np.testing.assert_allclose(vel.to_numpy(), [0.1, 0.2, 0.3, 0.4], atol=1e-6)
    np.testing.assert_allclose(pos.to_numpy(), [0.01, 0.02, 0.03, 0.04], atol=1e-6)

    step(state, dt)
    np.testing.assert_allclose(vel.to_numpy(), [0.2, 0.4, 0.6, 0.8], atol=1e-6)


# ---------------------------------------------------------------------------
# Separate struct instances: new instance must NOT use stale cached values.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_cache_separate_instances():
    """Two different instances of the same frozen dataclass type must produce independent results."""

    @dataclasses.dataclass(frozen=True)
    class State:
        a: qd.types.NDArray[qd.i32, 1]

    @qd.kernel
    def fill(state: State, val: qd.i32):
        for i in range(4):
            state.a[i] = val

    a1 = qd.ndarray(qd.i32, shape=(4,))
    a2 = qd.ndarray(qd.i32, shape=(4,))

    s1 = State(a=a1)
    s2 = State(a=a2)

    fill(s1, 10)
    fill(s2, 20)

    np.testing.assert_array_equal(a1.to_numpy(), [10, 10, 10, 10])
    np.testing.assert_array_equal(a2.to_numpy(), [20, 20, 20, 20])


# ---------------------------------------------------------------------------
# Multiple kernels sharing the same struct: field plan cache keyed correctly.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_cache_multiple_kernels():
    """Two kernels using different subsets of a frozen struct's fields must not interfere via the plan cache."""

    @dataclasses.dataclass(frozen=True)
    class State:
        x: qd.types.NDArray[qd.i32, 1]
        y: qd.types.NDArray[qd.i32, 1]

    @qd.kernel
    def write_x(state: State):
        for i in range(4):
            state.x[i] = 42

    @qd.kernel
    def write_y(state: State):
        for i in range(4):
            state.y[i] = 99

    x = qd.ndarray(qd.i32, shape=(4,))
    y = qd.ndarray(qd.i32, shape=(4,))
    state = State(x=x, y=y)

    write_x(state)
    np.testing.assert_array_equal(x.to_numpy(), [42, 42, 42, 42])
    np.testing.assert_array_equal(y.to_numpy(), [0, 0, 0, 0])

    write_y(state)
    np.testing.assert_array_equal(x.to_numpy(), [42, 42, 42, 42])
    np.testing.assert_array_equal(y.to_numpy(), [99, 99, 99, 99])


# ---------------------------------------------------------------------------
# Unwrapped member values are cached outside frozen instances.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Template-key cache: verify _qd_mem_spec_sig is cached per annotated type (covariant reuse).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field_backend", [False, True])
@test_utils.test(arch=qd.cpu)
def test_dataclass_subclass_shares_schema_across_base_annotations(field_backend: bool) -> None:
    """Check that both base annotations use the subclass schema and can write its ndarray or Field members."""

    @dataclasses.dataclass(frozen=True)
    class Base1:
        a: qd.Template

    @dataclasses.dataclass(frozen=True)
    class Base2:
        b: qd.Template

    @dataclasses.dataclass(frozen=True)
    class Sub(Base1, Base2):
        pass

    @qd.kernel
    def use1(dat: Base1):
        for i in range(4):
            dat.a[i] = 1

    @qd.kernel
    def use2(dat: Base2):
        for i, j in qd.ndrange(2, 2):
            dat.b[i, j] = 2.0

    create_array = qd.field if field_backend else qd.ndarray
    sub = Sub(a=create_array(qd.i32, shape=4), b=create_array(qd.f32, shape=(2, 2)))
    use1(sub)
    use2(sub)
    assert use1._primal._current_launch.runtime_arg_metas[0].annotation is (
        use2._primal._current_launch.runtime_arg_metas[0].annotation
    )
    np.testing.assert_array_equal(sub.a.to_numpy(), np.ones(4, dtype=np.int32))
    np.testing.assert_array_equal(sub.b.to_numpy(), np.full((2, 2), 2.0))


# ---------------------------------------------------------------------------
# all-Field cache: the _recursive_set_args shortcut must be keyed per annotated type.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Identity keying: the per-annotation caches must not conflate two metaclass-equal ancestors.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_caches_identity_keyed_against_metaclass_eq() -> None:
    """Check that schemas and launch caches distinguish dataclasses with metaclass-equal source classes."""
    from quadrants.lang._runtime_typing.dataclass_launch_values import (
        _all_fields_by_dataclass_instance,
        _member_values_by_dataclass_instance,
        cached_get_dataclass_member_values,
    )

    class EqMeta(type):
        # Hostile spoof: make distinct classes compare and hash equal, which a class-keyed dict would conflate.
        def __eq__(cls, other):
            return isinstance(other, EqMeta)

        def __hash__(cls):
            return 0

    @dataclasses.dataclass(frozen=True)
    class Base1(metaclass=EqMeta):
        x1: qd.types.NDArray[qd.i32, 1]

    @dataclasses.dataclass(frozen=True)
    class Base2(metaclass=EqMeta):
        x2: qd.types.NDArray[qd.i32, 1]

    assert Base1 == Base2 and hash(Base1) == hash(Base2) and Base1 is not Base2  # the spoof is in effect

    @dataclasses.dataclass(frozen=True)
    class Sub(Base1, Base2):
        pass

    sub = Sub(x1=qd.ndarray(qd.i32, shape=(2,)), x2=qd.ndarray(qd.i32, shape=(3,)))
    schema1 = cached_infer_dataclass_schema(Base1(sub.x1), "base1")
    schema2 = cached_infer_dataclass_schema(Base2(sub.x2), "base2")
    assert schema1 is not schema2 and schema1 != schema2
    assert len({schema1, schema2}) == 2

    u1 = cached_get_dataclass_member_values(sub, schema1, schema1.fields)
    u2 = cached_get_dataclass_member_values(sub, schema2, schema2.fields)
    assert set(u1) == {"x1"} and set(u2) == {"x2"}

    unwrapped_cache = _member_values_by_dataclass_instance.get(sub)
    all_field_cache = _all_fields_by_dataclass_instance.get(sub)
    assert unwrapped_cache is not None and all_field_cache is not None
    for schema in (schema1, schema2):
        assert unwrapped_cache[id(schema)][0] is schema
        assert all_field_cache[id(schema)][0] is schema
    assert cached_get_dataclass_member_values(sub, schema2, schema2.fields) == u2
    assert cached_get_dataclass_member_values(sub, schema1, schema1.fields) == u1


# ---------------------------------------------------------------------------
# Many fields: exercise with a larger struct to stress the plan cache.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_cache_many_fields():
    """A struct with 10 fields: only the 2 used by the kernel should be in the plan, all 10 in the unwrap cache."""

    @dataclasses.dataclass(frozen=True)
    class BigState:
        f0: qd.types.NDArray[qd.f32, 1]
        f1: qd.types.NDArray[qd.f32, 1]
        f2: qd.types.NDArray[qd.f32, 1]
        f3: qd.types.NDArray[qd.f32, 1]
        f4: qd.types.NDArray[qd.f32, 1]
        f5: qd.types.NDArray[qd.f32, 1]
        f6: qd.types.NDArray[qd.f32, 1]
        f7: qd.types.NDArray[qd.f32, 1]
        f8: qd.types.NDArray[qd.f32, 1]
        f9: qd.types.NDArray[qd.f32, 1]

    @qd.kernel
    def use_two(bs: BigState):
        for i in range(4):
            bs.f0[i] = 1.0
            bs.f9[i] = 2.0

    arrays = [qd.ndarray(qd.f32, shape=(4,)) for _ in range(10)]
    state = BigState(*arrays)

    use_two(state)
    np.testing.assert_allclose(arrays[0].to_numpy(), [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(arrays[9].to_numpy(), [2.0, 2.0, 2.0, 2.0])
    for idx in range(1, 9):
        np.testing.assert_allclose(arrays[idx].to_numpy(), [0.0, 0.0, 0.0, 0.0])

    use_two(state)
    np.testing.assert_allclose(arrays[0].to_numpy(), [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(arrays[9].to_numpy(), [2.0, 2.0, 2.0, 2.0])


# -----------------------------------------------------------------------------------------------------------------------
# id() reuse guard: _get_frozen_dc_plan must not return a stale plan when a new used_params set is allocated at the same
# address as a garbage-collected one.
# -----------------------------------------------------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_plan_id_reuse_guard():
    """Simulate id() reuse: after the original used_params set is deleted, a new set at the same address must not
    receive the stale cached plan.  CPython 3.13+ (mimalloc) makes this scenario likely in practice.
    """
    from quadrants.lang._name_utils import create_argument_path

    @dataclasses.dataclass(frozen=True)
    class S:
        x: qd.types.NDArray[qd.i32, 1]

    schema = cached_infer_dataclass_schema(S(qd.ndarray(qd.i32, shape=(1,))), "S")
    fields_dict = schema.fields
    flat_x = create_argument_path(("S",), "x")

    params_a = {flat_x, ("S", "y")}
    plan_a = _get_frozen_dc_plan(params_a, schema, ("S",), fields_dict)
    assert len(plan_a) == 1
    assert plan_a[0][0] == "x"
    assert plan_a[0][1] == flat_x

    saved_id = id(params_a)
    del params_a

    params_b = {("S", "z")}
    if id(params_b) == saved_id:
        plan_b = _get_frozen_dc_plan(params_b, schema, ("S",), fields_dict)
        assert plan_b == (), (
            f"id() reuse guard failed: got plan {plan_b!r} from a stale cache entry "
            f"instead of empty tuple for params_b={params_b!r}"
        )


# -----------------------------------------------------------------------------------------------------------------------
# qd.reset() must clear _frozen_dc_plans so stale entries from a previous qd.init() cycle don't leak into a fresh
# session.
# -----------------------------------------------------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_plans_cleared_on_reset():
    """After qd.reset(), _frozen_dc_plans must be empty."""

    @dataclasses.dataclass(frozen=True)
    class State:
        a: qd.types.NDArray[qd.i32, 1]

    @qd.kernel
    def fill(state: State):
        for i in range(4):
            state.a[i] = 7

    a = qd.ndarray(qd.i32, shape=(4,))
    fill(State(a=a))
    np.testing.assert_array_equal(a.to_numpy(), [7, 7, 7, 7])

    assert len(_frozen_dc_plans) > 0, "Plan cache should be populated after kernel call"

    qd.reset()
    assert len(_frozen_dc_plans) == 0, "qd.reset() must clear _frozen_dc_plans"


# ---------------------------------------------------------------------------
# End-to-end: kernel correctness survives qd.reset() with frozen dataclass args.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_frozen_dc_kernel_correct_after_reset():
    """A kernel using a frozen dataclass must produce correct results after qd.reset() re-initializes the runtime,
    even though the plan cache was cleared.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        a: qd.types.NDArray[qd.i32, 1]

    @qd.kernel
    def fill(state: State, val: qd.i32):
        for i in range(4):
            state.a[i] = val

    a1 = qd.ndarray(qd.i32, shape=(4,))
    fill(State(a=a1), 10)
    np.testing.assert_array_equal(a1.to_numpy(), [10, 10, 10, 10])

    qd.reset()
    qd.init(arch=qd.cpu)

    a2 = qd.ndarray(qd.i32, shape=(4,))
    fill(State(a=a2), 20)
    np.testing.assert_array_equal(a2.to_numpy(), [20, 20, 20, 20])


# ---------------------------------------------------------------------------
# Regression: qd.grouped() on flattened struct ndarray field after field->ndarray switch.
# ---------------------------------------------------------------------------


@test_utils.test(arch=qd.cpu)
def test_grouped_on_struct_ndarray_after_field_to_ndarray_switch():
    """Check that qd.grouped can iterate a dataclass Tensor member backed by a field, then by an ndarray after
    qd.reset().
    """

    @dataclasses.dataclass(frozen=True)
    class Info:
        weights: qd.Tensor

    @qd.kernel
    def sum_via_grouped(info: qd.RuntimeTyped, out: qd.types.ndarray()):
        for I in qd.grouped(info.weights):
            qd.atomic_add(out[0], info.weights[I])

    # Cycle 1: field backend
    w1 = qd.field(qd.f32, shape=(4,))
    w1.fill(1.0)
    o1 = qd.ndarray(qd.f32, shape=(1,))
    sum_via_grouped(Info(weights=qd.Tensor(w1)), o1)
    np.testing.assert_allclose(o1.to_numpy(), [4.0])

    qd.reset()
    qd.init(arch=qd.cpu)

    # Cycle 2: ndarray backend - this is the case that failed before the fix.
    w2 = qd.ndarray(qd.f32, shape=(4,))
    w2.fill(2.0)
    o2 = qd.ndarray(qd.f32, shape=(1,))
    sum_via_grouped(Info(weights=qd.Tensor(w2)), o2)
    np.testing.assert_allclose(o2.to_numpy(), [8.0])


@pytest.mark.parametrize("storage", ["dict", "slots", "weak_slots"])
@test_utils.test(arch=qd.cpu)
def test_dataclass_launch_values_do_not_add_instance_attributes(storage: str) -> None:
    """Check that repeated launch-value reads work without adding attributes, including for slotted dataclasses."""
    from quadrants.lang._runtime_typing.dataclass_launch_values import (
        cached_get_dataclass_member_values,
    )

    class WeakReferenceSupport:
        __slots__ = ("__weakref__",)

    state_type = dataclasses.make_dataclass(
        "State",
        [("array", qd.Tensor), ("count", int)],
        bases=(WeakReferenceSupport,) if storage == "weak_slots" else (),
        frozen=True,
        slots=storage != "dict",
    )
    array = qd.ndarray(qd.i32, shape=(2,))
    state = state_type(qd.Tensor(array), 3)
    schema = cached_infer_dataclass_schema(state, "state")
    original_attributes = vars(state).copy() if storage == "dict" else None
    for _ in range(2):
        values = cached_get_dataclass_member_values(state, schema, schema.fields)
        assert values["array"] is array
        assert values["count"] == 3
    if original_attributes is not None:
        assert vars(state) == original_attributes
    assert not hasattr(state, "_qd_dc_unwrapped")
    assert not hasattr(state, "_qd_all_field")


@test_utils.test(arch=qd.cpu)
def test_dataclass_launch_value_cache_does_not_retain_parent_through_member() -> None:
    """Check that a cached member pointing back to its dataclass does not prevent either object being garbage-collected."""
    import gc
    import weakref

    from quadrants.lang._runtime_typing.dataclass_launch_values import (
        cached_get_dataclass_member_values,
    )

    class Member:
        pass

    @dataclasses.dataclass(frozen=True)
    class State:
        member: object

    member = Member()
    state = State(member)
    member.parent = state
    schema = cached_infer_dataclass_schema(state, "state")
    assert cached_get_dataclass_member_values(state, schema, schema.fields)["member"] is member
    state_ref = weakref.ref(state)
    member_ref = weakref.ref(member)
    del state, member
    gc.collect()
    assert state_ref() is None
    assert member_ref() is None
