import dataclasses
import enum
import typing
from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize(
    "annotation",
    [
        object,
        int,
        typing.Final,
        typing.Final[int],
        typing.Final[list],
        typing.Final[object],
        typing.Final["Missing"],
        "Final[Missing]",
    ],
)
@test_utils.test()
def test_dataclass_constants_ignore_field_annotations(annotation: typing.Any) -> None:
    """Check that constants specialize on their actual type and value, regardless of the field annotation.

    A user field named _key must not interfere with specialization selection.
    """

    class Mode(enum.IntEnum):
        A = 1
        B = 2

    def encode(value: typing.Any) -> int:
        """Expose the actual constant's type and value through a kernel result."""
        return len(type(value).__name__) * 100 + (len(value) if isinstance(value, str) else int(value))

    @dataclasses.dataclass(frozen=True)
    class State:
        value: annotation
        _key: int = 0

    @qd.func
    def inner(state: qd.RuntimeTyped):
        return qd.static(encode(state.value))

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return inner(state)

    values = [True, 1, 1.0, "one", Mode.A]
    for value in values:
        assert run(State(value)) == encode(value)
    assert len(run._primal._materialized_kernels) == len(values)
    for value in values:
        assert run(State(value)) == encode(value)
    assert len(run._primal._materialized_kernels) == len(values)
    assert run(State(2)) == encode(2)
    assert len(run._primal._materialized_kernels) == len(values) + 1


@pytest.mark.parametrize("unused", [[7], np.int32(3)], ids=["list", "numpy-scalar"])
@pytest.mark.parametrize("in_data_oriented", [False, True])
@test_utils.test()
def test_unused_members_allow_reading_constant_sibling(unused: object, in_data_oriented: bool) -> None:
    """Check that unused supported and unsupported members allow reading a constant sibling through qd.func, directly or
    beneath a data-oriented argument.
    """

    @dataclasses.dataclass(frozen=True)
    class State:
        unused: int
        good: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self, state: State) -> None:
            self.state = state

    @qd.func
    def read(state: qd.RuntimeTyped) -> qd.i32:
        if qd.static(in_data_oriented):
            return state.good

        return qd.static(state.good)

    annotation = qd.Template if in_data_oriented else qd.RuntimeTyped

    @qd.kernel
    def run(arg: annotation) -> qd.i32:
        if qd.static(in_data_oriented):
            return read(arg.state)

        return read(arg)

    for value in (3, 7):
        state = State(unused, value)
        assert run(DataOriented(state) if in_data_oriented else state) == value


@test_utils.test()
def test_used_unsupported_constant_value_is_rejected() -> None:
    """Check that accessing an unsupported constant list value raises an error."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: int
        good: object

    @qd.kernel
    def used(state: qd.RuntimeTyped) -> qd.i32:
        return qd.static(state.value[0])

    state = State([7], 3)
    with pytest.raises(Exception, match="state.value.*unsupported runtime type list"):
        used(state)


@test_utils.test()
def test_dataclass_scalar_members_are_constants() -> None:
    """Check that one dataclass can supply multiple scalar constants to a kernel."""

    @dataclass(frozen=True)
    class Params:
        scale: object  # compile-time constant
        bias: float  # compile-time constant

    @qd.kernel
    def apply(p: Params, x: qd.types.NDArray[qd.f32, 1]):
        s = qd.static(p.scale)
        for i in x:
            x[i] = x[i] * s + p.bias

    x = qd.ndarray(qd.f32, shape=(3,))
    for i in range(3):
        x[i] = float(i)
    apply(Params(scale=2.0, bias=1.0), x)
    # Both scale and bias are compiled constants.
    for i in range(3):
        assert abs(x[i] - (float(i) * 2.0 + 1.0)) < 1e-5


@test_utils.test()
def test_constant_field_with_ndarray_sibling() -> None:
    """Check that a kernel can use a constant scalar to update an ndarray stored in the same dataclass."""

    @dataclass(frozen=True)
    class State:
        n: object
        buf: qd.types.NDArray[qd.i32, 1]

    @qd.kernel
    def fill(state: State):
        n_const = qd.static(state.n)
        for i in range(n_const):
            state.buf[i] = n_const - i

    buf = qd.ndarray(qd.i32, shape=(5,))
    fill(State(n=5, buf=buf))
    for i in range(5):
        assert buf[i] == 5 - i


@test_utils.test()
def test_nested_constant_field_recompiles_per_frozen_carrier_instance() -> None:
    """Check that calls with different nested constant values use the corresponding constants in compiled code."""

    @dataclass(frozen=True)
    class Inner:
        n: object

    @dataclass(frozen=True)
    class Outer:
        child: Inner
        scale: int

    @qd.kernel
    def k(o: Outer, out: qd.types.NDArray[qd.i32, 1]):
        v = qd.static(o.child.n)
        for i in out:
            out[i] = v * o.scale

    out = qd.ndarray(qd.i32, shape=(2,))
    # Held in a list rather than passed as temporaries: the launch-context cache is keyed on the argument ids, and a
    # temporary carrier is freed straight after its launch, so the next one can be allocated at the same address and
    # collide with the previous entry. That is orthogonal to constant (it applies to any dataclass carrying a runtime
    # scalar), but it would make the ``scale`` assertion below flaky.
    configs = [Outer(child=Inner(n=3), scale=2), Outer(child=Inner(n=5), scale=2), Outer(child=Inner(n=5), scale=4)]

    k(configs[0], out)
    assert out[0] == 6
    k(configs[1], out)
    assert out[0] == 10, f"nested constant value change did not recompile: got {out[0]}, expected 10"
    # Changing the scalar constant scale must also select the corresponding compiled value.
    k(configs[2], out)
    assert out[0] == 20


@test_utils.test(arch=qd.cpu)
def test_constant_arguments_reuse_cache_keyed_by_argument_id_tuple(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that repeated calls with the same frozen dataclass containing a scalar constant reuse the argument-ID
    cache.
    """

    @dataclass(frozen=True)
    class Config:
        bias: int

    @qd.kernel
    def read(arg: qd.RuntimeTyped) -> qd.i32:
        return arg.bias

    config = Config(3)
    assert read(config) == 3
    monkeypatch.setattr(
        read._primal._mapper,
        "_build_arg_mem_spec_sigs",
        Mock(side_effect=AssertionError("Repeated frozen arguments must reuse the mapper entry")),
    )
    assert read(config) == 3


@test_utils.test()
def test_constant_custom_scalar_rejected_when_accessed() -> None:
    """Check that accessing a constant member containing a custom scalar subclass raises an error."""

    class Custom(int):
        pass

    @dataclass(frozen=True)
    class Config:
        count: object

    @qd.kernel
    def read(config: qd.RuntimeTyped) -> qd.i32:
        return config.count

    with pytest.raises(TypeError, match="Custom scalar subclasses"):
        read(Config(Custom(1)))


@test_utils.test()
def test_constant_string_values_produce_distinct_disk_cache_keys() -> None:
    """Check that equal strings share disk signatures and unequal strings have different disk signatures."""

    from quadrants.lang._fast_caching.args_hasher import build_dataclass_disk_spec_sig
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )

    @dataclass(frozen=True)
    class Cfg:
        name: object
        scale: int

    r_a, r_a2, r_b = [
        build_dataclass_disk_spec_sig((), config, cached_infer_dataclass_schema(config, "config"))
        for config in (Cfg(name="a", scale=1), Cfg(name="a", scale=1), Cfg(name="b", scale=1))
    ]
    assert isinstance(r_a, str), "a object field must not disable the offline fastcache"
    assert r_a == r_a2, "equal object values must produce equal offline keys"
    assert r_a != r_b, "distinct object values must produce distinct offline keys"


@test_utils.test(arch=qd.cpu)
def test_constant_descriptors_preserve_schema_identity_and_dtype() -> None:
    """Check that equal inferred dtypes reuse schemas and different widths retain distinct constant descriptors."""
    from quadrants.lang._runtime_typing.dataclass_schemas import (
        cached_infer_dataclass_schema,
    )
    from quadrants.lang._runtime_typing.types import CompileTimeConstant

    @dataclass(frozen=True)
    class Config:
        value: object

    narrow = cached_infer_dataclass_schema(Config(np.int32(3)), "config")
    same_type = cached_infer_dataclass_schema(Config(np.int32(4)), "config")
    wide = cached_infer_dataclass_schema(Config(np.int64(3)), "config")
    string = cached_infer_dataclass_schema(Config("hello"), "config")
    assert narrow is same_type
    assert narrow is not wide
    assert isinstance(narrow.fields["value"].type, CompileTimeConstant)
    assert narrow.fields["value"].type.dtype == qd.i32
    assert wide.fields["value"].type.dtype == qd.i64
    assert isinstance(string.fields["value"].type, CompileTimeConstant)
    assert string.fields["value"].type.dtype is None
