import dataclasses
import enum
import struct
import sys
import typing
from dataclasses import dataclass
from unittest.mock import Mock

import numpy as np
import pytest

import quadrants as qd
from quadrants.lang._kernel_types import SpecSigTarget

from tests.helpers import test_utils


def _publish_classes_for_disk_signatures(monkeypatch: pytest.MonkeyPatch, *classes: type) -> None:
    """Expose local test classes by module and qualified name, restoring module bindings after the test."""
    for cls in classes:
        cls.__qualname__ = cls.__name__
        monkeypatch.setattr(sys.modules[cls.__module__], cls.__name__, cls, raising=False)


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


@test_utils.test(raise_on_templated_floats=True)
def test_constant_float_policy_uses_arriving_value() -> None:
    """Reject a floating-point constant value under the float restriction even when annotated object."""

    @dataclasses.dataclass(frozen=True)
    class State:
        value: int

    @qd.kernel
    def run(state: qd.RuntimeTyped) -> qd.i32:
        return qd.static(int(state.value))

    assert run(State(3)) == 3
    with pytest.raises(ValueError, match="Floats not allowed"):
        run(State(1.5))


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
    # ``scale`` is an ordinary runtime field, so it must not add a specialisation.
    k(configs[2], out)
    assert out[0] == 20


@test_utils.test()
def test_reinit_with_float_restriction_rejects_previously_accepted_dataclass_argument() -> None:
    """Check that enabling raise_on_templated_floats rejects a previously accepted dataclass argument containing a
    constant float, and disabling it accepts the same argument again.
    """

    arch_name = qd.lang.impl.current_cfg().arch.name

    @dataclass(frozen=True)
    class Cfg:
        dt: object
        n: object

    def run(cfg):
        @qd.kernel
        def k(config: Cfg, out: qd.types.NDArray[qd.i32, 1]):
            v = qd.static(config.n)
            for i in out:
                out[i] = v

        k(cfg, qd.ndarray(qd.i32, shape=(2,)))

    cfg = Cfg(dt=0.5, n=3)

    # Cache the permissive signature before checking the same object under strict settings.
    qd.init(arch=getattr(qd, arch_name))
    run(cfg)
    assert hasattr(cfg, "_qd_mem_spec_sig")

    # Re-initialise with the option ON and reuse the SAME instance: the recompute must re-run the guard.
    qd.init(arch=getattr(qd, arch_name), raise_on_templated_floats=True)
    with pytest.raises(ValueError, match="Floats not allowed as templated types"):
        run(cfg)

    # Turning the option back off serves the still-valid cached key again (the key value was never setting-dependent).
    qd.init(arch=getattr(qd, arch_name))
    run(cfg)


@pytest.mark.parametrize("spec_sig_target", [SpecSigTarget.MEMORY, SpecSigTarget.DISK], ids=["memory", "disk"])
@pytest.mark.parametrize(
    "first, second, expect_equal",
    [
        pytest.param(0.0, -0.0, False, id="signed-zero"),
        pytest.param(float("nan"), -float("nan"), False, id="nan-sign"),
        pytest.param(
            float("nan"), struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000ABC))[0], False, id="nan-payload"
        ),
        pytest.param(
            -float("nan"),
            struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000ABC))[0],
            False,
            id="nan-sign-and-payload",
        ),
        pytest.param(1.0, struct.unpack("<Q", struct.pack("<d", 1.0))[0], False, id="float-versus-integer-bits"),
        pytest.param(True, 1, False, id="bool-versus-int"),
        pytest.param(7, "7", False, id="int-versus-string"),
        pytest.param(1.5, 1.5, True, id="same-float"),
        pytest.param(7, 7, True, id="same-int"),
        pytest.param("abc", "abc", True, id="same-string"),
        pytest.param(True, True, True, id="same-bool"),
    ],
)
def test_constant_scalar_signatures(
    first: object, second: object, expect_equal: bool, spec_sig_target: SpecSigTarget
) -> None:
    """Check that memory and disk signatures distinguish scalar types and float bits and match for equal constants."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    first_signature = get_constant_value_spec_sig(first, spec_sig_target=spec_sig_target)
    second_signature = get_constant_value_spec_sig(second, spec_sig_target=spec_sig_target)
    assert (first_signature == second_signature) == expect_equal


@pytest.mark.parametrize(
    "first_name, second_name, expect_equal",
    [
        pytest.param("mode_a", "integer", False, id="enum-versus-int"),
        pytest.param("mode_a", "mode_b", False, id="different-enum-classes"),
        pytest.param("mode_a", "mode_a", True, id="same-enum-member"),
        pytest.param("read_write", "read_execute", False, id="different-flag-composites"),
        pytest.param("read_write", "read_write", True, id="same-flag-composite"),
    ],
)
def test_constant_enum_disk_signatures(
    first_name: str, second_name: str, expect_equal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that enum disk signatures distinguish classes, bare integers and flag values, and remain repeatable."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class ModeA(enum.IntEnum):
        X = 0

    _publish_classes_for_disk_signatures(monkeypatch, ModeA)

    class ModeB(enum.IntEnum):
        Y = 0

    _publish_classes_for_disk_signatures(monkeypatch, ModeB)

    class Perm(enum.IntFlag):
        R = 1
        W = 2
        X = 4

    _publish_classes_for_disk_signatures(monkeypatch, Perm)

    values = {
        "mode_a": ModeA.X,
        "mode_b": ModeB.Y,
        "integer": 0,
        "read_write": Perm.R | Perm.W,
        "read_execute": Perm.R | Perm.X,
    }
    first_signature = get_constant_value_spec_sig(values[first_name], spec_sig_target=SpecSigTarget.DISK)
    second_signature = get_constant_value_spec_sig(values[second_name], spec_sig_target=SpecSigTarget.DISK)
    assert (first_signature == second_signature) == expect_equal


def test_constant_flag_inversion_preserves_disk_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    """Check that IntFlag's cached inversion does not change a member's disk signature or make it unsupported."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class Perm(enum.IntFlag):
        R = 1
        W = 2
        X = 4

    _publish_classes_for_disk_signatures(monkeypatch, Perm)

    signature = get_constant_value_spec_sig(Perm.R, spec_sig_target=SpecSigTarget.DISK)
    _ = ~Perm.R
    assert get_constant_value_spec_sig(Perm.R, spec_sig_target=SpecSigTarget.DISK) == signature


@pytest.mark.parametrize("storage", ["attributes", "slots", "dunder_attribute"])
def test_constant_rejects_enum_member_state(storage: str) -> None:
    """Check that enum members with user state are rejected, including slotted and dunder-named attributes."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class StatefulMode(enum.Enum):
        A = (1, "m")

        def __init__(self, code: int, unit: str) -> None:
            self.code = code
            self.unit = unit

    class SlottedMode(enum.Enum):
        __slots__ = ("unit",)
        A = 1

        def __init__(self, value: int) -> None:
            self.unit = "m"

    class DunderStateMode(enum.Enum):
        A = 1

        def __init__(self, value: int) -> None:
            self.__unit__ = "m"

    members = {"attributes": StatefulMode.A, "slots": SlottedMode.A, "dunder_attribute": DunderStateMode.A}
    with pytest.raises(TypeError, match="user-defined per-member state"):
        get_constant_value_spec_sig(members[storage], spec_sig_target=SpecSigTarget.DISK)


@pytest.mark.parametrize("behavior", ["property", "operator", "mixin", "sunder_hook"])
def test_constant_rejects_enum_class_behavior(behavior: str) -> None:
    """Check that enum properties, operator overrides, inherited behavior and user-defined sunder hooks are rejected."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class LabeledMode(enum.IntEnum):
        A = 1

        @property
        def label(self) -> str:
            return "x"

    class EqEnum(enum.IntEnum):
        A = 1

        def __eq__(self, other: object) -> bool:
            return True

        def __hash__(self) -> int:
            return 0

    class Labels:
        label = "x"

    class MixinMode(Labels, enum.Enum):
        A = 1
        B = 2

    class MissingHook(enum.Enum):
        A = 1
        B = 2

        @classmethod
        def _missing_(cls, value: object) -> "MissingHook":
            return cls.A

    members = {"property": LabeledMode.A, "operator": EqEnum.A, "mixin": MixinMode.A, "sunder_hook": MissingHook.A}
    with pytest.raises(TypeError, match="observable class-level behavior"):
        get_constant_value_spec_sig(members[behavior], spec_sig_target=SpecSigTarget.DISK)


@pytest.mark.parametrize(
    "enum_type, first_value, second_value",
    [
        pytest.param(enum.IntEnum, 1, 2, id="different-integer-values"),
        pytest.param(enum.Enum, True, 1, id="equal-values-with-different-types"),
        pytest.param(enum.Enum, 1, 1, id="same-value-in-distinct-classes"),
    ],
)
def test_local_enum_classes_cannot_produce_disk_signatures(
    enum_type: type[enum.Enum], first_value: object, second_value: object
) -> None:
    """Check that local enum classes cannot produce disk specialization signatures."""
    from quadrants.lang._constants.class_identity import UncacheableConstantValueError
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    def create_enum(value: object) -> type[enum.Enum]:
        class Local(enum_type):
            A = value

        return Local

    first, second = create_enum(first_value), create_enum(second_value)
    assert first.__qualname__ == second.__qualname__
    for member in (first.A, second.A):
        with pytest.raises(UncacheableConstantValueError, match="cannot use fastcache"):
            get_constant_value_spec_sig(member, spec_sig_target=SpecSigTarget.DISK)


@test_utils.test()
def test_get_constant_value_mem_spec_sig_preserves_class_identity_across_module_rebind() -> None:
    """Check that redefining an equivalent importable enum changes its memory signature but preserves its disk
    signature.
    """
    import sys
    import types

    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    mod_name = "qd_reload_identity_probe"
    mod = types.ModuleType(mod_name)
    sys.modules[mod_name] = mod
    try:
        # Bind a class so it is uniquely resolvable via ``module``/``qualname`` (offline id component is None).
        old = enum.IntEnum("Foo", {"VALUE": 1}, module=mod_name, qualname="Foo")
        mod.Foo = old
        old_offline = get_constant_value_spec_sig(old(1), spec_sig_target=SpecSigTarget.DISK)
        old_live = get_constant_value_spec_sig(old(1), spec_sig_target=SpecSigTarget.MEMORY)

        # "Reload": rebind the same name to a fresh, equally resolvable class object.
        new = enum.IntEnum("Foo", {"VALUE": 1}, module=mod_name, qualname="Foo")
        mod.Foo = new
        new_offline = get_constant_value_spec_sig(new(1), spec_sig_target=SpecSigTarget.DISK)
        new_live = get_constant_value_spec_sig(new(1), spec_sig_target=SpecSigTarget.MEMORY)

        assert old is not new
        # Offline: both resolvable while bound, so both carry a None id component and collide. That is the safe,
        # process-stable strategy - it only fails to distinguish a (rare) reload, and never causes a wrong reuse.
        assert old_offline == new_offline
        # In-process: ``id(cls)`` keeps the two distinct classes apart.
        assert old_live != new_live
        # Same class -> stable in-process key across launches, so legitimate kernel reuse is preserved.
        assert get_constant_value_spec_sig(old(1), spec_sig_target=SpecSigTarget.MEMORY) == old_live
    finally:
        del sys.modules[mod_name]


@test_utils.test()
def test_constant_enum_rejects_observable_metaclass_state() -> None:
    """Check that a constant enum value is rejected when its metaclass adds custom state or behavior."""
    import enum as en

    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class LabeledMeta(en.EnumMeta):
        label = "x"  # observable via ``Mode.label`` / ``cfg.mode.__class__.label``, absent from the key

    class Mode(en.Enum, metaclass=LabeledMeta):
        A = 1
        B = 2

    with pytest.raises(TypeError, match="observable class-level behavior"):
        get_constant_value_spec_sig(Mode.A, spec_sig_target=SpecSigTarget.MEMORY)

    class Plain(en.Enum):  # metaclass is the framework ``EnumMeta`` -> not inspected -> accepted
        A = 1
        B = 2

    get_constant_value_spec_sig(Plain.A, spec_sig_target=SpecSigTarget.MEMORY)  # does not raise

    class Weekday(en.IntEnum):  # IntEnum still uses the framework metaclass -> accepted
        MON = 0

    get_constant_value_spec_sig(Weekday.MON, spec_sig_target=SpecSigTarget.MEMORY)  # does not raise


def test_constant_enum_accepts_declared_alias() -> None:
    """Check that a declared enum alias is accepted as a constant value and shares its member's memory signature."""
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    class Mode(enum.Enum):
        A = 1
        ALIAS = 1

    assert get_constant_value_spec_sig(Mode.ALIAS, spec_sig_target=SpecSigTarget.MEMORY) == get_constant_value_spec_sig(
        Mode.A, spec_sig_target=SpecSigTarget.MEMORY
    )


@pytest.mark.parametrize("location", ["direct", "dataclass", "data_oriented"])
@test_utils.test(arch=qd.cpu, raise_on_templated_floats=True)
def test_constant_arguments_reuse_cache_keyed_by_argument_id_tuple(
    location: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Check that constant-bearing arguments reuse their argument-ID cache entry and retain live array contents.

    New frozen instances with different constant values still select different compiled kernels. Repeated calls also
    reuse the mapper cache with strict floating-point checks enabled.
    """

    @dataclass(frozen=True)
    class Config:
        bias: int
        values: object

    @dataclass(frozen=True)
    class Parent:
        config: Config

    @qd.data_oriented
    class Container:
        def __init__(self, config: Config) -> None:
            self.config = config

    @qd.kernel
    def read(arg: qd.Template if location == "data_oriented" else qd.RuntimeTyped) -> qd.i32:
        if qd.static(location == "direct"):
            return arg.bias + arg.values[0]
        else:
            return arg.config.bias + arg.config.values[0]

    values = qd.ndarray(qd.i32, 1)
    arguments = []
    for bias in (3, 7):
        config = Config(bias, values)
        arguments.append(
            config if location == "direct" else Parent(config) if location == "dataclass" else Container(config)
        )
    for arg, bias in zip(arguments, (3, 7)):
        values[0] = 1
        assert read(arg) == bias + 1
        mapper = read._primal._mapper
        assert mapper._mapping_cache
        with monkeypatch.context() as patch:
            patch.setattr(
                mapper,
                "_build_argument_mem_spec_sigs",
                Mock(side_effect=AssertionError("Repeated frozen arguments must reuse the mapper entry")),
            )
            values[0] = 9
            assert read(arg) == bias + 9
    assert len(read._primal._materialized_kernels) == 2


@pytest.mark.parametrize("nested", [False, True])
@test_utils.test(arch=qd.cpu)
def test_strict_float_check_bypasses_cached_constant_signature(nested: bool) -> None:
    """Check that strict mode rejects constant floats even after a permissive call caches the same arguments."""
    from quadrants.lang._kernel_specialization_mapper import KernelSpecializationMapper
    from quadrants.lang.kernel_arguments import ArgMetadata

    @dataclass(frozen=True)
    class Config:
        value: float

    @dataclass(frozen=True)
    class Parent:
        config: Config

    config = Config(0.5)
    arg = Parent(config) if nested else config
    mapper = KernelSpecializationMapper([ArgMetadata(type(arg), "arg")], [])
    mapper.build_kernel_mem_spec_sig(False, (arg,))
    assert mapper._mapping_cache
    with pytest.raises(ValueError, match="Floats not allowed as templated types"):
        mapper.build_kernel_mem_spec_sig(True, (arg,))


@pytest.mark.parametrize(
    "value_type, use_subclass, error_message",
    [
        pytest.param(base, True, "Custom scalar subclasses", id=f"custom-{base.__module__}.{base.__name__}")
        for base in (int, float, str, np.int64, np.float64, np.str_)
    ]
    + [
        pytest.param(list, False, "not a supported compile-time constant", id="list"),
        pytest.param(object, False, "not a supported compile-time constant", id="application-object"),
    ],
)
@pytest.mark.parametrize("spec_sig_target", [SpecSigTarget.DISK, SpecSigTarget.MEMORY])
@pytest.mark.parametrize("in_enum", [False, True], ids=["direct", "enum-value"])
def test_constant_rejects_unsupported_values(
    value_type: type, use_subclass: bool, error_message: str, spec_sig_target: SpecSigTarget, in_enum: bool
) -> None:
    """Check that custom scalar subclasses, lists and application objects cannot produce memory or disk constant-value
    signatures, either directly or as enum values.
    """
    from quadrants.lang._constants.constant_values import get_constant_value_spec_sig

    if use_subclass:

        class Custom(value_type):
            pass

        value = Custom(1)
    elif value_type is object:

        class ApplicationObject:
            pass

        value = ApplicationObject()
    else:
        value = value_type()

    if in_enum:

        class Mode(enum.Enum):
            VALUE = value

        value = Mode.VALUE

    with pytest.raises(TypeError, match=error_message):
        get_constant_value_spec_sig(value, spec_sig_target=spec_sig_target)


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
        build_dataclass_disk_spec_sig(False, (), config, cached_infer_dataclass_schema(config, "config"))
        for config in (Cfg(name="a", scale=1), Cfg(name="a", scale=1), Cfg(name="b", scale=1))
    ]
    assert isinstance(r_a, str), "a object field must not disable the offline fastcache"
    assert r_a == r_a2, "equal object values must produce equal offline keys"
    assert r_a != r_b, "distinct object values must produce distinct offline keys"
