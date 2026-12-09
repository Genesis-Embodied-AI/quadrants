import enum
import math

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test()
def test_pure_validation_data_oriented_as_param():
    # When the data oriented arrives into the kernel as a parameter,
    # to the kernel, that's ok
    @qd.data_oriented
    class MyDataOriented:
        def __init__(self) -> None:
            self.b = qd.field(qd.i32, (10,))

    @qd.pure
    @qd.kernel
    def k1(my_data_oriented: qd.Template) -> None:
        my_data_oriented.b[0] = 5

    my_do = MyDataOriented()
    k1(my_do)


@test_utils.test()
def test_pure_validation_enum():
    class MyEnum(enum.IntEnum):
        foo = 1
        bar = 2

    @qd.kernel(pure=True)
    def k1() -> qd.i32:
        return MyEnum.bar

    v = k1()
    assert v == 2


@test_utils.test()
def test_pure_validation_builtin_values_inf():
    class MyEnum(enum.IntEnum):
        foo = 1
        bar = 2

    @qd.kernel(pure=True)
    def k1() -> qd.f32:
        return qd.math.inf

    v = k1()
    assert v > 1e8


@test_utils.test()
def test_pure_validation_builtin_values_qd_pi():
    class MyEnum(enum.IntEnum):
        foo = 1
        bar = 2

    @qd.kernel(pure=True)
    def k1() -> qd.f32:
        return qd.math.pi

    v = k1()
    assert int(k1() * 100) == 314


@test_utils.test()
def test_pure_validation_builtin_values_np_pi():
    class MyEnum(enum.IntEnum):
        foo = 1
        bar = 2

    @qd.kernel(pure=True)
    def k1() -> qd.f32:
        return np.pi

    v = k1()
    assert int(k1() * 100) == 314


@test_utils.test()
def test_pure_validation_builtin_values_math_pi():
    class MyEnum(enum.IntEnum):
        foo = 1
        bar = 2

    @qd.kernel(pure=True)
    def k1() -> qd.f32:
        return math.pi

    assert int(k1() * 100) == 314


@test_utils.test()
def test_pure_validation_actual_violation_warning():
    assert qd.lang is not None
    arch = qd.lang.impl.current_cfg().arch
    qd.init(arch=arch, offline_cache=False)

    SOME_GLOBAL = 5

    @qd.kernel(pure=True)
    def k1() -> qd.f32:
        return SOME_GLOBAL

    with pytest.warns(UserWarning, match=r"\[PURE\.VIOLATION\]"):
        assert k1() == 5

    class Foo:
        def __init__(self) -> None:
            self.BAR = 23

    foo = Foo()

    @qd.kernel(pure=True)
    def k2() -> qd.f32:
        return foo.BAR

    with pytest.warns(UserWarning, match=r"\[PURE\.VIOLATION\]"):
        assert k2() == 23


@test_utils.test()
def test_pure_validation_quadrants_module_attribute_allowed():
    """Accessing a float constant from the quadrants package should not trigger a purity violation."""

    @qd.kernel(fastcache=True)
    def k1() -> qd.f32:
        return qd.math.pi

    assert int(k1() * 100) == 314


@test_utils.test()
def test_pure_validation_non_quadrants_attribute_warns():
    """Accessing an int attribute on a non-quadrants object should still warn/error."""
    assert qd.lang is not None
    arch = qd.lang.impl.current_cfg().arch
    qd.init(arch=arch, offline_cache=False)

    class Config:
        SIZE = 32

    cfg = Config()

    @qd.kernel(fastcache=True)
    def k1() -> qd.i32:
        return cfg.SIZE

    with pytest.warns(UserWarning, match=r"\[PURE\.VIOLATION\]"):
        assert k1() == 32


# Restricted to a single (CPU) arch on purpose: the purity check is a Python-side AST analysis and is entirely
# arch-independent, and running it across multiple archs in one worker lets a fastcache hit from one arch suppress the
# warning on the next, which makes ``pytest.warns`` flaky.
@test_utils.test(arch=qd.cpu)
def test_pure_validation_static_scope_warns():
    # Transition period: a captured global accessed inside a ``qd.static`` scope of a pure kernel only warns instead of
    # raising, to give downstream code time to migrate such constants to kernel parameters.
    assert qd.lang is not None
    arch = qd.lang.impl.current_cfg().arch
    qd.init(arch=arch, offline_cache=False)

    use_alias = True

    @qd.kernel(pure=True)
    def k1() -> qd.i32:
        ret = 0
        if qd.static(use_alias):
            ret = 1
        return ret

    with pytest.warns(UserWarning, match=r"\[PURE\.VIOLATION\]"):
        assert k1() == 1

    class Cfg:
        def __init__(self) -> None:
            self.flag = True

    cfg = Cfg()

    @qd.kernel(pure=True)
    def k2() -> qd.i32:
        ret = 0
        if qd.static(cfg.flag):
            ret = 1
        return ret

    with pytest.warns(UserWarning, match=r"\[PURE\.VIOLATION\]"):
        assert k2() == 1
