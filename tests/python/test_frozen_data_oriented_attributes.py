import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("in_func", [False, True])
@test_utils.test(arch=qd.cpu)
def test_only_used_data_oriented_attributes_are_frozen(in_func: bool) -> None:
    """Check that used scalars, arrays and their parent references cannot be replaced, while unused attributes can."""

    @qd.data_oriented
    class Config:
        def __init__(self) -> None:
            self.count = 3
            self.unused = 4
            self.array = qd.ndarray(qd.i32, shape=1)

    @qd.data_oriented
    class Simulation:
        def __init__(self) -> None:
            self.config = Config()
            self.unused = Config()

    @qd.func
    def get_count(config: qd.Template) -> qd.i32:
        return config.count + config.array[0]

    @qd.kernel
    def read(sim: qd.Template) -> qd.i32:
        if qd.static(in_func):
            return get_count(sim.config)
        return sim.config.count + sim.config.array[0]

    sim = Simulation()
    sim.config.array[0] = 2
    assert read(sim) == 5
    for parent, name in ((sim, "config"), (sim.config, "count"), (sim.config, "array")):
        with pytest.raises(qd.QuadrantsFrozenAttributeError, match=f"{name} is frozen"):
            setattr(parent, name, None)
        with pytest.raises(qd.QuadrantsFrozenAttributeError, match=f"{name} is frozen"):
            delattr(parent, name)
    sim.config.unused = 9
    sim.unused = Config()
    sim.unused.count = 12
    sim.config.array[0] = 7
    assert read(sim) == 10


@test_utils.test(arch=qd.cpu)
def test_static_unused_attributes_remain_writable_and_reset_unfreezes_used_attributes() -> None:
    """Check that untaken static branches leave attributes writable and reset permits reconfiguring used attributes."""

    @qd.data_oriented
    class Config:
        def __init__(self) -> None:
            self.enabled = False
            self.count = 3

    @qd.kernel
    def read(config: qd.Template) -> qd.i32:
        if qd.static(config.enabled):
            return config.count
        return 0

    config = Config()
    assert read(config) == 0
    config.count = 8
    with pytest.raises(qd.QuadrantsFrozenAttributeError, match="enabled is frozen"):
        config.enabled = True
    qd.reset()
    config.enabled = True
    qd.init(arch=qd.cpu)
    assert read(config) == 8
    with pytest.raises(qd.QuadrantsFrozenAttributeError, match="count is frozen"):
        config.count = 9


@test_utils.test(arch=qd.cpu)
def test_attribute_guards_preserve_inherited_custom_setters() -> None:
    """Check that unused attributes still use their custom setters after kernel-used attributes are frozen,
    including setters inherited from a base class.
    """

    @qd.data_oriented
    class Base:
        def __setattr__(self, name: str, value: int) -> None:
            super().__setattr__(name, value + 1)

    @qd.data_oriented
    class Child(Base):
        def __setattr__(self, name: str, value: int) -> None:
            super().__setattr__(name, value + 1)

    @qd.kernel
    def read(config: qd.Template) -> qd.i32:
        return config.used

    base, child = Base(), Child()
    base.used = 1
    child.used = 1
    assert read(base) == 2
    assert read(child) == 3
    child.unused = 4
    assert child.unused == 6
    with pytest.raises(qd.QuadrantsFrozenAttributeError, match="used is frozen"):
        child.used = 5
