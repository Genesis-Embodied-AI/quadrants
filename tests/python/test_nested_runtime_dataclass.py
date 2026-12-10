from dataclasses import dataclass
from typing import Final

import pytest

import quadrants as qd

from tests.helpers import test_utils


@test_utils.test()
def test_nested_dataclass_tensor_replacement() -> None:
    """Check that a kernel reads the new values and dtype after replacing a Tensor member inside a nested dataclass."""

    @dataclass
    class State:
        value: str

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(qd.tensor(qd.i32, shape=1, backend=qd.Backend.NDARRAY))

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.f32:
        return data_oriented_obj.state.value[0]

    data_oriented_obj = DataOriented()
    data_oriented_obj.state.value[0] = 3
    assert read(data_oriented_obj) == 3
    data_oriented_obj.state.value = qd.tensor(qd.f32, shape=1, backend=qd.Backend.NDARRAY)
    data_oriented_obj.state.value[0] = 2.5
    assert read(data_oriented_obj) == 2.5


@pytest.mark.parametrize("alias_stored_member", [False, True])
@test_utils.test()
def test_nested_dataclass_property_is_rejected(alias_stored_member: bool) -> None:
    """Check that a property returning a dataclass is rejected even when it returns an instance also stored in an
    attribute.
    """

    @dataclass
    class State:
        value: int = 3

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.stored = State()

        @property
        def state(self) -> State:
            return self.stored if alias_stored_member else State()

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.state.value

    with pytest.raises(Exception, match=r"DataOriented\.state.*not discovered"):
        read(DataOriented())


@test_utils.test()
def test_unused_data_oriented_property_is_not_evaluated() -> None:
    """Check that a kernel call does not evaluate an unused property on its data-oriented argument."""

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.value = 3

        @property
        def state(self) -> object:
            raise AssertionError("Unused getter executed")

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.value

    assert read(DataOriented()) == 3


@test_utils.test()
def test_dataclass_discovery_guard_allows_nested_dataclass_fields() -> None:
    """A kernel can read and observe scalar updates through nested dataclasses in a data-oriented argument."""

    @dataclass
    class Leaf:
        value: int

    @dataclass
    class Middle:
        child: Leaf

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.middle = Middle(Leaf(3))

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.i32:
        return data_oriented_obj.middle.child.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 3
    data_oriented_obj.middle.child.value = 7
    assert read(data_oriented_obj) == 7


@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("via_func", [False, True])
@test_utils.test()
def test_dataclass_rejects_used_data_oriented_member_with_fastcache(frozen: bool, via_func: bool) -> None:
    """Check that accessing a data-oriented dataclass member raises before fastcache lookup, directly or via qd.func."""

    @dataclass(frozen=True)
    class Config:
        enabled: Final[bool]

    @qd.data_oriented
    class DataOriented:
        def __init__(self, enabled: bool) -> None:
            self.config = Config(enabled)

    @dataclass(frozen=frozen)
    class Envelope:
        data_oriented_obj: object
        count: int = 3

    @qd.func
    def get_value(arg: qd.RuntimeTyped) -> qd.i32:
        return 100 if qd.static(arg.data_oriented_obj.config.enabled) else 200

    @qd.kernel(fastcache=True)
    def read(arg: qd.RuntimeTyped, use_func: qd.Template) -> qd.i32:
        if qd.static(use_func):
            return get_value(arg)
        else:
            return 100 if qd.static(arg.data_oriented_obj.config.enabled) else 200

    for enabled in (True, False):
        arg = Envelope(DataOriented(enabled))
        with pytest.raises(Exception, match="Data-oriented objects inside Python dataclass"):
            read(arg, via_func)
        assert read._primal._current_launch.fast_checksum is None


@pytest.mark.parametrize("container_kind", ["dataclass", "data_oriented"])
@pytest.mark.parametrize("already_bound", [False, True])
@test_utils.test(arch=qd.cpu)
def test_python_call_returning_container_is_rejected(container_kind: str, already_bound: bool) -> None:
    """Reject Python function calls inside kernels that return dataclass or data-oriented instances."""

    @dataclass
    class State:
        value: int

    @qd.data_oriented
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(3)

    result = State(3) if container_kind == "dataclass" else DataOriented()

    def get_container() -> object:
        """Return the container independently of the kernel argument."""
        return result

    annotation = qd.i32 if container_kind == "dataclass" else qd.Template

    @qd.kernel
    def read(arg: annotation) -> qd.i32:
        get_container()
        return 0

    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="Calls returning Python dataclass or data-oriented"):
        read(result if already_bound else 0)


@test_utils.test()
def test_nested_dataclass_final_container_replacement_rejected() -> None:
    """Check that a reference to a Final-bearing dataclass is frozen after first use."""

    @dataclass(frozen=True)
    class State:
        bias: Final[str]
        value: str

    @qd.data_oriented
    class Owner:
        def __init__(self) -> None:
            self.state = State(2, 3)

    @qd.kernel
    def read(owner: qd.Template) -> qd.i32:
        return qd.static(owner.state.bias) + owner.state.value

    owner = Owner()
    assert read(owner) == 5
    with pytest.raises(Exception, match="frozen after first kernel use"):
        owner.state = State(7, 4)


@pytest.mark.parametrize("template_primitives", [True, False])
@test_utils.test()
def test_dataclass_added_after_discovery_is_rejected(template_primitives: bool) -> None:
    """Compiling a new kernel must not silently bake a dataclass absent from cached discovery paths."""

    @dataclass
    class State:
        value: int = 3

    @qd.data_oriented(template_primitives=template_primitives)
    class Owner:
        def __init__(self) -> None:
            self.value = 1

    @qd.kernel
    def initial(owner: qd.Template) -> qd.i32:
        return owner.value

    @qd.kernel
    def read(owner: qd.Template) -> qd.i32:
        return owner.added.value

    owner = Owner()
    assert initial(owner) == 1
    with pytest.raises(Exception, match=r"Cannot add container reference Owner\.added"):
        owner.added = State()
