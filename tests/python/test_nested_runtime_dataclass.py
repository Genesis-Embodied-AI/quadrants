from dataclasses import dataclass

import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("template_primitives, in_func", [(True, False), (False, False), (True, True)])
@test_utils.test()
def test_nested_dataclass_scalar_changes_are_runtime(template_primitives: bool, in_func: bool) -> None:
    """Check that scalar updates inside a data-oriented argument's dataclass take effect without recompilation unless
    their types change.
    """

    @dataclass
    class State:
        value: str

    @qd.data_oriented(template_primitives=template_primitives)
    class DataOriented:
        def __init__(self) -> None:
            self.state = State(3)

    @qd.func
    def get_value(state: qd.RuntimeTyped):
        return state.value

    @qd.kernel
    def read(data_oriented_obj: qd.Template) -> qd.f32:
        if qd.static(in_func):
            return get_value(data_oriented_obj.state)

        return data_oriented_obj.state.value

    data_oriented_obj = DataOriented()
    assert read(data_oriented_obj) == 3
    compiled = len(read._primal._materialized_kernels)
    data_oriented_obj.state.value = 8
    assert read(data_oriented_obj) == 8
    assert len(read._primal._materialized_kernels) == compiled
    data_oriented_obj.state.value = 2.5
    assert read(data_oriented_obj) == 2.5
    assert len(read._primal._materialized_kernels) == compiled + 1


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
