import dataclasses
import inspect
from collections.abc import Callable
from typing import Generic, Protocol

import numpy as np
import pytest
from typing_extensions import TypeVarTuple, Unpack

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("generic_syntax", ["pep695", "typing_extensions"])
@test_utils.test()
def test_runtime_handler_tuple_example(generic_syntax):
    @dataclasses.dataclass(frozen=True)
    class GridState:
        vel: qd.Tensor

    @dataclasses.dataclass(frozen=True)
    class CouplingData:
        vel_delta: qd.Tensor

    @dataclasses.dataclass(frozen=True)
    class CPICData:
        is_cell_separated: qd.Tensor
        cells_link_idx: qd.Tensor

    @dataclasses.dataclass(frozen=True)
    class RigidState:
        links_vel: qd.Tensor

    class Handler(Protocol):
        def __call__(self, i_c: int, vel: float) -> float: ...

    @qd.data_oriented
    class Bound[*Ts]:
        def __init__(self, func: Callable[[int, float, *Ts], float], *data: *Ts) -> None:
            self.func = func
            self.data = data

        @qd.func
        def __call__(self, i_c: int, vel: float) -> float:
            return self.func(i_c, vel, *self.data)

    Ts = TypeVarTuple("Ts")

    @qd.data_oriented
    class GenericHandler(Generic[Unpack[Ts]]):
        def __init__(self, func: Callable[[int, float, Unpack[Ts]], float], *data: Unpack[Ts]) -> None:
            self.func = func
            self.data = data

        @qd.func
        def __call__(self, i_c: int, vel: float) -> float:
            return self.func(i_c, vel, *self.data)

    handler_type = GenericHandler if generic_syntax == "typing_extensions" else Bound

    @qd.func
    def func_add_coupling_vel(i_c: int, vel: float, coupling_data: CouplingData) -> float:
        return vel + coupling_data.vel_delta[i_c]

    @qd.func
    def func_replace_cpic_vel(i_c: int, vel: float, cpic_data: CPICData, rigid_state: RigidState) -> float:
        i_l = cpic_data.cells_link_idx[i_c]
        return rigid_state.links_vel[i_l] if cpic_data.is_cell_separated[i_c] else vel

    @qd.kernel
    def kernel_g2p(grid_state: GridState, vel_particles: qd.Tensor, handlers: tuple[Handler, ...]) -> None:
        for i_c in range(vel_particles.shape[0]):
            vel = grid_state.vel[i_c]
            for handler in handlers:
                vel = handler(i_c, vel)
            vel_particles[i_c] = vel

    def tensor(values, dtype):
        result = qd.tensor(dtype, shape=len(values), backend=qd.Backend.NDARRAY)
        result.from_numpy(np.asarray(values, dtype=np.float32 if dtype == qd.f32 else np.int32))
        return result

    grid_state = GridState(tensor([1.0] * 4, qd.f32))
    coupling_data = CouplingData(tensor([0.5] * 4, qd.f32))
    cpic_data = CPICData(tensor([False, True, False, True], qd.i32), tensor([0, 0, 1, 1], qd.i32))
    rigid_state = RigidState(tensor([-2.0, -3.0], qd.f32))
    vel_particles = tensor([0.0] * 4, qd.f32)
    handlers: tuple[Handler, ...] = (
        handler_type(func_add_coupling_vel, coupling_data),
        handler_type(func_replace_cpic_vel, cpic_data, rigid_state),
    )
    kernel_g2p(grid_state, vel_particles, handlers)
    np.testing.assert_array_equal(vel_particles.to_numpy(), [1.5, -2.0, 1.5, -3.0])


@test_utils.test()
def test_runtime_handler_tuple_mutation_and_specialization():
    @dataclasses.dataclass
    class Data:
        values: str
        scale: str
        unused: object

    @qd.data_oriented
    class Bound:
        def __init__(self, func, data):
            self.func = func
            self.data = (data,)

        @qd.func
        def __call__(self, i, value):
            return self.func(i, value, *self.data)

    @qd.func
    def add(i, value, data: qd.RuntimeTyped):
        return value + data.values[i] * data.scale

    @qd.func
    def multiply(i, value, data: qd.RuntimeTyped):
        return value * data.values[i] * data.scale

    # The actual tuple overrides this unrelated annotation.
    @qd.kernel(fastcache=True)
    def run(handlers: qd.f32, output: qd.Tensor):
        value = 1.0
        for handler in handlers:
            value = handler(0, value)
        output[0] = value

    def array(value, dtype=qd.f32):
        result = qd.ndarray(dtype, shape=1)
        result[0] = value
        return result

    output = array(0)
    data = Data(array(2), 1.0, array(100))
    handler = Bound(add, data)
    handlers = (handler,)
    run(handlers, output)
    assert output[0] == 3
    count = len(run._primal._materialized_kernels)
    data.scale = 2.0
    run(handlers, output)
    assert output[0] == 5
    assert len(run._primal._materialized_kernels) == count
    data.values = array(3)
    run(handlers, output)
    assert output[0] == 7
    assert len(run._primal._materialized_kernels) == count
    handler.data = (Data(array(4), 3.0, array(999)),)
    run(handlers, output)
    assert output[0] == 13
    assert len(run._primal._materialized_kernels) == count
    run((Bound(add, Data(array(5), 2.0, array(0))),), output)
    assert output[0] == 11
    assert len(run._primal._materialized_kernels) == count
    handler.func = multiply
    run(handlers, output)
    assert output[0] == 12
    assert len(run._primal._materialized_kernels) == count + 1
    handler.data[0].values = array(7, qd.i32)
    run(handlers, output)
    assert output[0] == 21
    assert len(run._primal._materialized_kernels) == count + 2
    run((), output)
    assert output[0] == 1
    assert run._primal._current_launch.fast_checksum is not None


@test_utils.test()
def test_runtime_handler_tuple_order_nested_and_aliases():
    @dataclasses.dataclass
    class Data:
        values: object

    @qd.data_oriented
    class Handler:
        def __init__(self, data, bias):
            self.data = (data,)
            self.bias = bias

        @qd.func
        def __call__(self, value):
            return value * self.data[0].values[0] + self.bias

    @qd.kernel
    def run(groups: tuple, output: qd.Tensor):
        value = 1.0
        for handlers in groups:
            for handler in handlers:
                value = handler(value)
        output[0] = value

    def data(value):
        result = qd.ndarray(qd.f32, shape=1)
        result[0] = value
        return Data(result)

    output = qd.ndarray(qd.f32, shape=1)
    first = Handler(data(2), 1)
    second = Handler(data(3), 3)
    run(((first, second), ()), output)
    assert output[0] == 12
    run(((second, first),), output)
    assert output[0] == 13
    second.bias = 4
    run(((first, second),), output)
    assert output[0] == 13
    first = Handler(second.data[0], 1)
    run(((first, second),), output)
    assert output[0] == 16
    second = Handler(data(5), 4)
    run(((first, second),), output)
    assert output[0] == 24


@test_utils.test()
def test_runtime_handler_tuple_keyword_and_optional_capture():
    @dataclasses.dataclass
    class Data:
        value: object
        optional: object

    @qd.func
    def read(data: qd.RuntimeTyped):
        result = data.value
        if qd.static(data.optional is not None):
            result += data.optional[0]
        return result

    @qd.data_oriented
    class Handler:
        def __init__(self, data):
            self.data = data

        @qd.func
        def __call__(self):
            return read(data=self.data)

    @qd.kernel
    def run(handlers: qd.RuntimeTyped) -> qd.f32:
        result = 0.0
        for handler in handlers:
            result += handler()
        return result

    data = Data(2.5, None)
    handlers = (Handler(data),)
    assert run(handlers) == 2.5
    data.value = 3.5
    assert run(handlers) == 3.5
    data.optional = qd.ndarray(qd.f32, shape=1)
    data.optional[0] = 4
    assert run(handlers) == 7.5
    data.optional = None
    data.value = 6
    assert run(handlers) == 6


@pytest.mark.parametrize("annotation", [object, int | str, tuple | None, "UnknownHandlerAnnotation"])
@test_utils.test()
def test_runtime_tuple_unrolling_and_calls(annotation: object) -> None:
    """Check that arriving tuples select their functions regardless of the declared parameter annotation."""

    @qd.func
    def add(value):
        return value + 1

    @qd.func
    def double(value):
        return value * 2

    @qd.kernel
    def run(handlers: annotation) -> qd.i32:
        value = 1
        for handler in handlers:
            value = handler(value)
        return value

    assert run((add, double)) == 4
    assert run((double, add)) == 3
    assert run(()) == 1

    @qd.kernel
    def sum_nested(values: tuple) -> qd.i32:
        result = 0
        for group in values:
            for value in group:
                if qd.static(value == 2):
                    continue
                result += value
        return result

    assert sum_nested(((1, 2), (), (3,))) == 4


@test_utils.test()
def test_runtime_handler_tuple_rejects_cycles_and_unsupported_captures():
    @qd.data_oriented
    class Handler:
        def __init__(self, data):
            self.data = data

        @qd.func
        def __call__(self):
            return 1

    @qd.kernel
    def run(handlers: tuple) -> qd.i32:
        result = 0
        for handler in handlers:
            result += handler()
        return result

    handler = Handler(None)
    handler.data = (handler,)
    with pytest.raises(Exception, match="contains a cycle"):
        run((handler,))
    handler.data = object()
    with pytest.raises(Exception, match="unsupported runtime type"):
        run((handler,))


@test_utils.test()
def test_runtime_handler_tuple_final_field_and_tensor_wrapper():
    from typing import Final

    @dataclasses.dataclass(frozen=True)
    class Data:
        values: object
        bias: Final[int]

    @qd.data_oriented
    class Handler:
        def __init__(self, data):
            self.data = data

        @qd.func
        def __call__(self):
            return self.data.values[0] + self.data.bias

    @qd.kernel(fastcache=True)
    def run(handlers: tuple) -> qd.f32:
        result = 0.0
        for handler in handlers:
            result += handler()
        return result

    field = qd.field(qd.f32, shape=1)
    field[0] = 2
    handler = Handler(Data(qd.wrap(field), 3))
    handlers = (handler,)
    assert run(handlers) == 5
    assert run._primal._current_launch.fast_checksum is None
    count = len(run._primal._materialized_kernels)
    field[0] = 4
    assert run(handlers) == 7
    assert len(run._primal._materialized_kernels) == count
    handlers = (Handler(Data(qd.wrap(field), 7)),)
    assert run(handlers) == 11
    assert len(run._primal._materialized_kernels) == count + 1
    array = qd.tensor(qd.f32, shape=1, backend=qd.Backend.NDARRAY)
    array[0] = 8
    handlers = (Handler(Data(array, 7)),)
    assert run(handlers) == 15
    assert run._primal._current_launch.fast_checksum is not None


@test_utils.test()
def test_runtime_handler_tuple_bound_method_and_tuple_expression():
    @qd.data_oriented
    class Handler:
        def __init__(self, array):
            self.array = array

        @qd.func
        def apply(self):
            return self.array[0]

    @qd.kernel
    def run(handlers: tuple) -> qd.f32:
        result = 0.0
        for handler in tuple(handlers):
            result += handler()
        return result

    array = qd.ndarray(qd.f32, shape=1)
    array[0] = 3
    handler = Handler(array)
    callbacks = (handler.apply,)
    assert run(callbacks) == 3
    replacement = qd.ndarray(qd.f32, shape=1)
    replacement[0] = 7
    handler.array = replacement
    assert run(callbacks) == 7


@test_utils.test(raise_on_templated_floats=True)
def test_runtime_handler_tuple_float_policy():
    from typing import Final

    @dataclasses.dataclass(frozen=True)
    class Data:
        bias: Final[float]

    @qd.kernel
    def run(values: tuple):
        for value in values:
            qd.static_print(value)

    with pytest.raises(ValueError, match="Floats not allowed"):
        run((Data(1.5),))


@test_utils.test()
def test_runtime_tuple_subclass_specializes():
    from collections import namedtuple

    Pair = namedtuple("Pair", "first second")

    @qd.kernel
    def run(values: tuple) -> qd.i32:
        result = 0
        if qd.static(isinstance(values, Pair)):
            result = 100
        for value in values:
            result += value
        return result

    assert run((1, 2)) == 3
    assert run(Pair(1, 2)) == 103
    assert run((1, 2)) == 3


@test_utils.test()
def test_unannotated_dataclass_and_tuple_arguments() -> None:
    """Check that unannotated dataclass and tuple arguments use arriving values while scalar arguments still fail."""

    @dataclasses.dataclass
    class State:
        value: int

    @qd.func
    def double(value: qd.i32) -> qd.i32:
        return value * 2

    @qd.kernel
    def run(state, handlers) -> qd.i32:
        value = state.value
        for handler in handlers:
            value = handler(value)
        return value

    state = State(3)
    assert run(state, (double,)) == 6
    state.value = 5
    assert run(state, ()) == 5
    assert run(state, (double,)) == 10
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(3, (double,))
    with pytest.raises(qd.QuadrantsSyntaxError, match="must be type annotated"):
        run(state, 3)


@pytest.mark.parametrize(
    "annotation", [inspect.Parameter.empty, qd.RuntimeTyped, tuple, tuple[object, ...], object, "UnknownHandlers"]
)
@test_utils.test()
def test_tuple_forwarded_to_func_ignores_annotation(annotation: object) -> None:
    """Check that inline tuple forwarding ignores annotations and reads current captured dataclass values."""

    @dataclasses.dataclass
    class State:
        value: int

    @qd.data_oriented
    class Handler:
        def __init__(self, state: State) -> None:
            self.state = state

        @qd.func
        def __call__(self) -> qd.i32:
            return self.state.value

    @qd.func
    def forward(handlers: annotation) -> qd.i32:
        result = 0
        for handler in handlers:
            result += handler()
        return result

    @qd.kernel
    def run(handlers) -> qd.i32:
        return forward(handlers=handlers)

    state = State(3)
    handlers = (Handler(state),)
    assert run(handlers) == 3
    state.value = 7
    assert run(handlers) == 7
    assert run(()) == 0
