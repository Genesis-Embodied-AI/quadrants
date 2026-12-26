import pytest

import quadrants as qd

from tests.helpers import test_utils


@qd.func
def some_sub_func(a: qd.Template, b: qd.Template) -> None:
    a[()] = b[()] + 2


@qd.kernel
def some_kernel(a: qd.Template, b: qd.Template) -> None:
    a[()] = b[()] + 2
    some_sub_func(a, b)


@test_utils.test()
def test_template_no_braces():
    """
    Check that qd.Template annotations work in kernels and funcs.
    """
    a = qd.field(int, shape=())
    b = qd.field(int, shape=())
    b[()] = 5
    some_kernel(a, b)
    assert a[()] == 5 + 2


@test_utils.test()
def test_pyfunc_template_scalars_in_static():
    """Check that a pyfunc called from a kernel can use boolean and integer qd.Template arguments in qd.static."""
    values = qd.field(qd.i32, shape=4)

    @qd.pyfunc
    def add(enabled: qd.Template, count: qd.Template):
        if qd.static(enabled):
            for i in qd.static(range(count)):
                values[i] += 1

    @qd.kernel
    def run(enabled: qd.Template, count: qd.Template):
        add(enabled, count)

    for enabled, count in [(True, 4), (False, 4), (True, 2), (False, 2), (True, 4)]:
        values.fill(0)
        run(enabled, count)
        assert values.to_numpy().tolist() == [int(enabled and i < count) for i in range(4)]


@pytest.mark.parametrize("decorate", [qd.func, qd.pyfunc], ids=["func", "pyfunc"])
@pytest.mark.parametrize("config", [[2, 3], (2, 3), {0: 2, 1: 3}], ids=["list", "tuple", "dict"])
@test_utils.test()
def test_template_compile_time_container(decorate, config):
    """Check that funcs and pyfuncs can use elements of a list, tuple, or dict passed as qd.Template in qd.static."""

    @decorate
    def total(items: qd.Template):
        result = 0
        for i in qd.static(range(items[0])):
            result += qd.static(items[1])
        return result

    @qd.kernel
    def run() -> qd.i32:
        return total(config)

    assert run() == 6


@pytest.mark.parametrize("decorate", [qd.func, qd.pyfunc], ids=["func", "pyfunc"])
@test_utils.test()
def test_template_callable(decorate):
    """Check that funcs and pyfuncs can call a function passed as a qd.Template argument."""

    @qd.func
    def increment(value):
        return value + 1

    @decorate
    def apply(operation: qd.Template, value: qd.i32):
        return operation(value)

    @qd.kernel
    def run(value: qd.i32) -> qd.i32:
        return apply(increment, value)

    assert run(41) == 42


@pytest.mark.parametrize("decorate", [qd.func, qd.pyfunc], ids=["func", "pyfunc"])
@test_utils.test()
def test_template_reference_mutation(decorate):
    """Check that changing a vector or struct passed as qd.Template changes the caller's value."""

    @decorate
    def update(vector: qd.Template, struct: qd.Template):
        vector[0] += 2
        struct.value += 3

    @qd.kernel
    def run() -> qd.i32:
        vector = qd.Vector([20, 30])
        struct = qd.Struct(value=40)
        update(vector, struct)
        return vector[0] + struct.value

    assert run() == 65


@pytest.mark.parametrize(
    ("kind", "fastcache"),
    [("plain", False), ("slotted", False), ("namespace", False), ("tuple", False), ("plain", True)],
)
@test_utils.test(arch=qd.cpu)
def test_plain_python_template_containers_are_rejected(kind: str, fastcache: bool) -> None:
    """Check that plain containers of scalars and ndarrays are rejected, including a container inside a Python tuple."""
    from types import SimpleNamespace

    class PlainContainer:
        def __init__(self, array: object) -> None:
            self.array = array
            self.bias = 3

    class SlottedContainer:
        __slots__ = ("array", "bias")

        def __init__(self, array: object) -> None:
            self.array = array
            self.bias = 3

    array = qd.ndarray(qd.i32, shape=1)
    if kind == "slotted":
        container = SlottedContainer(array)
    elif kind == "namespace":
        container = SimpleNamespace(array=array, bias=3)
    else:
        container = PlainContainer(array)
    if kind == "tuple":
        container = (container,)

    @qd.kernel(fastcache=fastcache)
    def read(container: qd.Template) -> qd.i32:
        if qd.static(kind == "tuple"):
            return container[0].array[0] + container[0].bias
        return container.array[0] + container.bias

    with pytest.raises(qd.QuadrantsRuntimeTypeError, match="unsupported template type.*qd.data_oriented"):
        read(container)
