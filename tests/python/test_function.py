import pytest

import quadrants as qd

from tests.helpers import test_utils


@pytest.mark.parametrize("decorate", [qd.func, qd.pyfunc], ids=["func", "pyfunc"])
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], debug=True)
def test_default_templates(decorate):
    """Check scalar and field reference mutation through funcs and kernel-side pyfuncs."""

    @decorate
    def func1(x: qd.Template):
        x = 1

    @decorate
    def func2(x: qd.Template):
        x += 1

    @decorate
    def func3(x):
        x = 1

    @decorate
    def func4(x):
        x += 1

    @decorate
    def func1_field(x: qd.Template):
        x[()] = 1

    @decorate
    def func2_field(x: qd.Template):
        x[()] += 1

    @decorate
    def func3_field(x):
        x[()] = 1

    @decorate
    def func4_field(x):
        x[()] += 1

    v = qd.field(dtype=qd.i32, shape=())

    @qd.kernel
    def run_func():
        a = 0
        func1(a)
        assert a == 1
        b = 0
        func2(b)
        assert b == 1
        c = 0
        func3(c)
        assert c == 0
        d = 0
        func4(d)
        assert d == 0

        v[()] = 0
        func1_field(v)
        assert v[()] == 1
        v[()] = 0
        func2_field(v)
        assert v[()] == 1
        v[()] = 0
        func3_field(v)
        assert v[()] == 1
        v[()] = 0
        func4_field(v)
        assert v[()] == 1

    run_func()


# TODO: AMDGPU excluded because cuda_stack_limit is silently ignored (no hipDeviceSetLimit
# call in the AMDGPU executor). Deep recursion overflows the default HIP stack.


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], debug=True, print_full_traceback=False)
def test_func_ndarray_arg():
    vec3 = qd.types.vector(3, qd.f32)

    @qd.func
    def test(a: qd.types.ndarray(ndim=1)):
        a[0] = [100, 100, 100]

    @qd.kernel
    def test_k(x: qd.types.ndarray(ndim=1)):
        test(x)

    @qd.func
    def test_error_func(a: qd.types.ndarray(dtype=qd.math.vec2, ndim=1)):
        a[0] = [100, 100]

    @qd.kernel
    def test_error(x: qd.types.ndarray(ndim=1)):
        test_error_func(x)

    arr = qd.ndarray(vec3, shape=(4))
    arr[0] = [20, 20, 20]
    test_k(arr)

    assert arr[0] == [20, 20, 20]

    with pytest.raises(qd.QuadrantsCompilationError, match=r"Invalid value for argument a"):
        test_error(arr)


@test_utils.test(debug=True)
def test_func_matrix_arg():
    vec3 = qd.types.vector(3, qd.f32)

    @qd.func
    def test(a: vec3):
        a[0] = 100

    @qd.kernel
    def test_k():
        x = qd.Matrix([3, 4, 5])
        x[0] = 20
        test(x)

        assert x[0] == 20

    test_k()


@test_utils.test()
def test_func_matrix_arg_with_error():
    vec3 = qd.types.vector(3, qd.f32)

    @qd.func
    def test(a: vec3):
        a[0] = 100

    @qd.kernel
    def test_error():
        x = qd.Matrix([3, 4])
        test(x)

    with pytest.raises(qd.QuadrantsSyntaxError, match=r"is expected to be a Matrix with n 3, but got 2"):
        test_error()


@test_utils.test(debug=True)
def test_func_struct_arg():
    @qd.dataclass
    class C:
        i: int

    @qd.func
    def f(c: C):
        return c.i

    @qd.kernel
    def k():
        c = C(i=2)
        assert f(c) == 2

    k()
