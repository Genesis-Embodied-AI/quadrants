import pytest

import quadrants as qd
from quadrants.lang import impl

from tests.helpers import test_utils


@test_utils.test(require=qd.extension.sparse, exclude=qd.metal)
def test_compare_basics():
    a = qd.field(qd.i32)
    qd.root.dynamic(qd.i, 256).place(a)
    b = qd.field(qd.i32, shape=())
    c = qd.field(qd.i32, shape=())

    @qd.kernel
    def func():
        b[()] = 3
        c[()] = 5
        a[0] = b[()] < c[()]
        a[1] = b[()] <= c[()]
        a[2] = b[()] > c[()]
        a[3] = b[()] >= c[()]
        a[4] = b[()] == c[()]
        a[5] = b[()] != c[()]
        a[6] = c[()] < b[()]
        a[7] = c[()] <= b[()]
        a[8] = c[()] > b[()]
        a[9] = c[()] >= b[()]
        a[10] = c[()] == b[()]
        a[11] = c[()] != b[()]

    func()
    assert a[0]
    assert a[1]
    assert not a[2]
    assert not a[3]
    assert not a[4]
    assert a[5]
    assert not a[6]
    assert not a[7]
    assert a[8]
    assert a[9]
    assert not a[10]
    assert a[11]


@test_utils.test(require=qd.extension.sparse, exclude=qd.metal)
def test_compare_equality():
    a = qd.field(qd.i32)
    qd.root.dynamic(qd.i, 256).place(a)
    b = qd.field(qd.i32, shape=())
    c = qd.field(qd.i32, shape=())

    @qd.kernel
    def func():
        b[()] = 3
        c[()] = 3
        a[0] = b[()] < c[()]
        a[1] = b[()] <= c[()]
        a[2] = b[()] > c[()]
        a[3] = b[()] >= c[()]
        a[4] = b[()] == c[()]
        a[5] = b[()] != c[()]
        a[6] = c[()] < b[()]
        a[7] = c[()] <= b[()]
        a[8] = c[()] > b[()]
        a[9] = c[()] >= b[()]
        a[10] = c[()] == b[()]
        a[11] = c[()] != b[()]

    func()
    assert not a[0]
    assert a[1]
    assert not a[2]
    assert a[3]
    assert a[4]
    assert not a[5]
    assert not a[6]
    assert a[7]
    assert not a[8]
    assert a[9]
    assert a[10]
    assert not a[11]


@test_utils.test(require=qd.extension.sparse, exclude=[qd.metal])
def test_no_duplicate_eval():
    a = qd.field(qd.i32)
    qd.root.dynamic(qd.i, 256).place(a)

    @qd.kernel
    def func():
        a[2] = 0 <= qd.append(a.parent(), [], 10) < 1

    func()
    assert a[0] == 10
    assert a[1] == 0  # not appended twice
    assert a[2]  # qd.append returns 0


@test_utils.test()
def test_no_duplicate_eval_func():
    a = qd.field(qd.i32, ())
    b = qd.field(qd.i32, ())

    @qd.func
    def why_this_foo_fail(n):
        return qd.atomic_add(b[()], n)

    def foo(n):
        ast_builder = impl.get_runtime().compiling_callable.ast_builder()
        return qd.atomic_add(impl.subscript(ast_builder, b, None), n)

    @qd.kernel
    def func():
        a[()] = 0 <= foo(2) < 1

    func()
    assert a[()] == 1
    assert b[()] == 2


@test_utils.test(require=qd.extension.sparse, exclude=qd.metal)
def test_chain_compare():
    a = qd.field(qd.i32)
    qd.root.dynamic(qd.i, 256).place(a)
    b = qd.field(qd.i32, shape=())
    c = qd.field(qd.i32, shape=())
    d = qd.field(qd.i32, shape=())

    @qd.kernel
    def func():
        b[()] = 2
        c[()] = 3
        d[()] = 3
        a[0] = c[()] == d[()] != b[()] < d[()] > b[()] >= b[()] <= c[()]
        a[1] = b[()] <= c[()] != d[()] > b[()] == b[()]

    func()
    assert a[0]
    assert not a[1]


@test_utils.test()
def test_static_in():
    @qd.kernel
    def foo(a: qd.Template) -> qd.i32:
        b = 0
        if qd.static(a in [qd.i32, qd.u32]):
            b = 1
        elif qd.static(a not in [qd.f32, qd.f64]):
            b = 2
        return b

    assert foo(qd.u32) == 1
    assert foo(qd.i64) == 2
    assert foo(qd.f32) == 0


@test_utils.test()
def test_static_is():
    @qd.kernel
    def foo(a: qd.Template) -> qd.i32:
        b = 0
        if qd.static(a is None):
            b = 1
        elif qd.static(a is not None):
            b = 2
        return b

    assert foo(None) == 1
    assert foo(0) == 2
    assert foo(qd.i32) == 2


@test_utils.test()
def test_static_is_rejects_runtime_operands():
    """Reject static None comparisons on scalar and non-optional ndarray kernel parameters."""

    @qd.kernel
    def scalar(value: qd.i32) -> qd.i32:
        return 1 if qd.static(value is None) else 0

    with pytest.raises(
        qd.QuadrantsSyntaxError,
        match=r'Operator "is" inside `qd.static` requires a dataclass member or a direct kernel argument',
    ):
        scalar(0)

    # A non-optional ndarray still rejects; presence checks need the opt-in qd.types.NDArray[...] | None form.
    @qd.kernel
    def array(value: qd.types.ndarray()) -> qd.i32:
        return 1 if qd.static(value is not None) else 0

    value = qd.ndarray(qd.i32, shape=(1,))
    with pytest.raises(
        qd.QuadrantsSyntaxError,
        match=r'Operator "is not" inside `qd.static` requires a dataclass member or a direct kernel argument',
    ):
        array(value)

    @qd.kernel
    def reserved_name(__qd_value: qd.Template) -> qd.i32:
        return 1 if qd.static(__qd_value is None) else 0

    with pytest.raises(
        qd.QuadrantsSyntaxError,
        match=r'Operator "is" inside `qd.static` requires a dataclass member or a direct kernel argument',
    ):
        reserved_name(None)

    @qd.kernel
    def shadowed_template(value: qd.Template) -> qd.i32:
        result = 0
        for value in qd.static([None]):
            result = 1 if qd.static(value is None) else 0
        return result

    with pytest.raises(
        qd.QuadrantsSyntaxError,
        match=r'Operator "is" inside `qd.static` requires a dataclass member or a direct kernel argument',
    ):
        shadowed_template(7)


@test_utils.test()
def test_static_is_accepts_tensor_presence():
    @qd.kernel
    def present(value: qd.Tensor) -> qd.i32:
        return 1 if qd.static(value is not None) else 0

    field = qd.field(qd.i32, shape=(1,))
    array = qd.ndarray(qd.i32, shape=(1,))

    assert present(None) == 0
    assert present(field) == 1
    assert present(array) == 1


@test_utils.test()
def test_static_is_accepts_optional_ndarray_presence():
    @qd.kernel
    def present(value: qd.types.NDArray[qd.i32, 1] | None) -> qd.i32:
        return 1 if qd.static(value is not None) else 0

    array = qd.ndarray(qd.i32, shape=(1,))

    assert present(None) == 0
    assert present(array) == 1


@test_utils.test()
def test_static_is_rejects_non_none_identity():
    """Reject identity comparisons inside qd.static unless one operand is literal None."""

    @qd.kernel
    def same(value: qd.Template) -> qd.i32:
        return 1 if qd.static(value is qd.i32) else 0

    with pytest.raises(
        qd.QuadrantsSyntaxError,
        match=r'Operator "is" inside `qd.static` requires comparison against literal `None`',
    ):
        same(qd.i32)


@test_utils.test()
def test_non_static_in():
    with pytest.raises(qd.QuadrantsCompilationError, match='"In" is only supported inside `qd.static`.'):

        @qd.kernel
        def foo(a: qd.Template) -> qd.i32:
            b = 0
            if a in [qd.i32, qd.u32]:
                b = 1
            return b

        foo(qd.i32)


@test_utils.test(default_ip=qd.i64, require=qd.extension.data64)
def test_compare_ret_type():
    # The purpose of this test is to make sure a comparison returns i32
    # regardless of default_ip so that it can always serve as the condition of
    # an if/while statement.
    @qd.kernel
    def foo():
        for i in range(100):
            if i == 0:
                pass
        i = 100
        while i != 0:
            i -= 1

    foo()


@test_utils.test()
def test_python_scope_compare():
    v = qd.math.vec3(0, 1, 2)
    assert (v < 1)[0] == 1
