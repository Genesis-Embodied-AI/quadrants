import quadrants as qd

from tests.helpers import test_utils


@test_utils.test()
def test_ad_sum_fwd():
    N = 10
    a = qd.field(qd.f32, shape=N)
    b = qd.field(qd.i32, shape=N)
    p = qd.field(qd.f32, shape=N)
    qd.root.lazy_dual()

    @qd.kernel
    def compute_sum():
        for i in range(N):
            ret = 1.0
            for j in range(b[i]):
                ret = ret + a[i]
            p[i] = ret

    for i in range(N):
        a[i] = 3
        b[i] = i

    compute_sum()

    for i in range(N):
        assert p[i] == a[i] * b[i] + 1

    with qd.ad.FwdMode(loss=p, param=a, seed=[1.0 for _ in range(N)]):
        compute_sum()

    for i in range(N):
        assert p.dual[i] == b[i]
        assert a.dual[i] == 0

    with qd.ad.FwdMode(loss=p, param=a, seed=[1.0 for _ in range(N)], clear_gradients=False):
        pass

    for i in range(N):
        assert p.dual[i] == b[i]


@test_utils.test()
def test_ad_sum_local_atomic_fwd():
    N = 10
    a = qd.field(qd.f32, shape=N)
    b = qd.field(qd.i32, shape=N)
    p = qd.field(qd.f32, shape=N)
    qd.root.lazy_dual()

    @qd.kernel
    def compute_sum():
        for i in range(N):
            ret = 1.0
            for j in range(b[i]):
                ret += a[i]
            p[i] = ret

    for i in range(N):
        a[i] = 3
        b[i] = i

    with qd.ad.FwdMode(loss=p, param=a, seed=[1.0 for _ in range(N)]):
        compute_sum()

    for i in range(N):
        assert p[i] == a[i] * b[i] + 1

    for i in range(N):
        assert p.dual[i] == b[i]


@test_utils.test()
def test_ad_power_fwd():
    N = 10
    a = qd.field(qd.f32, shape=N)
    b = qd.field(qd.i32, shape=N)
    p = qd.field(qd.f32, shape=N)
    qd.root.lazy_dual()

    @qd.kernel
    def power():
        for i in range(N):
            ret = 1.0
            for j in range(b[i]):
                ret = ret * a[i]
            p[i] = ret

    for i in range(N):
        a[i] = 3
        b[i] = i

    with qd.ad.FwdMode(loss=p, param=a, seed=[1.0 for _ in range(N)]):
        power()

    for i in range(N):
        assert p[i] == 3 ** b[i]

    for i in range(N):
        assert p.dual[i] == b[i] * 3 ** (b[i] - 1)


@test_utils.test()
def test_ad_fibonacci_fwd():
    N = 15
    a = qd.field(qd.f32, shape=N)
    b = qd.field(qd.f32, shape=N)
    c = qd.field(qd.i32, shape=N)
    f = qd.field(qd.f32, shape=N)
    qd.root.lazy_dual()

    @qd.kernel
    def fib():
        for i in range(N):
            p = a[i]
            q = b[i]
            for j in range(c[i]):
                p, q = q, p + q
            f[i] = q

    b.fill(1)

    for i in range(N):
        c[i] = i

    fib()
    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(N)]):
        fib()

    for i in range(N):
        if i == 0:
            assert f.dual[i] == 0
        else:
            assert f.dual[i] == f[i - 1]

    with qd.ad.FwdMode(loss=f, param=b, seed=[1.0 for _ in range(N)]):
        fib()
    for i in range(N):
        assert f.dual[i] == f[i]


@test_utils.test()
def test_ad_fibonacci_index_fwd():
    N = 5
    M = 10
    a = qd.field(qd.f32, shape=M)
    b = qd.field(qd.f32, shape=M)
    f = qd.field(qd.f32, shape=M)
    qd.root.lazy_dual()

    @qd.kernel
    def fib():
        for i in range(N):
            p = 0
            q = 1
            for j in range(5):
                p, q = q, p + q
                qd.atomic_add(b[q], a[q])

        for i in range(M):
            qd.atomic_add(f[i], b[i])

    a.fill(1)

    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(M)]):
        fib()

    for i in range(M):
        is_fib = int(i in [1, 2, 3, 5, 8])
        assert f.dual[i] == is_fib * N
        assert b[i] == is_fib * N


@test_utils.test()
def test_double_for_loops():
    N = 5
    a = qd.field(qd.f32, shape=N)
    b = qd.field(qd.f32, shape=N)
    c = qd.field(qd.i32, shape=N)
    f = qd.field(qd.f32, shape=N)
    qd.root.lazy_dual()

    @qd.kernel
    def double_for():
        for i in range(N):
            weight = 1.0
            for j in range(c[i]):
                weight *= a[i]
            s = 0.0
            for j in range(c[i] * 2):
                s += weight + b[i]
            f[i] = s

    a.fill(2)
    b.fill(1)

    for i in range(N):
        c[i] = i

    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(N)]):
        double_for()

    for i in range(N):
        assert f.dual[i] == 2 * i * i * 2 ** (i - 1)

    with qd.ad.FwdMode(loss=f, param=b, seed=[1.0 for _ in range(N)]):
        double_for()

    for i in range(N):
        assert f.dual[i] == 2 * i


@test_utils.test()
def test_double_for_loops_more_nests():
    N = 6
    a = qd.field(qd.f32, shape=N, needs_dual=True)
    b = qd.field(qd.f32, shape=N, needs_dual=True)
    c = qd.field(qd.i32, shape=(N, N // 2))
    f = qd.field(qd.f32, shape=(N, N // 2), needs_dual=True)

    @qd.kernel
    def double_for():
        for i in range(N):
            for k in range(N // 2):
                weight = 1.0
                for j in range(c[i, k]):
                    weight *= a[i]
                s = 0.0
                for j in range(c[i, k] * 2):
                    s += weight + b[i]
                f[i, k] = s

    a.fill(2)
    b.fill(1)

    for i in range(N):
        for k in range(N // 2):
            c[i, k] = i + k

    double_for()

    for i in range(N):
        for k in range(N // 2):
            assert f[i, k] == 2 * (i + k) * (1 + 2 ** (i + k))

    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(N)]):
        double_for()

    for i in range(N):
        total_grad_a = 0
        for k in range(N // 2):
            total_grad_a = 2 * (i + k) ** 2 * 2 ** (i + k - 1)
            assert f.dual[i, k] == total_grad_a

    with qd.ad.FwdMode(loss=f, param=b, seed=[1.0 for _ in range(N)]):
        double_for()

    for i in range(N):
        total_grad_b = 0
        for k in range(N // 2):
            total_grad_b = 2 * (i + k)
            assert f.dual[i, k] == total_grad_b


@test_utils.test()
def test_complex_body():
    N = 5
    a = qd.field(qd.f32, shape=N, needs_dual=True)
    b = qd.field(qd.f32, shape=N, needs_dual=True)
    c = qd.field(qd.i32, shape=N)
    f = qd.field(qd.f32, shape=N, needs_dual=True)
    g = qd.field(qd.f32, shape=N, needs_dual=False)

    @qd.kernel
    def complex():
        for i in range(N):
            weight = 2.0
            tot = 0.0
            tot_weight = 0.0
            for j in range(c[i]):
                tot_weight += weight + 1
                tot += (weight + 1) * a[i]
                weight = weight + 1
                weight = weight * 4
                weight = qd.cast(weight, qd.f64)
                weight = qd.cast(weight, qd.f32)

            g[i] = tot_weight
            f[i] = tot

    a.fill(2)
    b.fill(1)

    for i in range(N):
        c[i] = i

    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(N)]):
        complex()

    for i in range(N):
        assert f.dual[i] == g[i]


@test_utils.test()
def test_triple_for_loops_bls():
    N = 8
    M = 3
    a = qd.field(qd.f32, shape=N, needs_dual=True)
    b = qd.field(qd.f32, shape=2 * N, needs_dual=True)
    f = qd.field(qd.f32, shape=(N - M, N), needs_dual=True)

    @qd.kernel
    def triple_for():
        qd.block_local(a)
        qd.block_local(b)
        for i in range(N - M):
            for k in range(N):
                weight = 1.0
                for j in range(M):
                    weight *= a[i + j]
                s = 0.0
                for j in range(2 * M):
                    s += weight + b[2 * i + j]
                f[i, k] = s

    a.fill(2)

    for i in range(2 * N):
        b[i] = i

    triple_for()

    for i in range(N - M):
        for k in range(N):
            assert f[i, k] == 2 * M * 2**M + (4 * i + 2 * M - 1) * M

    with qd.ad.FwdMode(loss=f, param=a, seed=[1.0 for _ in range(N)]):
        triple_for()

    for i in range(N - M):
        for k in range(N):
            assert f.dual[i, k] == 2 * M * M * 2 ** (M - 1)

    with qd.ad.FwdMode(loss=f, param=b, seed=[1.0 for _ in range(2 * N)]):
        triple_for()

    for i in range(N - M):
        for k in range(N):
            assert f.dual[i, k] == 2 * M


@test_utils.test()
def test_mixed_inner_loops():
    x = qd.field(dtype=qd.f32, shape=(), needs_dual=True)
    arr = qd.field(dtype=qd.f32, shape=(5))
    loss = qd.field(dtype=qd.f32, shape=(), needs_dual=True)

    @qd.kernel
    def mixed_inner_loops():
        for i in arr:
            qd.atomic_add(loss[()], qd.sin(x[()]))
            for j in range(2):
                qd.atomic_add(loss[()], qd.sin(x[()]) + 1.0)

    x[()] = 0.0
    with qd.ad.FwdMode(loss=loss, param=x):
        mixed_inner_loops()

    assert loss[()] == 10.0
    assert loss.dual[()] == 15.0


@test_utils.test()
def test_inner_loops_local_variable():
    x = qd.field(dtype=float, shape=(), needs_dual=True)
    arr = qd.field(dtype=float, shape=(2), needs_dual=True)
    loss = qd.field(dtype=float, shape=(), needs_dual=True)

    @qd.kernel
    def inner_loops_local_variable():
        for i in arr:
            for j in range(3):
                s = 0.0
                t = 0.0
                for k in range(3):
                    s += qd.sin(x[()]) + 1.0
                    t += qd.sin(x[()])
                qd.atomic_add(loss[()], s + t)

    x[()] = 0.0
    with qd.ad.FwdMode(loss=loss, param=x):
        inner_loops_local_variable()

    assert loss[()] == 18.0
    assert loss.dual[()] == 36.0


@test_utils.test()
def test_more_inner_loops_local_variable():
    x = qd.field(dtype=float, shape=(), needs_dual=True)
    arr = qd.field(dtype=float, shape=(2), needs_dual=True)
    loss = qd.field(dtype=float, shape=(), needs_dual=True)

    @qd.kernel
    def more_inner_loops_local_variable():
        for i in arr:
            for j in range(2):
                s = 0.0
                for k in range(3):
                    u = 0.0
                    s += qd.sin(x[()]) + 1.0
                    for l in range(2):
                        u += qd.sin(x[()])
                    qd.atomic_add(loss[()], u)
                qd.atomic_add(loss[()], s)

    x[()] = 0.0
    with qd.ad.FwdMode(loss=loss, param=x):
        more_inner_loops_local_variable()

    assert loss[()] == 12.0
    assert loss.dual[()] == 36.0


@test_utils.test()
def test_stacked_inner_loops_local_variable():
    x = qd.field(dtype=float, shape=(), needs_dual=True)
    arr = qd.field(dtype=float, shape=(2), needs_dual=True)
    loss = qd.field(dtype=float, shape=(), needs_dual=True)

    @qd.kernel
    def stacked_inner_loops_local_variable():
        for i in arr:
            qd.atomic_add(loss[()], qd.sin(x[()]))
            for j in range(3):
                s = 0.0
                for k in range(3):
                    s += qd.sin(x[()]) + 1.0
                qd.atomic_add(loss[()], s)
            for j in range(3):
                s = 0.0
                for k in range(3):
                    s += qd.sin(x[()]) + 1.0
                qd.atomic_add(loss[()], s)

    x[()] = 0.0
    with qd.ad.FwdMode(loss=loss, param=x):
        stacked_inner_loops_local_variable()

    assert loss[()] == 36.0
    assert loss.dual[()] == 38.0


@test_utils.test()
def test_stacked_mixed_ib_and_non_ib_inner_loops_local_variable():
    x = qd.field(dtype=float, shape=(), needs_dual=True)
    arr = qd.field(dtype=float, shape=(2), needs_dual=True)
    loss = qd.field(dtype=float, shape=(), needs_dual=True)

    @qd.kernel
    def stacked_mixed_ib_and_non_ib_inner_loops_local_variable():
        for i in arr:
            qd.atomic_add(loss[()], qd.sin(x[()]))
            for j in range(3):
                for k in range(3):
                    qd.atomic_add(loss[()], qd.sin(x[()]) + 1.0)
            for j in range(3):
                s = 0.0
                for k in range(3):
                    s += qd.sin(x[()]) + 1.0
                qd.atomic_add(loss[()], s)
            for j in range(3):
                for k in range(3):
                    qd.atomic_add(loss[()], qd.sin(x[()]) + 1.0)

    x[()] = 0.0
    with qd.ad.FwdMode(loss=loss, param=x):
        stacked_mixed_ib_and_non_ib_inner_loops_local_variable()

    assert loss[()] == 54.0
    assert loss.dual[()] == 56.0


@test_utils.test()
def test_large_for_loops():
    x = qd.field(dtype=float, shape=(), needs_dual=True)
    arr = qd.field(dtype=float, shape=(2), needs_dual=True)
    loss = qd.field(dtype=float, shape=(), needs_dual=True)

    @qd.kernel
    def large_for_loop():
        for i in range(2000):
            for j in range(100):
                for k in range(5):
                    qd.atomic_add(loss[()], qd.sin(x[()]) + 1.0)

    with qd.ad.FwdMode(loss=loss, param=x):
        large_for_loop()

    assert loss[()] == 1e6
    assert loss.dual[()] == 1e6


@test_utils.test()
def test_multiple_ib():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 12.0
    assert y.dual[()] == 12.0


@test_utils.test()
def test_multiple_ib_multiple_outermost():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 24.0
    assert y.dual[()] == 24.0


@test_utils.test()
def test_multiple_ib_multiple_outermost_mixed():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])
                for ii in range(3):
                    qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 42.0
    assert y.dual[()] == 42.0


@test_utils.test()
def test_multiple_ib_mixed():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])
                for k in range(2):
                    qd.atomic_add(y[()], x[()])
            for i in range(3):
                qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 30.0
    assert y.dual[()] == 30.0


@test_utils.test()
def test_multiple_ib_deeper():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                for ii in range(2):
                    qd.atomic_add(y[()], x[()])
            for i in range(3):
                for ii in range(2):
                    for iii in range(2):
                        qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 42.0
    assert y.dual[()] == 42.0


@test_utils.test()
def test_multiple_ib_deeper_non_scalar():
    N = 10
    x = qd.field(float, shape=N, needs_dual=True)
    y = qd.field(float, shape=N, needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(N):
            for i in range(j):
                qd.atomic_add(y[j], x[j])
            for i in range(3):
                for ii in range(j):
                    qd.atomic_add(y[j], x[j])
            for i in range(3):
                for ii in range(2):
                    for iii in range(j):
                        qd.atomic_add(y[j], x[j])

    x.fill(1.0)
    with qd.ad.FwdMode(loss=y, param=x, seed=[1.0 for _ in range(N)]):
        compute_y()
    for i in range(N):
        assert y[i] == i * 10.0
        assert y.dual[i] == i * 10.0


@test_utils.test()
def test_multiple_ib_inner_mixed():
    x = qd.field(float, (), needs_dual=True)
    y = qd.field(float, (), needs_dual=True)

    @qd.kernel
    def compute_y():
        for j in range(2):
            for i in range(3):
                qd.atomic_add(y[()], x[()])
            for i in range(3):
                for ii in range(2):
                    qd.atomic_add(y[()], x[()])
                for iii in range(2):
                    qd.atomic_add(y[()], x[()])
                    for iiii in range(2):
                        qd.atomic_add(y[()], x[()])
            for i in range(3):
                for ii in range(2):
                    for iii in range(2):
                        qd.atomic_add(y[()], x[()])

    x[()] = 1.0
    with qd.ad.FwdMode(loss=y, param=x):
        compute_y()

    assert y[()] == 78.0
    assert y.dual[()] == 78.0
