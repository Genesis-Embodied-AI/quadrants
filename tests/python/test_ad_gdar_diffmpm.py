import pytest

import quadrants as qd

from tests.helpers import test_utils


# Defaults shrink particle / grid / steps counts so the JIT compile + AD-tape replay stays cheap; the slow-marked
# entry keeps the original (N=30, n_grid=120, steps=32) workload that runs on --run-slow. The point of the test is
# that the AD-validation checker fires on the global-data-access violation in g2p (`v[f, p] = new_v`), which happens
# on the first substep regardless of size.
@pytest.mark.parametrize(
    "particles_side,n_grid_size,num_steps",
    [
        (8, 32, 4),
        pytest.param(30, 120, 32, marks=pytest.mark.slow),
    ],
)
@test_utils.test(require=qd.extension.assertion, debug=True)
def test_gdar_mpm(particles_side, n_grid_size, num_steps):
    real = qd.f32

    dim = 2
    N = particles_side
    n_particles = N * N
    n_grid = n_grid_size
    dx = 1 / n_grid
    inv_dx = 1 / dx
    dt = 3e-4
    p_mass = 1
    p_vol = 1
    E = 100
    mu = E
    la = E
    max_steps = num_steps
    steps = num_steps
    gravity = 9.8
    target = [0.3, 0.6]

    scalar = lambda: qd.field(dtype=real)
    vec = lambda: qd.Vector.field(dim, dtype=real)
    mat = lambda: qd.Matrix.field(dim, dim, dtype=real)

    x = qd.Vector.field(dim, dtype=real, shape=(max_steps, n_particles), needs_grad=True)
    x_avg = qd.Vector.field(dim, dtype=real, shape=(), needs_grad=True)
    v = qd.Vector.field(dim, dtype=real, shape=(max_steps, n_particles), needs_grad=True)
    grid_v_in = qd.Vector.field(dim, dtype=real, shape=(max_steps, n_grid, n_grid), needs_grad=True)
    grid_v_out = qd.Vector.field(dim, dtype=real, shape=(max_steps, n_grid, n_grid), needs_grad=True)
    grid_m_in = qd.field(dtype=real, shape=(max_steps, n_grid, n_grid), needs_grad=True)
    C = qd.Matrix.field(dim, dim, dtype=real, shape=(max_steps, n_particles), needs_grad=True)
    F = qd.Matrix.field(dim, dim, dtype=real, shape=(max_steps, n_particles), needs_grad=True)
    init_v = qd.Vector.field(dim, dtype=real, shape=(), needs_grad=True)
    loss = qd.field(dtype=real, shape=(), needs_grad=True)

    @qd.kernel
    def set_v():
        for i in range(n_particles):
            v[0, i] = init_v[()]

    @qd.kernel
    def p2g(f: qd.i32):
        for p in range(n_particles):
            base = qd.cast(x[f, p] * inv_dx - 0.5, qd.i32)
            fx = x[f, p] * inv_dx - qd.cast(base, qd.i32)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2]
            new_F = (qd.Matrix.diag(dim=2, val=1) + dt * C[f, p]) @ F[f, p]
            F[f + 1, p] = new_F
            J = (new_F).determinant()
            r, s = qd.polar_decompose(new_F)
            cauchy = 2 * mu * (new_F - r) @ new_F.transpose() + qd.Matrix.diag(2, la * (J - 1) * J)
            stress = -(dt * p_vol * 4 * inv_dx * inv_dx) * cauchy
            affine = stress + p_mass * C[f, p]
            for i in qd.static(range(3)):
                for j in qd.static(range(3)):
                    offset = qd.Vector([i, j])
                    dpos = (qd.cast(qd.Vector([i, j]), real) - fx) * dx
                    weight = w[i][0] * w[j][1]
                    qd.atomic_add(grid_v_in[f, base + offset], weight * (p_mass * v[f, p] + affine @ dpos))
                    qd.atomic_add(grid_m_in[f, base + offset], weight * p_mass)

    bound = 3

    @qd.kernel
    def grid_op(f: qd.i32):
        for i, j in qd.ndrange(n_grid, n_grid):
            inv_m = 1 / (grid_m_in[f, i, j] + 1e-10)
            v_out = inv_m * grid_v_in[f, i, j]
            v_out[1] -= dt * gravity
            if i < bound and v_out[0] < 0:
                v_out[0] = 0
            if i > n_grid - bound and v_out[0] > 0:
                v_out[0] = 0
            if j < bound and v_out[1] < 0:
                v_out[1] = 0
            if j > n_grid - bound and v_out[1] > 0:
                v_out[1] = 0
            grid_v_out[f, i, j] = v_out

    @qd.kernel
    def g2p(f: qd.i32):
        for p in range(n_particles):
            base = qd.cast(x[f, p] * inv_dx - 0.5, qd.i32)
            fx = x[f, p] * inv_dx - qd.cast(base, real)
            w = [0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1.0) ** 2, 0.5 * (fx - 0.5) ** 2]
            new_v = qd.Vector([0.0, 0.0])
            new_C = qd.Matrix([[0.0, 0.0], [0.0, 0.0]])

            for i in qd.static(range(3)):
                for j in qd.static(range(3)):
                    dpos = qd.cast(qd.Vector([i, j]), real) - fx
                    g_v = grid_v_out[f, base[0] + i, base[1] + j]
                    weight = w[i][0] * w[j][1]
                    new_v += weight * g_v
                    new_C += 4 * weight * g_v.outer_product(dpos) * inv_dx

            # Here violate global data access rule, should be captured by the checker
            v[f, p] = new_v
            x[f + 1, p] = x[f, p] + dt * v[f, p]
            C[f + 1, p] = new_C

    @qd.kernel
    def compute_x_avg():
        for i in range(n_particles):
            qd.atomic_add(x_avg[()], (1 / n_particles) * x[steps - 1, i])

    @qd.kernel
    def compute_loss():
        dist = (x_avg[()] - qd.Vector(target)) ** 2
        loss[()] = 0.5 * (dist(0) + dist(1))

    def substep(s):
        p2g(s)
        grid_op(s)
        g2p(s)

    # initialization
    init_v[()] = [0, 0]

    for i in range(n_particles):
        F[0, i] = [[1, 0], [0, 1]]

    for i in range(N):
        for j in range(N):
            x[0, i * N + j] = [dx * (i * 0.7 + 10), dx * (j * 0.7 + 25)]

    set_v()

    losses = []

    for i in range(2):
        grid_v_in.fill(0)
        grid_m_in.fill(0)

        x_avg[()] = [0, 0]

        with pytest.raises(qd.QuadrantsAssertionError):
            with qd.ad.Tape(loss=loss, validation=True):
                set_v()
                for s in range(steps - 1):
                    substep(s)

                compute_x_avg()
                compute_loss()

        l = loss[()]
        losses.append(l)
        grad = init_v.grad[()]
        print("loss=", l, "   grad=", (grad[0], grad[1]))
        learning_rate = 10
        init_v[()][0] -= learning_rate * grad[0]
        init_v[()][1] -= learning_rate * grad[1]
