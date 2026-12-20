"""Reverse-mode sparse matrix multiplication tests across 1D/2D tensors, fields, native and CSR storage."""

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils

ARCHS = [qd.cpu, qd.cuda, qd.amdgpu, qd.metal]


def _array(data, grad=False):
    data = np.asarray(data)
    if data.dtype == np.int32:
        dtype = qd.i32
    elif data.dtype == np.float64:
        dtype = qd.f64
    else:
        dtype = qd.f32
    array = qd.ndarray(dtype, shape=data.shape, needs_grad=grad)
    array.from_numpy(data)
    return array


def _case(width=3, grad_values=True, grad_rhs=True, empty=False, dtype=np.float32):
    rp = np.array([0, 3, 3, 5], np.int32) if not empty else np.zeros(4, np.int32)
    ci = np.array([2, 0, 2, 1, 0, -2147483648], np.int32)
    w = np.array([0.5, -1, 0, 0.25, 2, np.nan], dtype)
    x_shape = (4,) if width is None else (4, width)
    g_shape = (3,) if width is None else (3, width)
    x = np.arange(np.prod(x_shape), dtype=dtype).reshape(x_shape) / 8 - 1
    g = np.arange(np.prod(g_shape), dtype=dtype).reshape(g_shape) / 16 - 0.5
    arrays = [_array(rp), _array(ci), _array(w, grad_values)]
    a = qd.linalg.SparseMatrix.from_csr(*arrays, shape=(3, 4))
    return a, _array(x, grad_rhs), _array(np.zeros_like(g), True), (rp, ci, w, x, g)


def _reference(data):
    rp, ci, w, x, g = data
    dense = np.zeros((len(rp) - 1, len(x)), np.float64)
    dw = np.zeros_like(w, dtype=np.float64)
    for row in range(len(rp) - 1):
        for entry in range(rp[row], rp[row + 1]):
            dense[row, ci[entry]] += w[entry]
            if x.ndim == 1:
                dw[entry] = float(g[row]) * float(x[ci[entry]])
            else:
                dw[entry] = np.dot(g[row].astype(np.float64), x[ci[entry]].astype(np.float64))
    return dense @ x.astype(np.float64), dense.T @ g.astype(np.float64), dw


@qd.kernel
def _apply(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
    qd.matmul(a, x, out=y)


@pytest.mark.parametrize(
    "width,grads",
    [
        (None, (True, True)),
        (1, (True, True)),
        (3, (True, True)),
        (3, (True, False)),
        (3, (False, True)),
        (65, (True, True)),
    ],
)
@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_direct(width, grads):
    a, x, y, data = _case(width, *grads)
    expected, dx, dw = _reference(data)
    _apply(a, x, y)
    y.grad.from_numpy(data[-1])
    if grads[0]:
        a.values.grad.fill(2)
    if grads[1]:
        x.grad.fill(3)
    _apply.grad(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    if grads[0]:
        np.testing.assert_allclose(a.values.grad.to_numpy(), dw + 2, rtol=5e-5, atol=5e-6)
    if grads[1]:
        np.testing.assert_allclose(x.grad.to_numpy(), dx + 3, rtol=5e-5, atol=5e-6)
    np.testing.assert_array_equal(y.grad.to_numpy(), 0)
    np.testing.assert_array_equal(a.values.to_numpy(), data[2])
    np.testing.assert_array_equal(x.to_numpy(), data[3])


@pytest.mark.parametrize("width", [None, 3])
@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_fields(width):
    a, _, _, data = _case(width, grad_values=True, grad_rhs=False)
    expected, dx, dw = _reference(data)
    x = qd.field(qd.f32, shape=data[3].shape, needs_grad=True)
    y = qd.field(qd.f32, shape=data[4].shape, needs_grad=True)
    x.from_numpy(data[3])
    _apply(a, x, y)
    y.grad.from_numpy(data[4])
    _apply.grad(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(x.grad.to_numpy(), dx, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(a.values.grad.to_numpy(), dw, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize("width", [None, 3])
@test_utils.test(arch=[qd.cpu, qd.cuda], require=qd.extension.adstack)
def test_sparse_grad_native_builder(width):
    dense = np.array([[2.0, 0.0, -1.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 4.0]], dtype=np.float32)
    rows, cols = np.nonzero(dense)
    builder = qd.linalg.SparseMatrixBuilder(*dense.shape, max_num_triplets=len(rows), dtype=qd.f32)
    triplets = _array(np.column_stack([rows, cols, dense[rows, cols]]).astype(np.float32))

    @qd.kernel
    def fill(b: qd.types.sparse_matrix_builder(), t: qd.types.NDArray, count: qd.i32):
        for i in range(count):
            b[qd.cast(t[i, 0], qd.i32), qd.cast(t[i, 1], qd.i32)] += t[i, 2]

    fill(builder, triplets, len(rows))
    a = builder.build()
    x_shape = (4,) if width is None else (4, width)
    y_shape = (3,) if width is None else (3, width)
    x_np = np.arange(np.prod(x_shape), dtype=np.float32).reshape(x_shape) / 4.0 - 0.5
    g_np = np.arange(np.prod(y_shape), dtype=np.float32).reshape(y_shape) / 8.0 + 0.25
    x = _array(x_np, True)
    y = qd.ndarray(qd.f32, shape=y_shape, needs_grad=True)
    _apply(a, x, y)
    y.grad.from_numpy(g_np)
    _apply.grad(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), dense @ x_np, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(x.grad.to_numpy(), dense.T @ g_np, rtol=5e-5, atol=5e-6)


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.amdgpu], require=[qd.extension.adstack, qd.extension.data64])
def test_sparse_grad_f64():
    a, x, y, data = _case(width=3, grad_values=True, grad_rhs=True, dtype=np.float64)
    expected, dx, dw = _reference(data)
    _apply(a, x, y)
    y.grad.from_numpy(data[-1])
    _apply.grad(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(x.grad.to_numpy(), dx, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(a.values.grad.to_numpy(), dw, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("host", [False, True])
@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_tape_shared_inputs(host):
    a, x, y, data = _case()
    z = qd.ndarray(qd.f32, y.shape, needs_grad=True)
    g = _array(data[-1])
    loss = qd.ndarray(qd.f32, (), needs_grad=True)

    @qd.kernel
    def objective(y: qd.types.NDArray, z: qd.types.NDArray, g: qd.types.NDArray, loss: qd.types.NDArray):
        for i, j in y:
            qd.atomic_add(loss[()], (y[i, j] + z[i, j]) * g[i, j])

    for _ in range(2):
        for array in (a.values, x, y, z, loss):
            array.grad.fill(0)
        with qd.ad.Tape(loss):
            if host:
                out_y = qd.matmul(a, x, out=y)
                out_z = qd.matmul(a, x, out=z)
                assert out_y is y and out_z is z
            else:
                _apply(a, x, y)
                _apply(a, x, z)
            objective(y, z, g, loss)
        _, dx, dw = _reference(data)
        np.testing.assert_allclose(x.grad.to_numpy(), 2 * dx, rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(a.values.grad.to_numpy(), 2 * dw, rtol=5e-5, atol=5e-6)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_func_helper_empty_and_cache_reuse():
    @qd.func
    def product(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    @qd.kernel
    def twice(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor, z: qd.Tensor):
        product(a, x, y)
        product(a, x, z)

    for width, empty in ((3, False), (17, True)):
        a, x, y, data = _case(width, empty=empty)
        z = qd.ndarray(qd.f32, y.shape, needs_grad=True)
        twice(a, x, y, z)
        y.grad.from_numpy(data[-1])
        z.grad.from_numpy(data[-1])
        twice.grad(a, x, y, z)
        _, dx, dw = _reference(data)
        np.testing.assert_allclose(x.grad.to_numpy(), 2 * dx, rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(a.values.grad.to_numpy(), 2 * dw, rtol=5e-5, atol=5e-6)
    assert len(twice._primal._mapper.mapping) == 1


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_topology_updates_and_adjoint_identity():
    a, x, y, data = _case()
    rp, ci, w, primal, g = data
    # Reuse the same borrowed buffers across topology updates after each completed forward/reverse cycle.
    for pointers, columns in (
        (rp, ci),
        (np.array([0, 0, 0, 5], np.int32), np.array([1, 3, 1, 0, 3, -2147483648], np.int32)),
        (np.array([0, 5, 5, 5], np.int32), ci),
    ):
        a.row_ptr.from_numpy(pointers)
        a.col_idx.from_numpy(columns)
        a.values.grad.fill(0)
        x.grad.fill(0)
        _apply(a, x, y)
        y.grad.from_numpy(g)
        _apply.grad(a, x, y)
        expected, expected_dx, expected_dw = _reference((pointers, columns, w, primal, g))
        dx, dw = x.grad.to_numpy(), a.values.grad.to_numpy()
        np.testing.assert_allclose(dx, expected_dx, rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(dw, expected_dw, rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(np.sum(expected * g), np.sum(primal * dx), rtol=5e-5, atol=5e-6)


@test_utils.test(arch=qd.cpu, require=qd.extension.adstack)
def test_sparse_grad_finite_differences():
    a, x, y, data = _case()
    rp, _, w, primal, g = data
    _apply(a, x, y)
    y.grad.from_numpy(g)
    _apply.grad(a, x, y)
    dw, dx = a.values.grad.to_numpy(), x.grad.to_numpy()

    def objective():
        _apply(a, x, y)
        return np.sum(y.to_numpy().astype(np.float64) * g)

    eps = np.float32(2**-9)
    for entry in range(rp[-1]):
        plus, minus = w.copy(), w.copy()
        plus[entry] += eps
        minus[entry] -= eps
        a.values.from_numpy(plus)
        high = objective()
        a.values.from_numpy(minus)
        low = objective()
        np.testing.assert_allclose(dw[entry], (high - low) / (2 * eps), rtol=2e-3, atol=2e-4)
    a.values.from_numpy(w)
    for row, col in np.ndindex(primal.shape):
        plus, minus = primal.copy(), primal.copy()
        plus[row, col] += eps
        minus[row, col] -= eps
        x.from_numpy(plus)
        high = objective()
        x.from_numpy(minus)
        low = objective()
        np.testing.assert_allclose(dx[row, col], (high - low) / (2 * eps), rtol=2e-3, atol=2e-4)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_recurrent_and_coefficient_producer():
    rp = np.array([0, 3, 3, 4], np.int32)
    ci = np.array([1, 0, 1, 2, -2147483648], np.int32)
    weights = np.array([0.05, -0.1, 0.025, 0.2, np.nan], np.float32)
    parameters = _array(weights / 2, True)
    values = qd.ndarray(qd.f32, 5, needs_grad=True)
    a = qd.linalg.SparseMatrix.from_csr(_array(rp), _array(ci), values, shape=(3, 3))
    states = [qd.ndarray(qd.f32, (3, 2), needs_grad=True) for _ in range(4)]
    products = [qd.ndarray(qd.f32, (3, 2), needs_grad=True) for _ in range(3)]
    initial = np.arange(6, dtype=np.float32).reshape(3, 2) / 8
    states[0].from_numpy(initial)
    loss = qd.ndarray(qd.f32, (), needs_grad=True)

    @qd.kernel
    def coefficients(p: qd.types.NDArray, w: qd.types.NDArray):
        for k in range(4):
            w[k] = 2 * p[k]

    @qd.kernel
    def activate(x: qd.types.NDArray, y: qd.types.NDArray):
        for i, j in x:
            y[i, j] = qd.tanh(x[i, j])

    @qd.kernel
    def objective(x: qd.types.NDArray, loss: qd.types.NDArray):
        for i, j in x:
            qd.atomic_add(loss[()], x[i, j])

    dense = np.zeros((3, 3), np.float64)
    for r in range(3):
        np.add.at(dense[r], ci[rp[r] : rp[r + 1]], weights[rp[r] : rp[r + 1]])
    reference = [initial.astype(np.float64)]
    for _ in range(3):
        reference.append(np.tanh(dense @ reference[-1]))
    g = np.ones((3, 2), np.float64)
    dw = np.zeros(5, np.float64)
    for step in reversed(range(3)):
        g = g * (1 - reference[step + 1] ** 2)
        for r in range(3):
            for k in range(rp[r], rp[r + 1]):
                dw[k] += np.dot(g[r], reference[step][ci[k]])
        g = dense.T @ g

    for _ in range(2):
        for array in [parameters, values, loss, *states, *products]:
            array.grad.fill(0)
        with qd.ad.Tape(loss):
            coefficients(parameters, values)
            for step in range(3):
                qd.matmul(a, states[step], out=products[step])
                activate(products[step], states[step + 1])
            objective(states[-1], loss)
        np.testing.assert_allclose(states[-1].to_numpy(), reference[-1], rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(states[0].grad.to_numpy(), g, rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(parameters.grad.to_numpy(), 2 * dw, rtol=5e-5, atol=5e-6)


@pytest.mark.parametrize("short_circuit", [False, True])
@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_invalid_shape_no_write(short_circuit, monkeypatch):
    monkeypatch.setattr(qd.lang.impl.get_runtime(), "short_circuit_operators", short_circuit)
    a, x, _, _ = _case()
    y = qd.ndarray(qd.f32, (2, 3), needs_grad=True)
    y.fill(-777)
    y.grad.fill(1)
    x.grad.fill(2)
    a.values.grad.fill(3)
    _apply(a, x, y)
    _apply.grad(a, x, y)
    np.testing.assert_array_equal(y.to_numpy(), -777)
    np.testing.assert_array_equal(y.grad.to_numpy(), 1)
    np.testing.assert_array_equal(x.grad.to_numpy(), 2)
    np.testing.assert_array_equal(a.values.grad.to_numpy(), 3)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_padded_capacity():
    a, x, y, data = _case()
    rp, ci, w, rhs_np, g = data
    # Exceed the AD dispatch cap and leave poisoned unused storage after the active prefix.
    capacity = 65539
    padded_ci = np.full(capacity, -2147483648, np.int32)
    padded_w = np.full(capacity, np.nan, np.float32)
    padded_ci[: len(ci)] = ci
    padded_w[: len(w)] = w
    a = qd.linalg.SparseMatrix.from_csr(_array(rp), _array(padded_ci), _array(padded_w, True), shape=a.shape)
    expected, dx, dw = _reference((rp, padded_ci, padded_w, rhs_np, g))
    _apply(a, x, y)
    y.grad.from_numpy(g)
    a.values.grad.fill(2)
    x.grad.fill(3)
    _apply.grad(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(a.values.grad.to_numpy(), dw + 2, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(x.grad.to_numpy(), dx + 3, rtol=5e-5, atol=5e-6)
    np.testing.assert_array_equal(y.grad.to_numpy(), 0)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_skew_and_contention():
    rng = np.random.default_rng(42)
    # Row-wise replay previously bounded every row by the entire CSR prefix, exceeding GPU stack limits at this scale.
    lengths = np.array([1025] + [255] * 127 + [0], np.int32)
    rp = np.concatenate([np.zeros(1, np.int32), np.cumsum(lengths, dtype=np.int32)])
    ci = rng.integers(0, 4, size=int(rp[-1]), dtype=np.int32)
    w = rng.uniform(-0.25, 0.25, len(ci)).astype(np.float32)
    x = rng.uniform(-1, 1, (5, 65)).astype(np.float32)
    g = rng.uniform(-1, 1, (len(lengths), 65)).astype(np.float32)
    a = qd.linalg.SparseMatrix.from_csr(_array(rp), _array(ci), _array(w, True), shape=(len(lengths), len(x)))
    rhs, out = _array(x, True), _array(np.zeros_like(g), True)
    _apply(a, rhs, out)
    out.grad.from_numpy(g)
    _apply.grad(a, rhs, out)
    expected, dx, dw = _reference((rp, ci, w, x, g))
    u = 2**-24
    magnitude = np.zeros((len(lengths), len(x)), np.float64)
    counts = np.zeros(len(x), np.int32)
    for row in range(len(lengths)):
        np.add.at(magnitude[row], ci[rp[row] : rp[row + 1]], np.abs(w[rp[row] : rp[row + 1]]))
        np.add.at(counts, ci[rp[row] : rp[row + 1]], 1)
    forward_bound = 4 * u * lengths[:, None] * (magnitude @ np.abs(x).astype(np.float64)) + 5e-6
    reverse_bound = 4 * u * counts[:, None] * (magnitude.T @ np.abs(g).astype(np.float64)) + 5e-6
    entry_rows = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    values_bound = (
        4 * u * x.shape[1] * np.sum(np.abs(g[entry_rows]).astype(np.float64) * np.abs(x[ci]).astype(np.float64), axis=1)
        + 5e-6
    )
    assert np.all(np.abs(out.to_numpy() - expected) <= forward_bound)
    assert np.all(np.abs(rhs.grad.to_numpy() - dx) <= reverse_bound)
    assert np.all(np.abs(a.values.grad.to_numpy() - dw) <= values_bound)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack, debug=True)
def test_sparse_grad_debug_tape_validation():
    a, x, y, data = _case()
    loss = qd.field(qd.f32, (), needs_grad=True)

    @qd.kernel
    def objective(y: qd.types.NDArray):
        for i, j in y:
            qd.atomic_add(loss[()], y[i, j])

    with qd.ad.Tape(loss, validation=True):
        _apply(a, x, y)
        objective(y)
    _, dx, dw = _reference((*data[:-1], np.ones_like(data[-1])))
    np.testing.assert_allclose(x.grad.to_numpy(), dx, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(a.values.grad.to_numpy(), dw, rtol=5e-5, atol=5e-6)


@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_dependent_products_in_one_kernel():
    a, x, intermediate, data = _case()
    b_data = (np.array([0, 2, 3], np.int32), np.array([2, 0, 0], np.int32), np.array([0.5, 2, -1], np.float32))
    b = qd.linalg.SparseMatrix.from_csr(*[_array(v, i == 2) for i, v in enumerate(b_data)], shape=(2, 3))
    out = qd.ndarray(qd.f32, (2, x.shape[1]), needs_grad=True)

    @qd.kernel
    def chain(
        a: qd.linalg.SparseMatrix,
        b: qd.linalg.SparseMatrix,
        x: qd.Tensor,
        middle: qd.Tensor,
        out: qd.Tensor,
    ):
        qd.matmul(a, x, out=middle)
        qd.matmul(b, middle, out=out)

    middle_expected = _reference(data)[0]
    g = np.ones(out.shape, np.float32)
    expected, dmiddle, db = _reference((*b_data, middle_expected, g))
    _, dx, da = _reference((*data[:-1], dmiddle))
    chain(a, b, x, intermediate, out)
    out.grad.from_numpy(g)
    chain.grad(a, b, x, intermediate, out)
    np.testing.assert_allclose(out.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(x.grad.to_numpy(), dx, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(a.values.grad.to_numpy(), da, rtol=5e-5, atol=5e-6)
    np.testing.assert_allclose(b.values.grad.to_numpy(), db, rtol=5e-5, atol=5e-6)
    np.testing.assert_array_equal(intermediate.grad.to_numpy(), 0)


@pytest.mark.parametrize("use_field", [False, True])
@test_utils.test(arch=ARCHS, require=qd.extension.adstack)
def test_sparse_grad_non_differentiable_output_preserves_primal(use_field):
    a, x, _, data = _case(width=3, grad_values=True, grad_rhs=True)
    expected = _reference(data)[0]
    factory = qd.field if use_field else qd.ndarray
    y_no_grad = factory(qd.f32, shape=data[-1].shape, needs_grad=False)
    _apply(a, x, y_no_grad)
    _apply.grad(a, x, y_no_grad)
    np.testing.assert_allclose(y_no_grad.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    np.testing.assert_array_equal(x.grad.to_numpy(), 0)
    np.testing.assert_array_equal(a.values.grad.to_numpy(), 0)

    # Differentiable out with non-differentiable inputs still consumes out.grad cleanly.
    a_ng, x_ng, _, _ = _case(width=3, grad_values=False, grad_rhs=False)
    y_grad = factory(qd.f32, shape=data[-1].shape, needs_grad=True)
    _apply(a_ng, x_ng, y_grad)
    y_grad.grad.from_numpy(data[-1])
    _apply.grad(a_ng, x_ng, y_grad)
    np.testing.assert_allclose(y_grad.to_numpy(), expected, rtol=5e-5, atol=5e-6)
    np.testing.assert_array_equal(y_grad.grad.to_numpy(), 0)


@pytest.mark.parametrize("width", [None, 3])
@test_utils.test(arch=qd.cpu, ad_stack_experimental_enabled=False)
def test_sparse_grad_requires_adstack(width):
    a, x, y, _ = _case(width=width)
    with pytest.raises(qd.QuadrantsCompilationError, match="ad_stack_experimental_enabled=True"):
        _apply.grad(a, x, y)


@test_utils.test(arch=qd.cpu)
def test_sparse_grad_rejects_forward_mode():
    a, x, y, _ = _case()
    param = qd.field(qd.f32, shape=())
    loss = qd.field(qd.f32, shape=())
    qd.root.lazy_dual()
    with pytest.raises(qd.QuadrantsCompilationError, match="reverse-mode"):
        with qd.ad.FwdMode(loss=loss, param=param):
            _apply(a, x, y)
