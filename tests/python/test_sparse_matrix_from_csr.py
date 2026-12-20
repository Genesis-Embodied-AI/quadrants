"""Tests for SparseMatrix.from_csr, live CSR buffer access, and host/kernel qd.matmul."""

from dataclasses import dataclass

import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


def _upload(array):
    array = np.asarray(array)
    if array.dtype == np.int32:
        dtype = qd.i32
    elif array.dtype == np.float64:
        dtype = qd.f64
    else:
        dtype = qd.f32
    buf = qd.ndarray(dtype, shape=array.shape)
    buf.from_numpy(array)
    return buf


def _reference_csr(row_ptr, col_idx, values, shape, x):
    dense = np.zeros(shape, dtype=np.float64)
    for row in range(shape[0]):
        for entry in range(row_ptr[row], row_ptr[row + 1]):
            dense[row, col_idx[entry]] += values[entry]
    return dense @ x.astype(np.float64)


def _sample_csr(dtype=np.float32):
    # Includes empty row 1, unsorted columns, duplicate (0, 2), and poisoned tail past row_ptr[rows].
    row_ptr = np.array([0, 3, 3, 5], dtype=np.int32)
    col_idx = np.array([2, 0, 2, 1, 0, -2147483648], dtype=np.int32)
    values = np.array([0.5, -1.0, 0.25, 2.0, -0.5, np.nan], dtype=dtype)
    return row_ptr, col_idx, values, (3, 4)


@qd.kernel
def _apply_kernel(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
    qd.matmul(a, x, out=y)


@pytest.mark.parametrize("width", [None, 5])
@pytest.mark.parametrize("use_field", [False, True])
@pytest.mark.parametrize("host", [False, True])
@test_utils.test()
def test_from_csr_matmul_1d_2d_tensor_host_and_kernel(width, use_field, host):
    rp, ci, vals, shape = _sample_csr(np.float32)
    rp_d, ci_d, vals_d = _upload(rp), _upload(ci), _upload(vals)
    a = qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=shape)
    assert a.shape == shape
    assert a.row_ptr is rp_d
    assert a.col_idx is ci_d
    assert a.values is vals_d

    factory = qd.field if use_field else qd.ndarray
    x_shape = (shape[1],) if width is None else (shape[1], width)
    y_shape = (shape[0],) if width is None else (shape[0], width)
    x_np = np.arange(np.prod(x_shape), dtype=np.float32).reshape(x_shape) / 4.0 - 1.0
    x = factory(qd.f32, shape=x_shape)
    y = factory(qd.f32, shape=y_shape)
    x.from_numpy(x_np)
    y.fill(np.nan)

    if host:
        returned = qd.matmul(a, x, out=y)
        assert returned is y
    else:
        _apply_kernel(a, x, y)

    expected = _reference_csr(rp, ci, vals, shape, x_np)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-5, atol=1e-6)


@test_utils.test(arch=[qd.cpu, qd.cuda], require=qd.extension.data64)
def test_from_csr_f64_host_and_kernel():
    rp, ci, vals, shape = _sample_csr(np.float64)
    a = qd.linalg.SparseMatrix.from_csr(_upload(rp), _upload(ci), _upload(vals), shape=shape)
    x_np = np.array([[1.00000000001, -2.5], [3.25, 0.5], [-1.75, 4.0], [0.125, -0.25]], dtype=np.float64)
    x = _upload(x_np)
    y_host = qd.ndarray(qd.f64, shape=(3, 2))
    y_kern = qd.ndarray(qd.f64, shape=(3, 2))

    assert qd.matmul(a, x, out=y_host) is y_host
    _apply_kernel(a, x, y_kern)
    expected = _reference_csr(rp, ci, vals, shape, x_np)
    np.testing.assert_allclose(y_host.to_numpy(), expected, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(y_kern.to_numpy(), expected, rtol=1e-13, atol=1e-13)


@test_utils.test(arch=qd.cpu)
def test_host_matmul_on_native_sparse_matrix():
    builder = qd.linalg.SparseMatrixBuilder(3, 4, max_num_triplets=4, dtype=qd.f32)

    @qd.kernel
    def fill(b: qd.types.sparse_matrix_builder()):
        b[0, 1] += 2.0
        b[2, 3] += -3.0

    fill(builder)
    a = builder.build()
    x_np = np.arange(8, dtype=np.float32).reshape(4, 2)
    x = _upload(x_np)
    y = qd.ndarray(qd.f32, shape=(3, 2))
    assert qd.matmul(a, x, out=y) is y
    expected = np.array([[2.0 * 2, 2.0 * 3], [0.0, 0.0], [-3.0 * 6, -3.0 * 7]], dtype=np.float32)
    np.testing.assert_allclose(y.to_numpy(), expected)
    with pytest.raises(qd.QuadrantsRuntimeError, match="device-backed"):
        _ = a.values


@test_utils.test()
def test_from_csr_live_mutation_producer_consumer_and_wrappers():
    rp, ci, vals, shape = _sample_csr(np.float32)
    a = qd.linalg.SparseMatrix.from_csr(_upload(rp), _upload(ci), _upload(vals), shape=shape)
    x_np = np.arange(8, dtype=np.float32).reshape(4, 2) / 2.0
    x = _upload(x_np)
    y = qd.ndarray(qd.f32, shape=(3, 2))
    z = qd.ndarray(qd.f32, shape=(3, 2))

    @dataclass(frozen=True)
    class Wrapper:
        matrix: qd.linalg.SparseMatrix

    @qd.data_oriented
    class Holder:
        def __init__(self, matrix):
            self.matrix = matrix
            self.values = matrix.values

        @qd.kernel
        def scale_and_apply(self, x_in: qd.Tensor, out: qd.Tensor, post: qd.Tensor):
            for k in range(5):
                self.values[k] *= 2.0
            qd.matmul(self.matrix, x_in, out=out)
            for i, j in post:
                post[i, j] = out[i, j] + 1.0

    @qd.kernel(fastcache=True)
    def wrapped(w: Wrapper, x_in: qd.Tensor, out: qd.Tensor):
        qd.matmul(w.matrix, x_in, out=out)

    Holder(a).scale_and_apply(x, y, z)
    scaled_vals = vals.copy()
    scaled_vals[:5] *= 2.0
    expected = _reference_csr(rp, ci, scaled_vals, shape, x_np)
    np.testing.assert_allclose(y.to_numpy(), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(z.to_numpy(), expected + 1.0, rtol=1e-5, atol=1e-6)

    # Update CSR topology within existing capacity without rebuilding the SparseMatrix.
    new_rp = np.array([0, 0, 2, 5], dtype=np.int32)
    a.row_ptr.from_numpy(new_rp)
    wrapped(Wrapper(a), x, y)
    np.testing.assert_allclose(y.to_numpy(), _reference_csr(new_rp, ci, scaled_vals, shape, x_np), rtol=1e-5, atol=1e-6)


@test_utils.test(arch=qd.cpu)
def test_from_csr_rejects_nested_matmul():
    rp, ci, vals, shape = _sample_csr(np.float32)
    a = qd.linalg.SparseMatrix.from_csr(_upload(rp), _upload(ci), _upload(vals), shape=shape)
    x = qd.ndarray(qd.f32, shape=(4, 2))
    y = qd.ndarray(qd.f32, shape=(3, 2))

    @qd.kernel
    def nested(mat: qd.linalg.SparseMatrix, rhs: qd.Tensor, out: qd.Tensor):
        for _ in range(1):
            qd.matmul(mat, rhs, out=out)

    with pytest.raises(qd.QuadrantsCompilationError):
        nested(a, x, y)


@test_utils.test(arch=qd.cpu)
def test_from_csr_validation_and_host_matmul_errors():
    rp, ci, vals, shape = _sample_csr(np.float32)
    rp_d, ci_d, vals_d = _upload(rp), _upload(ci), _upload(vals)
    a = qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=shape)

    with pytest.raises(ValueError, match="tuple of two"):
        qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=(3,))
    with pytest.raises(TypeError, match="integer"):
        qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=(True, 4))
    with pytest.raises(ValueError, match="positive"):
        qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=(0, 4))
    with pytest.raises(ValueError, match="signed i32"):
        qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, vals_d, shape=((2**31 - 1) // 4, 4))
    assert "borrowed-csr" in str(a)
    with pytest.raises(qd.QuadrantsRuntimeError, match="borrowed CSR"):
        a.build_from_ndarray(qd.ndarray(qd.f32, shape=(1, 3)))
    with pytest.raises(TypeError, match="values"):
        qd.linalg.SparseMatrix.from_csr(rp_d, ci_d, ci_d, shape=shape)
    with pytest.raises(TypeError, match="row_ptr"):
        qd.linalg.SparseMatrix.from_csr(vals_d, ci_d, vals_d, shape=shape)
    with pytest.raises(ValueError, match="rows \\+ 1"):
        qd.linalg.SparseMatrix.from_csr(_upload(np.zeros(2, np.int32)), ci_d, vals_d, shape=shape)
    with pytest.raises(ValueError, match="equal capacity"):
        qd.linalg.SparseMatrix.from_csr(rp_d, _upload(np.zeros(2, np.int32)), vals_d, shape=shape)

    x_ok = qd.ndarray(qd.f32, shape=(4, 2))
    y_ok = qd.ndarray(qd.f32, shape=(3, 2))
    with pytest.raises(TypeError):
        qd.matmul(a, x_ok, y_ok)
    with pytest.raises(TypeError, match="SparseMatrix"):
        qd.matmul("not-a-matrix", x_ok, out=y_ok)
    with pytest.raises(TypeError, match="scalar Quadrants"):
        qd.matmul(a, np.ones((4, 2), np.float32), out=y_ok)
    with pytest.raises(TypeError, match="match the matrix dtype"):
        qd.matmul(a, qd.ndarray(qd.f64, shape=(4, 2)), out=y_ok)
    with pytest.raises(ValueError, match="rank 1 or rank 2"):
        qd.matmul(a, qd.ndarray(qd.f32, shape=(4, 2, 1)), out=y_ok)
    with pytest.raises(ValueError, match="same rank"):
        qd.matmul(a, qd.ndarray(qd.f32, shape=(4,)), out=y_ok)
    with pytest.raises(ValueError, match="leading dimension"):
        qd.matmul(a, qd.ndarray(qd.f32, shape=(2, 2)), out=y_ok)
    with pytest.raises(ValueError, match="out must have shape"):
        qd.matmul(a, x_ok, out=qd.ndarray(qd.f32, shape=(2, 2)))

    # Host qd.matmul accepts qd.tensor(...) wrappers and detects aliases through them.
    x_wrap = qd.tensor(qd.f32, shape=(4, 2))
    y_wrap = qd.tensor(qd.f32, shape=(3, 2))
    x_wrap_np = np.arange(8, dtype=np.float32).reshape(4, 2) / 2.0
    x_wrap.from_numpy(x_wrap_np)
    assert qd.matmul(a, x_wrap, out=y_wrap) is y_wrap
    np.testing.assert_allclose(y_wrap.to_numpy(), _reference_csr(rp, ci, vals, shape, x_wrap_np), rtol=1e-5, atol=1e-6)

    # Alias checks for ndarray, field, qd.tensor wrappers, and CSR value buffers.
    sq_rp = _upload(np.array([0, 1, 2, 3], np.int32))
    sq_ci = _upload(np.array([0, 1, 2], np.int32))
    sq_v = _upload(np.array([1.0, 2.0, 3.0], np.float32))
    sq = qd.linalg.SparseMatrix.from_csr(sq_rp, sq_ci, sq_v, shape=(3, 3))
    vec = qd.ndarray(qd.f32, shape=(3,))
    with pytest.raises(ValueError, match="alias input"):
        qd.matmul(sq, vec, out=vec)
    with pytest.raises(ValueError, match="alias input"):
        qd.matmul(sq, qd.Tensor(vec), out=vec)
    with pytest.raises(ValueError, match="alias sparse matrix"):
        qd.matmul(sq, vec, out=sq_v)
    with pytest.raises(ValueError, match="alias sparse matrix"):
        qd.matmul(sq, vec, out=qd.Tensor(sq_v))
    fld = qd.field(qd.f32, shape=(3,))
    with pytest.raises(ValueError, match="alias input"):
        qd.matmul(sq, fld, out=fld)
    vf = qd.Vector.field(2, qd.f32, shape=(3,))
    with pytest.raises(ValueError, match="alias input"):
        qd.matmul(sq, vf.get_scalar_field(0), out=vf.get_scalar_field(0))
    unplaced = qd.field(qd.f32)
    with pytest.raises(qd.QuadrantsRuntimeError, match="no allocation"):
        qd.matmul(sq, unplaced, out=fld)


@test_utils.test(arch=qd.cpu)
def test_from_csr_native_interoperability_errors(tmp_path):
    assert qd.matmul.__name__ == "matmul"
    assert qd.matmul.__doc__
    rp, ci, vals, shape = _sample_csr(np.float32)
    a = qd.linalg.SparseMatrix.from_csr(_upload(rp), _upload(ci), _upload(vals), shape=shape)
    native = qd.linalg.SparseMatrix(3, 4)

    for fn in (
        lambda: a + native,
        lambda: native + a,
        lambda: a - native,
        lambda: native - a,
        lambda: 2.0 * a,
        lambda: a * 2.0,
        lambda: a * native,
        lambda: native * a,
        lambda: a.transpose(),
        lambda: a @ qd.ndarray(qd.f32, shape=4),
        lambda: a @ qd.field(qd.f32, shape=4),
        lambda: a @ np.ones(4, np.float32),
        lambda: a.mmwrite(str(tmp_path / "unused.mtx")),
        lambda: a[0, 0],
        lambda: a.__setitem__((0, 0), 1.0),
    ):
        with pytest.raises(qd.QuadrantsRuntimeError):
            fn()

    with pytest.raises(qd.QuadrantsRuntimeError):
        a += native
    with pytest.raises(qd.QuadrantsRuntimeError):
        a -= native
    with pytest.raises(qd.QuadrantsRuntimeError):
        qd.linalg.SparseCG(a, np.ones(3, np.float32))
    solver = qd.linalg.SparseSolver()
    for method in (solver.compute, solver.analyze_pattern, solver.factorize):
        with pytest.raises(qd.QuadrantsRuntimeError):
            method(a)


@test_utils.test(arch=[qd.cpu, qd.metal, qd.cuda], debug=False)
def test_from_csr_release_invalid_shape_skips_write():
    rp, ci, vals, shape = _sample_csr(np.float32)
    a = qd.linalg.SparseMatrix.from_csr(_upload(rp), _upload(ci), _upload(vals), shape=shape)
    x = qd.ndarray(qd.f32, shape=(2, 2))
    y = qd.ndarray(qd.f32, shape=(3, 2))
    y.fill(-777.0)
    _apply_kernel(a, x, y)
    np.testing.assert_array_equal(y.to_numpy(), np.full((3, 2), -777.0, dtype=np.float32))
