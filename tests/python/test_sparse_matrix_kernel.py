import numpy as np
import pytest

import quadrants as qd

from tests.helpers import test_utils


def make_matrix(dense, dtype=qd.f32, storage_format="col_major"):
    rows, columns = np.nonzero(dense)
    if qd.lang.impl.current_cfg().arch in (qd.cpu, qd.cuda):
        builder = qd.linalg.SparseMatrixBuilder(
            *dense.shape, max_num_triplets=max(1, len(rows)), dtype=dtype, storage_format=storage_format
        )
        triplets = qd.ndarray(dtype, shape=(max(1, len(rows)), 3))
        data = np.zeros(triplets.shape, dtype=np.float64 if dtype == qd.f64 else np.float32)
        for i, (row, column) in enumerate(zip(rows, columns)):
            data[i] = row, column, dense[row, column]
        triplets.from_numpy(data)

        @qd.kernel
        def fill(b: qd.types.sparse_matrix_builder(), t: qd.types.NDArray, count: qd.i32):
            for i in range(count):
                b[qd.cast(t[i, 0], qd.i32), qd.cast(t[i, 1], qd.i32)] += t[i, 2]

        fill(builder, triplets, len(rows))
        return builder.build()
    matrix = qd.linalg.SparseMatrix(*dense.shape, dtype=dtype, storage_format=storage_format)
    triplets = qd.ndarray(dtype, shape=(max(1, len(rows)), 3))
    data = np.zeros(triplets.shape, dtype=np.float64 if dtype == qd.f64 else np.float32)
    for i, (row, column) in enumerate(zip(rows, columns)):
        data[i] = row, column, dense[row, column]
    triplets.from_numpy(data)
    matrix.build_from_ndarray(triplets)
    return matrix


@pytest.mark.parametrize("width", [None, 1, 3])
@pytest.mark.parametrize("storage_format", ["row_major", "col_major"])
@pytest.mark.parametrize("use_field", [False, True])
@test_utils.test()
def test_native_matrix_kernel_sequence(width, storage_format, use_field):
    dense = np.array([[2, 0, -1, 0], [0, 0, 0, 0], [0, 3, 0, 4]], dtype=np.float32)
    matrix = make_matrix(dense, storage_format=storage_format)
    factory = qd.field if use_field else qd.ndarray
    x_shape = (4,) if width is None else (4, width)
    y_shape = (3,) if width is None else (3, width)
    x = factory(qd.f32, shape=x_shape)
    y = factory(qd.f32, shape=y_shape)
    z = factory(qd.f32, shape=y_shape)
    data = np.arange(np.prod(x_shape), dtype=np.float32).reshape(x_shape)
    x.from_numpy(data)

    @qd.kernel(fastcache=True)
    def run(a: qd.linalg.SparseMatrix, b: qd.Tensor, out: qd.Tensor, result: qd.Tensor):
        qd.matmul(a, b, out=out)
        for I in qd.grouped(result):
            result[I] = out[I] + 1

    run(matrix, x, y, z)
    np.testing.assert_allclose(z.to_numpy(), dense @ data + 1)
    cached = matrix._kernel_cache
    x.from_numpy(data + 2)
    run(matrix, x, y, z)
    np.testing.assert_allclose(z.to_numpy(), dense @ (data + 2) + 1)
    assert matrix._kernel_cache is cached
    assert matrix.matrix is not None


@test_utils.test(arch=qd.cpu)
def test_native_matrix_kernel_refresh_after_edits():
    a = make_matrix(np.eye(3, dtype=np.float32))
    b = make_matrix(np.eye(3, dtype=np.float32))
    x = qd.ndarray(qd.f32, shape=3)
    y = qd.ndarray(qd.f32, shape=3)
    x.from_numpy(np.array([1, 2, 3], dtype=np.float32))

    @qd.kernel(fastcache=True)
    def run(matrix: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(matrix, x, out=y)

    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [1, 2, 3])
    a[0, 2] = 5
    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [16, 2, 3])
    a += b
    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [17, 4, 6])
    a -= b
    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [16, 2, 3])
    # A different matrix of the same type must not reuse the previous matrix's native data.
    run(b, x, y)
    np.testing.assert_allclose(y.to_numpy(), [1, 2, 3])
    triplets = qd.ndarray(qd.f32, shape=(1, 3))
    triplets.from_numpy(np.array([[1, 0, 7]], dtype=np.float32))
    a.build_from_ndarray(triplets)
    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [0, 7, 0])


@test_utils.test(arch=qd.cpu)
def test_native_matrix_kernel_f64_arithmetic_result():
    a = make_matrix(np.array([[1.00000000001, 0], [0, -3.5]]), dtype=qd.f64)
    a = a.transpose() + a
    x = qd.ndarray(qd.f64, shape=2)
    y = qd.ndarray(qd.f64, shape=2)
    x.from_numpy(np.array([1.0, 2.0]))

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [2.00000000002, -14], rtol=1e-13)


@test_utils.test()
def test_native_empty_matrix_kernel():
    a = qd.linalg.SparseMatrix(3, 2)
    x = qd.ndarray(qd.f32, shape=2)
    y = qd.ndarray(qd.f32, shape=3)
    x.fill(5)
    y.fill(9)

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    run(a, x, y)
    np.testing.assert_array_equal(y.to_numpy(), np.zeros(3))


@pytest.mark.parametrize("bad_dtype", [True, False])
@test_utils.test(arch=qd.cpu)
def test_native_matrix_kernel_bad_type(bad_dtype):
    a = make_matrix(np.eye(2, dtype=np.float32))
    x = qd.ndarray(qd.i32 if bad_dtype else qd.f32, shape=2 if bad_dtype else (2, 1, 1))
    y = qd.ndarray(qd.f32, shape=2)

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    with pytest.raises(qd.QuadrantsTypeError, match="same f32 or f64 dtype|rank 1"):
        run(a, x, y)


@test_utils.test(arch=qd.cpu, debug=True)
def test_native_matrix_kernel_bad_shape():
    a = make_matrix(np.eye(3, dtype=np.float32))
    x = qd.ndarray(qd.f32, shape=2)
    y = qd.ndarray(qd.f32, shape=3)

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    with pytest.raises(qd.QuadrantsAssertionError, match="incompatible input or output shape"):
        run(a, x, y)


@test_utils.test(arch=qd.cpu)
def test_native_matrix_kernel_rejects_autodiff():
    a = make_matrix(np.eye(2, dtype=np.float32))
    x = qd.ndarray(qd.f32, shape=2, needs_grad=True)
    y = qd.ndarray(qd.f32, shape=2, needs_grad=True)

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    with pytest.raises(qd.QuadrantsCompilationError, match="forward execution only"):
        run.grad(a, x, y)


@test_utils.test(exclude=[qd.cpu, qd.cuda])
def test_portable_native_matrix_rejects_host_device_spmv():
    a = make_matrix(np.eye(2, dtype=np.float32))
    x = qd.ndarray(qd.f32, shape=2)
    with pytest.raises(qd.QuadrantsRuntimeError, match="inside a kernel"):
        a @ x


@test_utils.test(arch=qd.cuda)
def test_cuda_kernel_views_share_native_storage():
    a = make_matrix(np.diag(np.array([2, 3], dtype=np.float32)))
    x = qd.ndarray(qd.f32, shape=2)
    y = qd.ndarray(qd.f32, shape=2)
    x.fill(1)

    @qd.kernel
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    run(a, x, y)
    np.testing.assert_array_equal(y.to_numpy(), [2, 3])
    # Mutating the test-only view must be visible to cuSPARSE itself: a copied mirror would fail this check.
    a._kernel_data.values.fill(5)
    np.testing.assert_array_equal((a @ x).to_numpy(), [5, 5])
    a._kernel_cache = None
    run(a, x, y)
    np.testing.assert_array_equal(y.to_numpy(), [5, 5])


@pytest.mark.parametrize("layout", ["flat", "matrix", "vector"])
@test_utils.test()
def test_device_assembly_without_host_staging(layout, monkeypatch):
    from quadrants.lang._ndarray import ScalarNdarray
    from quadrants.linalg._sparse_matrix_device import _DeviceSparseMatrix

    # Exercise the portable storage implementation on every backend, including CPU CI.
    a = qd.linalg.SparseMatrix(sm=_DeviceSparseMatrix(3, 4, qd.f32))
    if layout == "vector":
        triplets = qd.Vector.ndarray(3, qd.f32, shape=4)
    else:
        triplets = qd.ndarray(qd.f32, shape=12 if layout == "flat" else (4, 3))
    data = np.array([[2, 3, 4], [0, 0, 2], [0, 0, -1], [2, 1, 3]], dtype=np.float32)
    triplets.from_numpy(data.ravel() if layout == "flat" else data)
    x = qd.ndarray(qd.f32, shape=4)
    y = qd.ndarray(qd.f32, shape=3)
    x.from_numpy(np.array([1, 2, 3, 4], dtype=np.float32))

    @qd.kernel(fastcache=True)
    def run(a: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
        qd.matmul(a, x, out=y)

    def reject_host_copy(*args, **kwargs):
        raise AssertionError("device sparse assembly/multiplication must not stage through numpy")

    with monkeypatch.context() as patch:
        patch.setattr(type(triplets), "to_numpy", reject_host_copy)
        patch.setattr(ScalarNdarray, "from_numpy", reject_host_copy)
        a.build_from_ndarray(triplets)
        run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [1, 0, 22])
    # Rebuilding changes both values and row populations, without changing the compiled call site.
    data = np.array([[1, 0, 3], [1, 1, 4], [1, 2, 5], [1, 3, 6]], dtype=np.float32)
    triplets.from_numpy(data.ravel() if layout == "flat" else data)
    a.build_from_ndarray(triplets)
    run(a, x, y)
    np.testing.assert_allclose(y.to_numpy(), [0, 50, 0])
