# Sparse matrix multiplication inside kernels

A native `qd.linalg.SparseMatrix` can multiply a dense tensor at the top level of a Quadrants kernel:

```python
import quadrants as qd

qd.init()
A = qd.linalg.SparseMatrix(3, 3)
A[0, 0] = 2.0
A[1, 2] = -1.0

x = qd.ndarray(qd.f32, shape=(3, 2))
y = qd.ndarray(qd.f32, shape=(3, 2))

@qd.kernel
def apply(A: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
    A.matmul(x, out=y)
    for i, j in y:
        y[i, j] += 1.0

apply(A, x, y)
```

The construction above uses native element assignment, available on CPU and the host-owned fallback backends.
On CUDA, construct `A` with the existing `SparseMatrixBuilder`. The multiplication call is the same.

`A.matmul(x, out=y)` writes its result immediately into `y`. It does not allocate an output or return a temporary.
It can be followed by other top-level loops. It must not be placed inside a parallel loop. Existing Python-side
`A @ x` keeps its existing behavior and backend restrictions.

Input and output may be scalar ndarrays or scalar fields, passed through `qd.Tensor`. Both must have the matrix's
value type (`f32`, or `f64` where native construction and the device support it). CUDA's existing native matrix
currently supports `f32`. A vector input has shape `(A.shape[1],)` and output `(A.shape[0],)`. A dense matrix input
has shape `(A.shape[1], K)` and output `(A.shape[0], K)`. Input and output storage must not overlap. The operation
supports forward execution, not automatic differentiation.

## Native ownership and copies

The matrix keeps its existing native storage. CPU matrices use Eigen; CUDA matrices use cuSPARSE. Kernel execution
uses a private CSR copy owned by the matrix. CSR stores row offsets, column indices, and nonzero values.
Users do not provide these arrays or maintain a second matrix.

The first kernel invocation exports native data and uploads it to Quadrants-owned arrays on the active backend.
CUDA currently stages this copy through host memory. Later invocations reuse the arrays. Changing the dense input
requires no sparse-data copy. Python-side matrix assignment, `+=`, `-=`, or `build_from_ndarray` invalidates the
copy; the next invocation refreshes it, including when the number of stored entries changes. New matrices returned
by arithmetic or transpose acquire their own copy. Direct mutation through the internal `.matrix` object is not
tracked; use the public matrix methods. Do not edit a matrix concurrently with a kernel using it.

This adds storage and a setup cost proportional to the number of stored entries. It does not add cuSPARSE calls to
kernel execution or promise fusion with adjacent loops. The portable multiplication is written in Quadrants and is
compiled by the selected backend.

## Backends without native sparse execution

On backends other than CPU and CUDA, `SparseMatrix` owns a host Eigen matrix. Populate it with element assignment
or `build_from_ndarray`; the latter downloads triplets before constructing the native matrix. For example:

```python
import numpy as np

triplets = qd.ndarray(qd.f32, shape=(2, 3))
triplets.from_numpy(np.array([[0, 0, 2], [1, 2, -1]], dtype=np.float32))
A = qd.linalg.SparseMatrix(3, 3)
A.build_from_ndarray(triplets)
```

Each triplet contains a row index, a column index, and a value. Repeated coordinates are summed. Native sparse
factorization and device-side `SparseMatrixBuilder` assembly are not added to these backends by this feature.
Kernel multiplication uses the same portable implementation. In debug mode, incompatible dimensions raise an
assertion; in release mode, the operation leaves the output untouched instead of accessing incompatible storage.
