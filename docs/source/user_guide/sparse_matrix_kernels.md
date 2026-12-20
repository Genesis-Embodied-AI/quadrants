# Sparse matrix multiplication

`qd.linalg.SparseMatrix` can multiply a dense tensor from Python or at the top level of a Quadrants kernel:

```python
@qd.kernel
def apply(A: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
    qd.matmul(A, x, out=y)
    for i, j in y:
        y[i, j] += 1.0
```

`qd.matmul(A, x, out=y)` writes directly into `y` on the selected device. From Python, it returns `y` after launching the multiplication (`out=` is keyword-only on the host). Inside a kernel, call it at kernel top level, not inside a parallel loop. Existing Python-side `A @ x` retains its native CPU/CUDA behavior for native matrices. The kernel implementation is written in Quadrants; it does not call cuSPARSE (NVIDIA's CUDA sparse linear algebra library) or execute the multiplication on the host.

Input and output may be scalar ndarrays or scalar fields, passed through [`qd.Tensor`](tensor.md). Both must have the matrix's value type (`f32`, or `f64` where the construction path and device support it; CUDA's existing native matrix currently supports `f32`, while matrices constructed from caller-provided buffers support `f32` and `f64` on any `f64`-capable device). Vector shapes are `(A.shape[1],)` and `(A.shape[0],)`. Dense matrix shapes are `(A.shape[1], K)` and `(A.shape[0], K)`. Input and output storage must not overlap. First-order reverse-mode automatic differentiation is supported; see [Differentiating sparse matrix multiplication](#differentiating-sparse-matrix-multiplication) below. Host calls raise on incompatible shapes, dtypes, or aliased storage; inside a kernel, incompatible dimensions raise an assertion in debug mode and leave the output untouched in release mode.

## Storage and ownership

Kernel multiplication reads Compressed Sparse Row (CSR) arrays (row offsets, column indices, and nonzero values). You can either let `SparseMatrix` manage its own storage or borrow your own CSR ndarrays directly via `SparseMatrix.from_csr`:

- With `SparseMatrix.from_csr(row_ptr, col_idx, values, shape=(M, N))` (for `M` rows and `N` columns), the matrix borrows three rank-1 Quadrants ndarrays directly on the active device across all backends (CPU, CUDA, Metal, Vulkan, and AMDGPU) with no copy.
- On CUDA, native matrices created via `SparseMatrixBuilder` (Quadrants's `(row, column, value)` triplet-based sparse matrix builder on CPU and CUDA) use ndarray views of the existing cuSPARSE-owned device buffers. Creating these views copies no matrix data, either to the host or to another device allocation. The matrix continues to own the underlying device buffers. Empty native matrices have no CSR buffers, so zero-filled device storage represents that special case.
- On Metal, Vulkan, and other backends without native sparse support, `SparseMatrix(n, m)` owns its CSR buffers directly on the selected device. Assembly and multiplication operate on those buffers. There is no host-resident copy of the matrix contents.
- On CPU, the existing Eigen (C++ linear algebra library) sparse matrix remains authoritative for native matrices. Its row-major or column-major storage is converted into a cached CPU CSR execution copy. CPU memory is the active device's memory in this case.

Changing the dense input requires no sparse-data preparation. Edits made through `SparseMatrix` methods invalidate the CPU copy or CUDA views, so a new kernel invocation sees the new matrix state; mutating the underlying backend matrix directly bypasses this tracking. Do not mutate a matrix concurrently with a kernel using it. `SparseMatrix` is mutable and unhashable, so it cannot be used as a dictionary key or set member.

This does not change the construction algorithms used by `qd.linalg.SparseMatrixBuilder`. In particular, this feature does not promise that the existing CUDA builder performs all of its setup on the device.

## Borrowing CSR buffers with `SparseMatrix.from_csr`

If your sparse data already lives in CSR ndarrays, construct a device-backed `SparseMatrix` without copying or converting through triplets:

```python
A = qd.linalg.SparseMatrix.from_csr(row_ptr, col_idx, values, shape=(M, N))
qd.matmul(A, X, out=Y)
```

`row_ptr` and `col_idx` must be rank-1 `i32` ndarrays, and `values` must be a rank-1 `f32` or `f64` ndarray with the same capacity as `col_idx`. `row_ptr` must have length `M + 1`, start at zero, be nondecreasing, and end within `values.shape[0]`; only the first `row_ptr[M]` entries are read, so larger preallocated capacities are supported. Active column indices must lie in `[0, N)`. Empty rows and unsorted columns are supported, and duplicate entries accumulate in stored order during forward execution. Dimensions and buffer sizes must be positive and fit within `2**31 - 1` bytes.

On device-backed matrices (created with `from_csr` or on backends without a native sparse library), read-only Python properties `A.row_ptr`, `A.col_idx`, and `A.values` expose the underlying CSR ndarrays directly. Updating the borrowed `values` ndarray (or `row_ptr` and `col_idx` within the allocated capacity) from a kernel takes effect immediately on the next `qd.matmul` call without rebuilding or synchronizing with the host.

Native CPU/CUDA sparse arithmetic (`+`, `-`, `*`, `transpose`), `mmwrite` (Matrix Market file export), `A @ x`, `SparseSolver` (direct sparse linear solver), and `SparseCG` (conjugate-gradient sparse linear solver) are not supported on device-backed CSR matrices and raise `QuadrantsRuntimeError`.

## Device assembly without a native sparse library

On Metal and Vulkan, construct the same `SparseMatrix` class and populate it from device triplets:

```python
A = qd.linalg.SparseMatrix(3, 3)
triplets = qd.ndarray(qd.f32, shape=(2, 3))

@qd.kernel
def assemble(t: qd.Tensor):
    t[0, 0], t[0, 1], t[0, 2] = 0.0, 0.0, 2.0
    t[1, 0], t[1, 1], t[1, 2] = 1.0, 2.0, -1.0

assemble(triplets)
A.build_from_ndarray(triplets)
```

Each triplet contains a row index, column index, and value. Scalar `(N, 3)` ndarrays, flat ndarrays of `3 * N` scalars, and 1-D 3-element vector ndarrays (`qd.Vector.ndarray(3, dtype, shape=N)`) are accepted. The matrix allocates its own buffers and builds CSR storage directly on the device without downloading triplets to the host. Row offset computation is serial, so assembly performance for very large matrices is not optimized. Duplicate coordinates are retained and contribute additively during multiplication, and stored entry order within a row is not deterministic.

The triplet value type must match the matrix. Indices must be integral and within bounds. In debug mode, invalid indices raise an assertion; in release mode, they are skipped. Rebuilding replaces the matrix's device storage. Changes to the source triplets after construction do not change the matrix; call `build_from_ndarray` again.

Host element assignment/readback, native sparse arithmetic, sparse linear solvers, and `SparseMatrixBuilder` assembly are not added to these backends. Use device triplet assembly, `SparseMatrix.from_csr`, and `qd.matmul`. This operation does not promise automatic fusion with adjacent loops.

## Differentiating sparse matrix multiplication

`qd.matmul(A, x, out=y)` supports first-order reverse-mode automatic differentiation through an enclosing kernel's `.grad()` method or through `qd.ad.Tape` (Quadrants's backward-pass recorder; see [autodiff](autodiff.md)). Enable `ad_stack_experimental_enabled=True` in `qd.init()` to activate the adstack (Quadrants's dynamic-loop replay stack used by reverse-mode automatic differentiation). Reverse-mode differentiation is supported on CPU, CUDA, AMDGPU, and Metal (excluding Vulkan, matching ndarray autodiff support), with `f64` gradients available on `f64`-capable backends.

- **Dense input gradients (`x.grad`)** work for any `SparseMatrix` (native, device-assembled, or `from_csr`), for both 1-D vectors and 2-D matrices, and for both scalar ndarrays and scalar fields (`f32` or `f64` where supported).
- **Sparse value gradients (`values.grad`)** work when `A` borrows a differentiable `values` ndarray via `SparseMatrix.from_csr(row_ptr, col_idx, values, shape=(M, N))` with `needs_grad=True`:

```python
values = qd.ndarray(qd.f32, capacity, needs_grad=True)
X = qd.ndarray(qd.f32, (N, K), needs_grad=True)
Y = qd.ndarray(qd.f32, (M, K), needs_grad=True)
# Populate row_ptr, col_idx, values, and X before multiplying.
A = qd.linalg.SparseMatrix.from_csr(row_ptr, col_idx, values, shape=(M, N))

@qd.kernel
def multiply(A: qd.linalg.SparseMatrix, X: qd.Tensor, Y: qd.Tensor):
    qd.matmul(A, X, out=Y)

multiply(A, X, Y)
values.grad.fill(0)
X.grad.fill(0)
Y.grad.fill(1)  # Differentiate the sum of all output elements.
multiply.grad(A, X, Y)
```

For an output adjoint (reverse-mode gradient) `G`, the reverse pass adds `A.T @ G` to `X.grad`. When `values` has `needs_grad=True`, each active stored entry `k` in row `row` receives the dot product of `G[row, :]` with `X[col_idx[k], :]` (or `G[row] * X[col_idx[k]]` for 1-D vectors). In reverse mode, entries accumulate in parallel via atomic addition, so floating-point summation order across duplicate or same-row entries is not fixed. Duplicate entries receive separate coefficient gradients, including entries whose coefficient is zero; unused capacity past `row_ptr[M]` receives no contribution. Row offsets, column indices, and dimensions are discrete metadata. Input adjoints accumulate, and the output adjoint is consumed by the reverse pass. Forward-mode differentiation (`qd.ad.FwdMode`) is not supported.

Host calls `qd.matmul(A, X, out=Y)` also participate in `qd.ad.Tape` recording. Clear ndarray adjoints explicitly with `array.grad.fill(0)` before each independent training iteration; `Tape` automatically clears field adjoints when its loss is a field. Keep input coefficients, dense inputs, and CSR topology unchanged until the associated reverse pass finishes, because `Tape` retains arguments without copying their contents. For a recurrent computation, retain a separate state and intermediate output for each timestep. Buffers and topology can be updated between completed forward/backward cycles. See [autodiff](autodiff.md) for loss construction and general mutation rules.
