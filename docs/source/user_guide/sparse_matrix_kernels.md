# Sparse matrix multiplication inside kernels

`qd.linalg.SparseMatrix` can multiply a dense tensor at the top level of a Quadrants kernel:

```python
@qd.kernel
def apply(A: qd.linalg.SparseMatrix, x: qd.Tensor, y: qd.Tensor):
    qd.matmul(A, x, out=y)
    for i, j in y:
        y[i, j] += 1.0
```

`qd.matmul(A, x, out=y)` writes directly into `y` on the selected device. It does not allocate an output or return a temporary. Call it at kernel top level, not inside a parallel loop. Existing Python-side `A @ x` retains its native CPU/CUDA behavior. The kernel implementation is written in Quadrants; it does not call cuSPARSE (NVIDIA's CUDA sparse linear algebra library) or execute the multiplication on the host.

Input and output may be scalar ndarrays or scalar fields, passed through [`qd.Tensor`](tensor.md). Both must have the matrix's value type (`f32`, or `f64` where native construction and the device support it). CUDA's existing native matrix currently supports `f32`. Vector shapes are `(A.shape[1],)` and `(A.shape[0],)`. Dense matrix shapes are `(A.shape[1], K)` and `(A.shape[0], K)`. Input and output storage must not overlap. Automatic differentiation is not supported. In debug mode, incompatible dimensions raise an assertion; in release mode, the output is left untouched.

## Storage and ownership

The matrix owns its storage in Compressed Sparse Row (CSR) format (row offsets, column indices, and nonzero values), so users do not need to provide or maintain separate CSR arrays.

- On CUDA, kernels use ndarray views of the existing cuSPARSE-owned device buffers. Creating these views copies no matrix data, either to the host or to another device allocation. The matrix continues to own the underlying device buffers. Empty native matrices have no CSR buffers, so zero-filled device storage represents that special case.
- On Metal, Vulkan, and other backends without native sparse support, the matrix owns its CSR buffers directly on the selected device. Assembly and multiplication operate on those buffers. There is no host-resident copy of the matrix contents.
- On CPU, the existing Eigen (C++ linear algebra library) sparse matrix remains authoritative. Its row-major or column-major storage is converted into a cached CPU CSR execution copy. CPU memory is the active device's memory in this case.

Changing the dense input requires no sparse-data preparation. Edits made through `SparseMatrix` methods invalidate the CPU copy or CUDA views, so a new kernel invocation sees the new matrix state; mutating the underlying backend matrix directly bypasses this tracking. Do not mutate a matrix concurrently with a kernel using it. `SparseMatrix` is mutable and unhashable, so it cannot be used as a dictionary key or set member.

This does not change the construction algorithms used by `qd.linalg.SparseMatrixBuilder` (Quadrants's `(row, column, value)` triplet-based sparse matrix builder on CPU and CUDA). In particular, this feature does not promise that the existing CUDA builder performs all of its setup on the device.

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

Host element assignment/readback, native sparse arithmetic, sparse linear solvers, and `SparseMatrixBuilder` assembly are not added to these backends. Use device triplet assembly and kernel multiplication. This operation does not promise automatic fusion with adjacent loops.
