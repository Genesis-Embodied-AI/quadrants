# type: ignore

from dataclasses import dataclass
from functools import reduce

import numpy as np

from quadrants._lib import core as _qd_core
from quadrants._tensor_wrapper import Tensor
from quadrants.lang._ndarray import Ndarray, ScalarNdarray
from quadrants.lang.exception import QuadrantsRuntimeError
from quadrants.lang.field import Field
from quadrants.lang.impl import get_runtime
from quadrants.lang.kernel_impl import func
from quadrants.linalg._sparse_matrix_kernel import (
    _KernelSparseMatrix,
    make_kernel_matrix,
    sparse_matmul,
)
from quadrants.types import f32


@dataclass(init=False, repr=False, eq=False)
class SparseMatrix:
    """Quadrants's Sparse Matrix class

    A sparse matrix allows the programmer to solve a large linear system.

    Args:
        n (int): the first dimension of a sparse matrix.
        m (int): the second dimension of a sparse matrix.
        sm (SparseMatrix): another sparse matrix that will be built from.
    """

    _kernel_data: _KernelSparseMatrix

    def __init__(self, n=None, m=None, sm=None, dtype=f32, storage_format="col_major"):
        self._kernel_cache = None
        self.dtype = dtype
        if sm is None:
            self.n = n
            self.m = m if m else n
            self.matrix = get_runtime().prog.create_sparse_matrix(n, m, dtype, storage_format)
        else:
            self.dtype = sm.get_data_type()
            self.n = sm.num_rows()
            self.m = sm.num_cols()
            self.matrix = sm

    @property
    def _kernel_data(self):
        if self._kernel_cache is None:
            self._kernel_cache = make_kernel_matrix(self.matrix)
        return self._kernel_cache

    @func(requires_top_level=True)
    def matmul(self, x: Tensor, out: Tensor):
        """Multiply into an existing tensor at kernel top level. Input and output must not overlap."""
        sparse_matmul(self._kernel_data, x, out)

    def __iadd__(self, other):
        """Addition operation for sparse matrix.

        Returns:
            The result sparse matrix of the addition.
        """
        assert (
            self.n == other.n and self.m == other.m
        ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
        self.matrix += other.matrix
        self._kernel_cache = None
        return self

    def __add__(self, other):
        """Addition operation for sparse matrix.

        Returns:
            The result sparse matrix of the addition.
        """
        assert (
            self.n == other.n and self.m == other.m
        ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
        sm = self.matrix + other.matrix
        return SparseMatrix(sm=sm)

    def __isub__(self, other):
        """Subtraction operation for sparse matrix.

        Returns:
             The result sparse matrix of the subtraction.
        """
        assert (
            self.n == other.n and self.m == other.m
        ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
        self.matrix -= other.matrix
        self._kernel_cache = None
        return self

    def __sub__(self, other):
        """Subtraction operation for sparse matrix.

        Returns:
             The result sparse matrix of the subtraction.
        """
        assert (
            self.n == other.n and self.m == other.m
        ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
        sm = self.matrix - other.matrix
        return SparseMatrix(sm=sm)

    def __mul__(self, other):
        """Sparse matrix's multiplication against real numbers or the hadamard product against another matrix

        Args:
            other (float or SparseMatrix): the other operand of multiplication.
        Returns:
            The result of multiplication.
        """
        if isinstance(other, float):
            sm = other * self.matrix
            return SparseMatrix(sm=sm)
        if isinstance(other, SparseMatrix):
            assert (
                self.n == other.n and self.m == other.m
            ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
            sm = self.matrix * other.matrix
            return SparseMatrix(sm=sm)

        return None

    def __rmul__(self, other):
        """Right scalar multiplication for sparse matrix.

        Args:
            other (float): the other operand of scalar multiplication.
        Returns:
            The result of multiplication.
        """
        if isinstance(other, float):
            sm = self.matrix * other
            return SparseMatrix(sm=sm)

        return None

    def transpose(self):
        """Sparse Matrix transpose.

        Returns:
            The transposed sparse mastrix.
        """
        sm = self.matrix.transpose()
        return SparseMatrix(sm=sm)

    def __matmul__(self, other):
        """Matrix multiplication.

        Args:
            other (SparseMatrix, Field, or numpy.array): the other sparse matrix of the multiplication.
        Returns:
            The result of matrix multiplication.
        """
        if isinstance(other, SparseMatrix):
            assert (
                self.m == other.n
            ), f"Dimension mismatch between sparse matrices ({self.n}, {self.m}) and ({other.n}, {other.m})"
            sm = self.matrix.matmul(other.matrix)
            return SparseMatrix(sm=sm)
        if isinstance(other, Field):
            assert (
                self.m == other.shape[0]
            ), f"Dimension mismatch between sparse matrix ({self.n}, {self.m}) and vector ({other.shape})"
            return self.matrix.mat_vec_mul(other.to_numpy())
        if isinstance(other, np.ndarray):
            assert (
                self.m == other.shape[0]
            ), f"Dimension mismatch between sparse matrix ({self.n}, {self.m}) and vector ({other.shape})"
            return self.matrix.mat_vec_mul(other)
        if isinstance(other, Ndarray):
            if get_runtime().prog.config().arch not in (_qd_core.Arch.x64, _qd_core.Arch.arm64, _qd_core.Arch.cuda):
                raise QuadrantsRuntimeError("Use SparseMatrix.matmul inside a kernel on this backend")
            if self.m != other.shape[0]:
                raise QuadrantsRuntimeError(
                    f"Dimension mismatch between sparse matrix ({self.n}, {self.m}) and vector ({other.shape})"
                )
            res = ScalarNdarray(dtype=other.dtype, arr_shape=(self.n,))
            self.matrix.spmv(get_runtime().prog, other.arr, res.arr)
            return res
        raise QuadrantsRuntimeError(
            f"Sparse matrix-matrix/vector multiplication does not support {type(other)} for now. Supported types are SparseMatrix, qd.field, and numpy ndarray."
        )

    def __getitem__(self, indices):
        return self.matrix.get_element(indices[0], indices[1])

    def __setitem__(self, indices, value):
        self.matrix.set_element(indices[0], indices[1], value)
        self._kernel_cache = None

    def __str__(self):
        """Python scope matrix print support."""
        return self.matrix.to_string()

    def __repr__(self):
        return self.matrix.to_string()

    @property
    def shape(self):
        """The shape of the sparse matrix."""
        return (self.n, self.m)

    def build_from_ndarray(self, ndarray):
        """Build the sparse matrix from a ndarray.

        Args:
            ndarray (Union[qd.ndarray, qd.Vector.ndarray, qd.Matrix.ndarray]): the ndarray to build the sparse matrix from.

        Raises:
            QuadrantsRuntimeError: If the input is not a ndarray or the length is not divisible by 3.

        Example::
            >>> N = 5
            >>> triplets = qd.Vector.ndarray(n=3, dtype=qd.f32, shape=10, layout=qd.Layout.AOS)
            >>> @qd.kernel
            >>> def fill(triplets: qd.types.ndarray()):
            >>>     for i in range(N):
            >>>        triplets[i] = qd.Vector([i, (i + 1) % N, i+1], dt=qd.f32)
            >>> fill(triplets)
            >>> A = qd.linalg.SparseMatrix(n=N, m=N, dtype=qd.f32)
            >>> A.build_from_ndarray(triplets)
            >>> print(A)
            [0, 1, 0, 0, 0]
            [0, 0, 2, 0, 0]
            [0, 0, 0, 3, 0]
            [0, 0, 0, 0, 4]
            [5, 0, 0, 0, 0]
        """
        if isinstance(ndarray, Ndarray):
            num_scalars = reduce(lambda x, y: x * y, ndarray.shape + ndarray.element_shape)
            if num_scalars % 3 != 0:
                raise QuadrantsRuntimeError("The number of ndarray elements must have a length that is divisible by 3.")
            if get_runtime().prog.config().arch in (_qd_core.Arch.x64, _qd_core.Arch.arm64, _qd_core.Arch.cuda):
                get_runtime().prog.make_sparse_matrix_from_ndarray(self.matrix, ndarray.arr)
            else:
                triplets = ndarray.to_numpy().reshape(-1, 3)
                rows, columns = triplets[:, 0], triplets[:, 1]
                if (
                    not np.all(np.isfinite(triplets))
                    or np.any(rows != np.floor(rows))
                    or np.any(columns != np.floor(columns))
                    or np.any(rows < 0)
                    or np.any(rows >= self.n)
                    or np.any(columns < 0)
                    or np.any(columns >= self.m)
                ):
                    raise ValueError("SparseMatrix.build_from_ndarray: invalid triplet indices or values")
                self.matrix.build_from_coo(
                    rows.astype(np.int32).tolist(), columns.astype(np.int32).tolist(), triplets[:, 2].tolist()
                )
            self._kernel_cache = None
        else:
            raise QuadrantsRuntimeError(
                "Sparse matrix only supports building from [qd.ndarray, qd.Vector.ndarray, qd.Matrix.ndarray]"
            )

    def mmwrite(self, filename):
        """Writes the sparse matrix to Matrix Market file-like target.

        Args:
            filename (str): the file name to write the sparse matrix to.
        """
        self.matrix.mmwrite(filename)


class SparseMatrixBuilder:
    """A python wrap around sparse matrix builder.

    Use this builder to fill the sparse matrix.

    Args:
        num_rows (int): the first dimension of a sparse matrix.
        num_cols (int): the second dimension of a sparse matrix.
        max_num_triplets (int): the maximum number of triplets.
        dtype (qd.dtype): the data type of the sparse matrix.
        storage_format (str): the storage format of the sparse matrix.
    """

    def __init__(
        self,
        num_rows=None,
        num_cols=None,
        max_num_triplets=0,
        dtype=f32,
        storage_format="col_major",
    ):
        self.num_rows = num_rows
        self.num_cols = num_cols if num_cols else num_rows
        self.dtype = dtype
        if num_rows is not None:
            quadrants_arch = get_runtime().prog.config().arch
            if quadrants_arch in [
                _qd_core.Arch.x64,
                _qd_core.Arch.arm64,
                _qd_core.Arch.cuda,
            ]:
                self.ptr = _qd_core.SparseMatrixBuilder(
                    num_rows,
                    num_cols,
                    max_num_triplets,
                    dtype,
                    storage_format,
                )
                self.ptr.create_ndarray(get_runtime().prog)
            else:
                raise QuadrantsRuntimeError("SparseMatrix only supports CPU and CUDA for now.")

    def _get_addr(self):
        """Get the address of the sparse matrix"""
        return self.ptr.get_addr()

    def _get_ndarray_addr(self):
        """Get the address of the ndarray"""
        return self.ptr.get_ndarray_data_ptr()

    def print_triplets(self):
        """Print the triplets stored in the builder"""
        quadrants_arch = get_runtime().prog.config().arch
        if quadrants_arch in [_qd_core.Arch.x64, _qd_core.Arch.arm64]:
            self.ptr.print_triplets_eigen()
        elif quadrants_arch == _qd_core.Arch.cuda:
            self.ptr.print_triplets_cuda()

    def build(self, dtype=f32, _format="CSR"):
        """Create a sparse matrix using the triplets"""
        quadrants_arch = get_runtime().prog.config().arch
        if quadrants_arch in [_qd_core.Arch.x64, _qd_core.Arch.arm64]:
            sm = self.ptr.build()
            return SparseMatrix(sm=sm, dtype=self.dtype)
        if quadrants_arch == _qd_core.Arch.cuda:
            if self.dtype != f32:
                raise QuadrantsRuntimeError("CUDA sparse matrix only supports f32.")
            sm = self.ptr.build_cuda()
            return SparseMatrix(sm=sm, dtype=self.dtype)
        raise QuadrantsRuntimeError("Sparse matrix only supports CPU and CUDA backends.")

    def __del__(self):
        if get_runtime() is not None and get_runtime().prog is not None:
            self.ptr.delete_ndarray(get_runtime().prog)


__all__ = ["SparseMatrix", "SparseMatrixBuilder"]
