"""Matrix-owned and borrowed CSR device storage for sparse matrices."""

import numbers

from quadrants.lang._ndarray import ScalarNdarray
from quadrants.lang.exception import QuadrantsRuntimeError
from quadrants.lang.impl import current_cfg, static
from quadrants.lang.kernel_impl import func, kernel
from quadrants.lang.misc import loop_config
from quadrants.lang.ops import atomic_add, cast
from quadrants.linalg._sparse_matrix_kernel import (
    _KernelSparseMatrix,
    get_max_elements_for_dtype,
)
from quadrants.types import f32, f64, i32
from quadrants.types.ndarray_type import NDArray


def _check_csr_array(array, dtypes, name):
    if not isinstance(array, ScalarNdarray) or array.dtype not in dtypes:
        expected = " or ".join(str(dt) for dt in dtypes)
        raise TypeError(f"SparseMatrix.from_csr: {name} must be a scalar {expected} Quadrants ndarray of rank 1")
    shape = array.shape
    if shape is None or len(shape) != 1:
        expected = " or ".join(str(dt) for dt in dtypes)
        raise TypeError(f"SparseMatrix.from_csr: {name} must be a scalar {expected} Quadrants ndarray of rank 1")
    if shape[0] <= 0 or shape[0] > get_max_elements_for_dtype(array.dtype):
        raise ValueError(f"SparseMatrix.from_csr: {name} must have positive length and fit within 2**31 - 1 bytes")


@func
def _triplet(t: NDArray, i, component):
    # Keep mutually exclusive static branches: each array layout needs different indexing in Quadrants.
    # pylint: disable=no-else-return
    if static(len(t.element_shape()) == 1):  # pyright: ignore[reportAttributeAccessIssue]
        return t[i][component]
    elif static(len(t.shape) == 2):  # pyright: ignore[reportAttributeAccessIssue]
        return t[i, component]
    else:
        return t[3 * i + component]


@kernel
def _assemble(
    matrix: _KernelSparseMatrix,
    triplets: NDArray,
    count: i32,  # pyright: ignore[reportInvalidTypeForm]
    cursor: NDArray[i32, 1],
):
    for row in range(matrix.rows + 1):
        matrix.row_offsets[row] = 0
    for i in range(count):
        row = cast(_triplet(triplets, i, 0), i32)
        column = cast(_triplet(triplets, i, 1), i32)
        valid = (
            0 <= row < matrix.rows
            and 0 <= column < matrix.columns
            and _triplet(triplets, i, 0) == row
            and _triplet(triplets, i, 1) == column
        )
        if static(current_cfg().debug):
            assert valid, "SparseMatrix.build_from_ndarray: triplet index out of bounds"
        if valid:
            atomic_add(matrix.row_offsets[row + 1], 1)
    # Prefix the per-row counts on the device. This serial pass favors small/medium solver matrices.
    total = 0
    loop_config(serialize=True)
    for row in range(matrix.rows):
        next_count = matrix.row_offsets[row + 1]
        cursor[row] = total
        matrix.row_offsets[row] = total
        total += next_count
    matrix.row_offsets[matrix.rows] = total
    for i in range(count):
        row = cast(_triplet(triplets, i, 0), i32)
        column = cast(_triplet(triplets, i, 1), i32)
        if (
            0 <= row < matrix.rows
            and 0 <= column < matrix.columns
            and _triplet(triplets, i, 0) == row
            and _triplet(triplets, i, 1) == column
        ):
            slot = atomic_add(cursor[row], 1)
            matrix.column_indices[slot] = column
            matrix.values[slot] = _triplet(triplets, i, 2)


class _DeviceSparseMatrix:
    """Stores CSR buffers as Quadrants ndarrays on the active device; there is no host copy of matrix contents."""

    def __init__(self, rows, columns, dtype):
        if dtype not in (f32, f64):
            raise ValueError("SparseMatrix supports f32 and f64 values")
        self.rows, self.columns, self.dtype = rows, columns, dtype
        self._borrowed = False
        self.kernel_data = self._allocate(1)

    @classmethod
    def from_csr(cls, row_ptr, col_idx, values, *, shape):
        if not isinstance(shape, tuple) or len(shape) != 2:
            raise ValueError("SparseMatrix.from_csr: shape must be a tuple of two positive integers")
        _check_csr_array(values, (f32, f64), "values")
        max_elements = get_max_elements_for_dtype(values.dtype)
        row_limit = min(max_elements, get_max_elements_for_dtype(i32) - 1)
        for name, dimension, limit in (("rows", shape[0], row_limit), ("columns", shape[1], max_elements)):
            if isinstance(dimension, bool) or not isinstance(dimension, numbers.Integral):
                raise TypeError(f"SparseMatrix.from_csr: {name} must be an integer")
            if not 0 < int(dimension) <= limit:
                raise ValueError(
                    f"SparseMatrix.from_csr: {name} must be positive and fit within signed i32 byte addressing"
                )
        rows, columns = int(shape[0]), int(shape[1])
        _check_csr_array(row_ptr, (i32,), "row_ptr")
        _check_csr_array(col_idx, (i32,), "col_idx")
        if row_ptr.shape[0] != rows + 1:
            raise ValueError("SparseMatrix.from_csr: row_ptr must contain rows + 1 entries")
        if col_idx.shape != values.shape:
            raise ValueError("SparseMatrix.from_csr: col_idx and values must have equal capacity")

        instance = cls.__new__(cls)
        instance.rows = rows
        instance.columns = columns
        instance.dtype = values.dtype
        instance._borrowed = True
        instance.kernel_data = _KernelSparseMatrix(
            row_ptr,  # pyright: ignore[reportArgumentType]
            col_idx,  # pyright: ignore[reportArgumentType]
            values,
            rows,
            columns,
        )
        return instance

    def _allocate(self, capacity):
        return _KernelSparseMatrix(
            ScalarNdarray(i32, (self.rows + 1,)),  # pyright: ignore[reportArgumentType]
            ScalarNdarray(i32, (max(1, capacity),)),  # pyright: ignore[reportArgumentType]
            ScalarNdarray(self.dtype, (max(1, capacity),)),
            self.rows,
            self.columns,
        )

    def num_rows(self):
        return self.rows

    def num_cols(self):
        return self.columns

    def get_data_type(self):
        return self.dtype

    def build_from_ndarray(self, triplets):
        if self._borrowed:
            raise QuadrantsRuntimeError(
                "SparseMatrix.build_from_ndarray is not supported on borrowed CSR matrices; update the CSR buffers directly."
            )
        if triplets.dtype != self.dtype:
            raise TypeError("SparseMatrix.build_from_ndarray: triplets must match the matrix dtype")
        if triplets.element_shape == (3,) and len(triplets.shape) == 1:
            count = triplets.shape[0]
        elif not triplets.element_shape and len(triplets.shape) == 2 and triplets.shape[1] == 3:
            count = triplets.shape[0]
        elif not triplets.element_shape and len(triplets.shape) == 1 and triplets.shape[0] % 3 == 0:
            count = triplets.shape[0] // 3
        else:
            raise ValueError("SparseMatrix.build_from_ndarray requires scalar (N, 3), flat triplets, or vec3 arrays")
        data = self._allocate(count)
        cursor = ScalarNdarray(i32, (self.rows,))
        _assemble(data, triplets, count, cursor)
        self.kernel_data = data

    def set_element(self, row, column, value):
        raise QuadrantsRuntimeError("Use build_from_ndarray or mutate values directly on a device SparseMatrix")

    def get_element(self, row, column):
        raise QuadrantsRuntimeError("Read a device SparseMatrix through a kernel or its CSR buffers")

    def to_string(self):
        storage = "borrowed-csr" if self._borrowed else "device-owned"
        return f"SparseMatrix({self.rows}, {self.columns}, dtype={self.dtype}, {storage})"
