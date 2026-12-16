"""Matrix-owned device storage for backends without a native sparse library."""

from quadrants.lang._ndarray import ScalarNdarray
from quadrants.lang.exception import QuadrantsRuntimeError
from quadrants.lang.impl import current_cfg, static
from quadrants.lang.kernel_impl import func, kernel
from quadrants.lang.misc import loop_config
from quadrants.lang.ops import atomic_add, cast
from quadrants.linalg._sparse_matrix_kernel import _KernelSparseMatrix
from quadrants.types import f32, f64, i32
from quadrants.types.ndarray_type import NDArray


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
    """Owns CSR buffers on the active device; there is no host copy of matrix contents."""

    def __init__(self, rows, columns, dtype):
        if dtype not in (f32, f64):
            raise ValueError("SparseMatrix supports f32 and f64 values")
        self.rows, self.columns, self.dtype = rows, columns, dtype
        self.kernel_data = self._allocate(1)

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
        raise QuadrantsRuntimeError("Use build_from_ndarray to assemble a device SparseMatrix on this backend")

    def get_element(self, row, column):
        raise QuadrantsRuntimeError("Read a device SparseMatrix through a kernel on this backend")

    def to_string(self):
        return f"SparseMatrix({self.rows}, {self.columns}, dtype={self.dtype}, device-owned)"
