"""Portable kernel execution and reverse-mode gradients for sparse matrices."""

from dataclasses import dataclass

import numpy as np

from quadrants._lib import core as _qd_core
from quadrants._tensor_wrapper import Tensor
from quadrants.lang._ndarray import Ndarray, ScalarNdarray
from quadrants.lang.any_array import AnyArray
from quadrants.lang.exception import QuadrantsSyntaxError, QuadrantsTypeError
from quadrants.lang.field import ScalarField
from quadrants.lang.impl import current_cfg, get_runtime, static
from quadrants.lang.kernel_impl import func
from quadrants.lang.ops import atomic_add, cast, select
from quadrants.types import f32, f64, i32
from quadrants.types.ndarray_type import NDArray


@dataclass
class _KernelSparseMatrix:
    row_offsets: NDArray[i32, 1]
    column_indices: NDArray[i32, 1]
    values: NDArray()  # pyright: ignore[reportInvalidTypeForm]
    rows: i32  # pyright: ignore[reportInvalidTypeForm]
    columns: i32  # pyright: ignore[reportInvalidTypeForm]


class _NativeSparseArray(ScalarNdarray):
    """An ndarray descriptor over cuSPARSE-owned storage, retaining the native owner."""

    def __init__(self, owner, component, dtype):
        Ndarray.__init__(self)
        self._native_owner = owner
        self.dtype = self.element_type = dtype
        self.arr = owner.kernel_array(get_runtime().prog, component)
        self._physical_shape = tuple(self.arr.shape)


def make_kernel_matrix(native):
    if not isinstance(native, _qd_core.SparseMatrix):
        return native.kernel_data
    dtype = native.get_data_type()
    if isinstance(native, _qd_core.CuSparseMatrix):
        if native.get_nnz() == 0:
            # An empty cuSPARSE object has no allocated CSR pointers to view.
            buffers = [
                ScalarNdarray(i32, (native.num_rows() + 1,)),
                ScalarNdarray(i32, (1,)),
                ScalarNdarray(dtype, (1,)),
            ]
        else:
            buffers = [
                _NativeSparseArray(native, component, element_type)
                for component, element_type in enumerate((i32, i32, dtype))
            ]
        return _KernelSparseMatrix(
            buffers[0],  # pyright: ignore[reportArgumentType]
            buffers[1],  # pyright: ignore[reportArgumentType]
            buffers[2],
            native.num_rows(),
            native.num_cols(),
        )
    # Eigen storage is on the active CPU. Normalize row/column-major storage to a CPU CSR execution copy.
    get_runtime().sync()
    offsets, indices, values = native.to_csr()
    numpy_dtype = np.float64 if dtype == f64 else np.float32
    buffers = []
    for data, element_type, np_type in (
        (offsets, i32, np.int32),
        (indices, i32, np.int32),
        (values, dtype, numpy_dtype),
    ):
        array = np.asarray(data, dtype=np_type)
        if array.size == 0:
            array = np.zeros(1, dtype=np_type)
        buffer = ScalarNdarray(element_type, array.shape)
        buffer.from_numpy(array)
        buffers.append(buffer)
    return _KernelSparseMatrix(
        buffers[0],  # pyright: ignore[reportArgumentType]
        buffers[1],  # pyright: ignore[reportArgumentType]
        buffers[2],
        native.num_rows(),
        native.num_cols(),
    )


def _dtype(array):
    if isinstance(array, AnyArray) and not array.element_shape():
        return array.get_type().element_type
    if isinstance(array, ScalarField):
        return array.dtype
    raise QuadrantsTypeError("qd.matmul requires scalar tensors")


def _validate_and_check_reverse(values, x, out):
    dtype = _dtype(values)
    if dtype not in (f32, f64) or _dtype(x) != dtype or _dtype(out) != dtype:
        raise QuadrantsTypeError("qd.matmul: matrix, input, and output must have the same f32 or f64 dtype")
    if len(x.shape) not in (1, 2) or len(out.shape) != len(x.shape):
        raise QuadrantsTypeError("qd.matmul: input and output must both have rank 1 or both have rank 2")
    context = get_runtime()._current_kernel_compile_context
    assert context is not None and context.current_kernel is not None
    mode = context.current_kernel.autodiff_mode
    if mode not in (_qd_core.AutodiffMode.NONE, _qd_core.AutodiffMode.REVERSE, _qd_core.AutodiffMode.VALIDATION):
        raise QuadrantsSyntaxError("qd.matmul supports forward execution and first-order reverse-mode differentiation")
    if mode == _qd_core.AutodiffMode.REVERSE:
        if not current_cfg().ad_stack_experimental_enabled:
            raise QuadrantsSyntaxError(
                "qd.matmul reverse-mode differentiation requires ad_stack_experimental_enabled=True in qd.init()"
            )
        return True
    return False


def _has_grad(array):
    if isinstance(array, AnyArray):
        return bool(array.get_type().needs_grad)
    if isinstance(array, ScalarField):
        return array.has_grad()
    return False


def get_max_elements_for_dtype(dtype):
    return (2**31 - 1) // (8 if dtype == f64 else 4)


@func
def _check_shapes_valid(matrix: _KernelSparseMatrix, x: Tensor, out: Tensor):
    dtype = _dtype(matrix.values)
    max_elements = get_max_elements_for_dtype(dtype)
    max_i32_elements = get_max_elements_for_dtype(i32)
    width = 1
    out_width_ok = True
    if static(len(x.shape) == 2):
        width = x.shape[1]
        out_width_ok = out.shape[1] == width
    return (
        matrix.rows > 0
        and matrix.columns > 0
        and width > 0
        and width <= max_elements
        and matrix.rows <= max_elements // max(width, 1)
        and matrix.columns <= max_elements // max(width, 1)
        and matrix.row_offsets.shape[0] - 1 == matrix.rows  # pyright: ignore[reportAttributeAccessIssue]
        and matrix.row_offsets.shape[0] <= max_i32_elements  # pyright: ignore[reportAttributeAccessIssue]
        and matrix.column_indices.shape[0] > 0  # pyright: ignore[reportAttributeAccessIssue]
        and matrix.column_indices.shape[0] <= max_i32_elements  # pyright: ignore[reportAttributeAccessIssue]
        and matrix.column_indices.shape[0] == matrix.values.shape[0]  # pyright: ignore[reportAttributeAccessIssue]
        and x.shape[0] == matrix.columns
        and out.shape[0] == matrix.rows
        and out_width_ok
    )


@func(requires_top_level=True)
def sparse_matmul(matrix: _KernelSparseMatrix, x: Tensor, out: Tensor):
    dtype = _dtype(matrix.values)
    if static(_validate_and_check_reverse(matrix.values, x, out)):
        # Skip emitting reverse loops when out carries no adjoint; otherwise MakeAdjoint would preserve primal writes
        # in reversed order and overwrite primal out with zeros.
        if static(_has_grad(out)):
            # Emit strictly top-level loops in reverse mode so callers can chain multiple qd.matmul calls in one kernel
            # without introducing non-loop top-level statements between reversed segments. Differentiate the equivalent
            # zero-and-scatter form so each thread owns one stored entry and its replay stack scales with column width.
            for row in range(out.shape[0]):
                if _check_shapes_valid(matrix, x, out):
                    if static(len(x.shape) == 1):
                        out[row] = cast(0.0, dtype)
                    else:
                        for col in range(out.shape[1]):
                            out[row, col] = cast(0.0, dtype)
            if static(_has_grad(x) or _has_grad(matrix.values)):
                # Keep values capacity as dispatch bound so the runtime can size replay heaps from the ndarray shape.
                for entry in range(matrix.values.shape[0]):
                    if _check_shapes_valid(matrix, x, out):
                        if entry < matrix.row_offsets[matrix.rows]:
                            # Branchless upper bound on row offsets preserves empty rows and duplicates; positive i32
                            # byte-addressable dimensions need at most 29 steps and keep middle + 1 within [1, rows].
                            low = 0
                            high = matrix.rows - 1
                            for _ in static(range(29)):
                                middle = low + (high - low) // 2
                                before_end = entry < matrix.row_offsets[middle + 1]
                                high = select(before_end, middle, high)
                                low = select(before_end, low, middle + 1)
                            # One local coefficient lets AD reduce its gradient across columns before updating storage.
                            value = matrix.values[entry]
                            column = matrix.column_indices[entry]
                            if static(len(x.shape) == 1):
                                atomic_add(out[low], value * x[column])
                            else:
                                for col in range(x.shape[1]):
                                    atomic_add(out[low, col], value * x[column, col])
    else:
        valid = _check_shapes_valid(matrix, x, out)
        width = 1
        if static(len(x.shape) == 2):
            width = x.shape[1]
        # A release build must not access an incompatible array even when runtime assertions are disabled.
        extent = select(valid, matrix.rows, 0) * select(valid, width, 0)
        for element in range(extent):
            row = element // width
            column = element % width
            total = cast(0.0, dtype)
            for entry in range(matrix.row_offsets[row], matrix.row_offsets[row + 1]):
                if static(len(x.shape) == 1):
                    total += matrix.values[entry] * x[matrix.column_indices[entry]]
                else:
                    total += matrix.values[entry] * x[matrix.column_indices[entry], column]
            if static(len(x.shape) == 1):
                out[row] = total
            else:
                out[row, column] = total
    if static(current_cfg().debug):
        # Wrap the debug assertion in a 1-iteration loop so reverse mode emits strictly top-level loops.
        for _ in range(1):
            assert _check_shapes_valid(matrix, x, out), "qd.matmul: incompatible input or output shape"
