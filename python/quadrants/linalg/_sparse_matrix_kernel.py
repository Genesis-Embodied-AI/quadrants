"""Portable kernel execution for native-owned sparse matrices."""

from dataclasses import dataclass

import numpy as np

from quadrants._lib import core as _qd_core
from quadrants._tensor_wrapper import Tensor
from quadrants.lang._ndarray import ScalarNdarray
from quadrants.lang.any_array import AnyArray
from quadrants.lang.exception import QuadrantsSyntaxError, QuadrantsTypeError
from quadrants.lang.field import ScalarField
from quadrants.lang.impl import current_cfg, get_runtime, static
from quadrants.lang.kernel_impl import func
from quadrants.lang.ops import cast
from quadrants.types import f32, f64, i32
from quadrants.types.ndarray_type import NDArray


@dataclass
class _KernelSparseMatrix:
    row_offsets: NDArray[i32, 1]
    column_indices: NDArray[i32, 1]
    values: NDArray
    rows: i32
    columns: i32


def make_kernel_matrix(native):
    # The native object stays authoritative. Materialize only on first use or after a host-side edit.
    get_runtime().sync()
    offsets, indices, values = native.to_csr()
    dtype = native.get_data_type()
    numpy_dtype = np.float64 if dtype == f64 else np.float32
    buffers = []
    for data, element_type, np_type in ((offsets, i32, np.int32), (indices, i32, np.int32),
                                        (values, dtype, numpy_dtype)):
        # Empty native matrices still need valid ndarray allocations. Offsets determine which entries are used.
        array = np.asarray(data, dtype=np_type)
        if array.size == 0:
            array = np.zeros(1, dtype=np_type)
        buffer = ScalarNdarray(element_type, array.shape)
        buffer.from_numpy(array)
        buffers.append(buffer)
    return _KernelSparseMatrix(*buffers, native.num_rows(), native.num_cols())


def _dtype(array):
    if isinstance(array, AnyArray) and not array.element_shape():
        return array.get_type().element_type
    if isinstance(array, ScalarField):
        return array.dtype
    raise QuadrantsTypeError("SparseMatrix.matmul requires scalar tensors")


def _validate(values, x, out):
    dtype = _dtype(values)
    if dtype not in (f32, f64) or _dtype(x) != dtype or _dtype(out) != dtype:
        raise QuadrantsTypeError("SparseMatrix.matmul: matrix, input, and output must have the same f32 or f64 dtype")
    if len(x.shape) not in (1, 2) or len(out.shape) != len(x.shape):
        raise QuadrantsTypeError("SparseMatrix.matmul: input and output must both have rank 1 or both have rank 2")
    context = get_runtime()._current_kernel_compile_context
    if context.current_kernel.autodiff_mode != _qd_core.AutodiffMode.NONE:
        raise QuadrantsSyntaxError("SparseMatrix.matmul supports forward execution only")
    return dtype


@func(requires_top_level=True)
def sparse_matmul(matrix: _KernelSparseMatrix, x: Tensor, out: Tensor):
    dtype = static(_validate(matrix.values, x, out))
    width = 1
    valid = x.shape[0] == matrix.columns and out.shape[0] == matrix.rows
    if static(len(x.shape) == 2):
        width = x.shape[1]
        valid = valid and out.shape[1] == width
    # A release build must not access an incompatible array even when runtime assertions are disabled.
    extent = 0
    if valid and width > 0 and matrix.rows <= 2147483647 // width:
        extent = matrix.rows * width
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
        assert valid, "SparseMatrix.matmul: incompatible input or output shape"
