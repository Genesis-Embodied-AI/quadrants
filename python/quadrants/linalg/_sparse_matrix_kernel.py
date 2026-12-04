"""Portable kernel execution for native-owned sparse matrices."""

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
from quadrants.lang.ops import cast
from quadrants.types import f32, f64, i32
from quadrants.types.ndarray_type import NDArray


@dataclass
class _KernelSparseMatrix:
    row_offsets: NDArray[i32, 1]
    column_indices: NDArray[i32, 1]
    values: NDArray()
    rows: i32
    columns: i32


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
        return _KernelSparseMatrix(*buffers, native.num_rows(), native.num_cols())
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
