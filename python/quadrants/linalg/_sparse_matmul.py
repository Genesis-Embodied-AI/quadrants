"""Host and kernel-side multiplication for Quadrants SparseMatrix."""

import functools
import math
from typing import Any

from quadrants._tensor_wrapper import _TENSOR_WRAPPER_TYPES, Tensor
from quadrants.lang._ndarray import ScalarNdarray
from quadrants.lang._quadrants_callable import QuadrantsCallable
from quadrants.lang.field import ScalarField
from quadrants.lang.func import Func
from quadrants.lang.impl import inside_kernel
from quadrants.lang.kernel_impl import kernel
from quadrants.linalg._sparse_matrix_device import _DeviceSparseMatrix
from quadrants.linalg._sparse_matrix_kernel import (
    get_max_elements_for_dtype,
    sparse_matmul,
)
from quadrants.linalg.sparse_matrix import SparseMatrix


def _unwrap_tensor(tensor: Any) -> Any:
    return tensor._impl if type(tensor) in _TENSOR_WRAPPER_TYPES else tensor


def _check_host_tensor(tensor: Any, dtype: Any, name: str) -> None:
    if not isinstance(tensor, (ScalarNdarray, ScalarField)):
        raise TypeError(f"qd.matmul: {name} must be a scalar Quadrants ndarray or field")
    if isinstance(tensor, ScalarField):
        tensor._require_placed()
    if tensor.dtype != dtype:
        raise TypeError(f"qd.matmul: {name} must match the matrix dtype ({dtype})")
    shape = tensor.shape
    if shape is None or len(shape) not in (1, 2):
        raise ValueError(f"qd.matmul: {name} must have rank 1 or rank 2")
    if any(size <= 0 for size in shape) or math.prod(shape) > get_max_elements_for_dtype(dtype):
        raise ValueError(f"qd.matmul: {name} must have positive dimensions and fit within 2**31 - 1 bytes")


@kernel
def _launch_sparse_matmul(a: SparseMatrix, x: Tensor, out: Tensor) -> None:
    sparse_matmul(a._kernel_data, x, out)


def _validate_and_launch_host_matmul(a: Any, x: Any, *, out: Any) -> Any:
    if not isinstance(a, SparseMatrix):
        raise TypeError("qd.matmul: first argument must be a qd.linalg.SparseMatrix")
    x_impl = _unwrap_tensor(x)
    out_impl = _unwrap_tensor(out)
    _check_host_tensor(x_impl, a.dtype, "x")
    _check_host_tensor(out_impl, a.dtype, "out")
    if len(x_impl.shape) != len(out_impl.shape):
        raise ValueError("qd.matmul: x and out must have the same rank")
    if x_impl.shape[0] != a.m:
        raise ValueError(f"qd.matmul: x must have leading dimension {a.m}")
    expected_out = (a.n,) if len(x_impl.shape) == 1 else (a.n, x_impl.shape[1])
    if out_impl.shape != expected_out:
        raise ValueError(f"qd.matmul: out must have shape {expected_out}")
    if (
        isinstance(out_impl, ScalarNdarray)
        and isinstance(x_impl, ScalarNdarray)
        and (out_impl is x_impl or out_impl.arr is x_impl.arr)
    ):
        raise ValueError("qd.matmul: out must not alias input storage")
    if (
        isinstance(out_impl, ScalarField)
        and isinstance(x_impl, ScalarField)
        and (out_impl is x_impl or out_impl.snode == x_impl.snode)
    ):
        raise ValueError("qd.matmul: out must not alias input storage")
    if isinstance(out_impl, ScalarNdarray) and isinstance(a.matrix, _DeviceSparseMatrix):
        kernel_data = a.matrix.kernel_data
        for source in (kernel_data.row_offsets, kernel_data.column_indices, kernel_data.values):
            if out_impl is source or out_impl.arr is source.arr:  # pyright: ignore[reportAttributeAccessIssue]
                raise ValueError("qd.matmul: out must not alias sparse matrix storage")
    _launch_sparse_matmul(a, x_impl, out_impl)
    return out


class _MatmulFunc(Func):
    def __call__(self, *py_args: Any, **kwargs: Any) -> Any:
        if not inside_kernel():
            return _validate_and_launch_host_matmul(*py_args, **kwargs)
        return super().__call__(*py_args, **kwargs)


def _build_matmul_callable(py_fn: Any) -> Any:
    fn = _MatmulFunc(py_fn)
    callable_obj = QuadrantsCallable(py_fn, fn)
    callable_obj._is_quadrants_function = True
    callable_obj._is_real_function = False
    callable_obj._qd_requires_top_level = True
    functools.update_wrapper(callable_obj, py_fn)
    return callable_obj


@_build_matmul_callable
def matmul(a: SparseMatrix, x: Tensor, out: Tensor):
    """Multiply SparseMatrix ``a`` with dense tensor ``x`` into ``out``.

    Callable from Python host scope as ``qd.matmul(A, x, out=y)`` (returning ``y``) or at the top level of a
    ``@qd.kernel``.
    """
    sparse_matmul(a._kernel_data, x, out)
