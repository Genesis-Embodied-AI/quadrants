"""Infer member types shared by dataclass and tuple schemas."""

from typing import Any

import numpy as np

from quadrants._lib.core.quadrants_python import DataTypeCxx
from quadrants._tensor_wrapper import Tensor
from quadrants.lang import impl
from quadrants.lang._ndarray import Ndarray
from quadrants.lang.any_array import AnyArray
from quadrants.lang.buffer_view import BufferView
from quadrants.lang.field import Field
from quadrants.lang.matrix import Matrix, MatrixType, VectorType
from quadrants.lang.util import to_quadrants_type
from quadrants.types import buffer_view_type, ndarray_type, primitive_types

from .types import InferredMemberType

# Matrix/vector type descriptions, keyed by rows, columns, dimensionality, and scalar dtype.
_matrix_types: dict[tuple[int, int, int, DataTypeCxx], MatrixType] = {}
# Shared buffer-view type description; contains no instance data.
_buffer_annotation = buffer_view_type.BufferViewType()
# Shared array type description; actual dtype and rank are checked during specialization.
_array_annotation = ndarray_type.NdarrayType()


def clear_member_type_caches() -> None:
    """Discard cached matrix/vector type descriptions when the runtime resets."""
    _matrix_types.clear()


def infer_non_container_member_type(py_obj: Any) -> InferredMemberType | None:
    """Return a supported leaf type, or None; callers enforce their container's member restrictions."""
    if py_obj is None:
        return Tensor

    if isinstance(py_obj, Field):
        return Tensor

    if isinstance(py_obj, (Ndarray, np.ndarray, AnyArray)):
        return _array_annotation

    # Avoid importing torch on the inference path when it is not already in use.
    import sys  # pylint: disable=import-outside-toplevel

    torch = sys.modules.get("torch")
    if torch is not None and isinstance(py_obj, torch.Tensor):
        return _array_annotation

    if isinstance(py_obj, BufferView):
        return _buffer_annotation

    if isinstance(py_obj, (bool, np.bool_)):
        return primitive_types.u1

    if isinstance(py_obj, np.generic) and py_obj.dtype.kind in ("i", "u", "f") and py_obj.dtype.itemsize <= 8:
        return to_quadrants_type(py_obj.dtype)

    if isinstance(py_obj, int):
        return impl.get_runtime().default_ip

    if isinstance(py_obj, float):
        return impl.get_runtime().default_fp

    if isinstance(py_obj, Matrix):
        dtype = py_obj.dtype
        key = (py_obj.n, py_obj.m, py_obj.ndim, dtype)
        if key not in _matrix_types:
            _matrix_types[key] = (
                VectorType(py_obj.n, dtype) if py_obj.ndim == 1 else MatrixType(py_obj.n, py_obj.m, py_obj.ndim, dtype)
            )
        return _matrix_types[key]

    return None
