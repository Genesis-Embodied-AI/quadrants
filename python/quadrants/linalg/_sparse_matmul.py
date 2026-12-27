"""Kernel-side multiplication of matrix-owned sparse storage."""

from quadrants._tensor_wrapper import Tensor
from quadrants.lang.kernel_impl import func
from quadrants.linalg._sparse_matrix_kernel import sparse_matmul
from quadrants.linalg.sparse_matrix import SparseMatrix


@func(requires_top_level=True)
def matmul(a: SparseMatrix, x: Tensor, out: Tensor):
    """Write a native SparseMatrix's product into a tensor at kernel top level."""
    sparse_matmul(a._kernel_data, x, out)
