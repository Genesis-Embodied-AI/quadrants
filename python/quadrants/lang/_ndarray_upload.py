"""Bounded host uploads into ndarray storage, without a Torch or JIT bridge dependency."""

from typing import Any, cast

import numpy as np

from quadrants._lib import core as _qd_core
from quadrants.lang import impl
from quadrants.lang.util import to_numpy_type, to_quadrants_type

_UPLOAD_CHUNK_BYTES = _qd_core.NDARRAY_UPLOAD_CHUNK_BYTES


def upload_numpy(dst, source):
    """Pack canonical values in physical order and upload at most one bounded chunk at a time.

    NumPy's buffered iterator handles strided inputs and dtype conversion without materializing a full-size copy.
    Contiguous inputs of the destination dtype are sliced directly. CPU sources aliasing the destination require a
    snapshot before writing, just as an overlapping array assignment does.
    """
    to_quadrants_type(source.dtype)
    runtime = impl.get_runtime()
    runtime.sync()
    if impl.current_cfg().arch in (_qd_core.Arch.x64, _qd_core.Arch.arm64) and source.size:
        start = source.__array_interface__["data"][0]
        low = start + sum(min(0, (n - 1) * s) for n, s in zip(source.shape, source.strides))
        high = start + sum(max(0, (n - 1) * s) for n, s in zip(source.shape, source.strides)) + source.itemsize
        dst_start = runtime.prog.get_ndarray_data_ptr_as_int(dst.arr)
        dst_end = dst_start + dst.arr.nelement() * dst.arr.element_size()
        if low < dst_end and dst_start < high:
            source = source.copy()

    physical = source.transpose(dst._total_physical_layout())
    dtype = np.dtype(to_numpy_type(dst.dtype))
    chunk_elements = max(1, _UPLOAD_CHUNK_BYTES // dtype.itemsize)
    offset = 0
    with np.nditer(
        physical,
        flags=["external_loop", "buffered", "zerosize_ok"],
        # NumPy's stubs misspell the supported "contig" flag as "config".
        op_flags=cast(Any, ["readonly", "contig"]),
        op_dtypes=[dtype],
        casting="unsafe",
        order="C",
        buffersize=chunk_elements,
    ) as chunks:
        for chunk in chunks:
            # Without grow_inner, nditer also bounds zero-copy contiguous chunks by buffersize.
            # A single operand yields an ndarray, although NumPy's stubs declare a tuple of operands.
            data = cast(np.ndarray, chunk).view(np.uint8)
            runtime.prog.upload_ndarray_chunk(dst.arr, data, offset)
            offset += data.nbytes


def try_upload_torch_cpu(dst, source):
    """Use the same host path for CPU tensors whose dtype has a zero-copy NumPy representation."""
    if source.device.type != "cpu" or source.is_conj() or source.is_neg():
        return False
    import torch  # pylint: disable=C0415

    if source.dtype not in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.float16,
        torch.float32,
        torch.float64,
    ):
        return False
    dst.from_numpy(source.detach().numpy())
    return True
