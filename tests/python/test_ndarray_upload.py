"""Native ndarray host uploads: bounded transfers, layouts, conversion, and stream ordering."""

import builtins

import numpy as np
import pytest

import quadrants as qd
from quadrants._lib import core as _qd_core
from quadrants.lang import _ndarray_upload, impl

from tests.helpers import test_utils


@pytest.mark.parametrize("layout", [None, (1, 0)])
@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix"])
@test_utils.test()
def test_native_upload_chunks_layout_and_conversion(monkeypatch, layout, kind):
    shape = (7, 9)
    if kind == "scalar":
        dst = qd.tensor(qd.f32, shape=shape, layout=layout, backend=qd.Backend.NDARRAY)
        components = ()
    elif kind == "vector":
        dst = qd.Vector.tensor(3, qd.f32, shape=shape, layout=layout, backend=qd.Backend.NDARRAY)
        components = (3,)
    else:
        dst = qd.Matrix.tensor(2, 3, qd.f32, shape=shape, layout=layout, backend=qd.Backend.NDARRAY)
        components = (2, 3)
    source = np.arange(np.prod(shape + components), dtype=np.int32).reshape(shape + components)[::-1]
    source.flags.writeable = False
    monkeypatch.setattr(_ndarray_upload, "_UPLOAD_CHUNK_BYTES", 64)
    uploads = []
    original_upload = _qd_core.Program.upload_ndarray_chunk

    def record_upload(program, array, data, offset):
        uploads.append((offset, data.nbytes))
        assert data.flags.c_contiguous
        assert data.nbytes <= 64
        return original_upload(program, array, data, offset)

    monkeypatch.setattr(_qd_core.Program, "upload_ndarray_chunk", record_upload)
    dst.from_numpy(source)
    assert len(uploads) > 1
    assert uploads[-1][1] < 64
    assert sum(size for _, size in uploads) == source.size * 4
    # Strided inputs may end a chunk at a row boundary before reaching the cap.
    assert [offset for offset, _ in uploads] == [0] + list(np.cumsum([size for _, size in uploads[:-1]]))
    np.testing.assert_array_equal(dst.to_numpy(), source.astype(np.float32))


@test_utils.test()
def test_native_upload_does_not_require_torch_or_bridge(monkeypatch):
    from quadrants import _kernels

    dst = qd.ndarray(qd.i32, shape=19)
    source = np.arange(19, dtype=np.int32)
    original_import = builtins.__import__

    def reject_torch(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise AssertionError("NumPy upload must not import Torch")
        return original_import(name, *args, **kwargs)

    def reject_bridge(*args, **kwargs):
        raise AssertionError("NumPy upload must not launch a staging bridge kernel")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "__import__", reject_torch)
        patch.setattr(_kernels, "ext_arr_to_ndarray", reject_bridge)
        patch.setattr(_kernels, "ext_arr_to_ndarray_matrix", reject_bridge)
        dst.from_numpy(source)
    np.testing.assert_array_equal(dst.to_numpy(), source)


@pytest.mark.parametrize("shape", [(), (1,), (3, 1)])
@test_utils.test()
def test_native_upload_scalar_and_singleton_axes(shape):
    dst = qd.ndarray(qd.i32, shape=shape)
    source = np.full(shape, 17, dtype=np.int32)
    dst.from_numpy(source)
    np.testing.assert_array_equal(dst.to_numpy(), source)


@pytest.mark.parametrize(
    "dtype", [qd.i8, qd.u8, qd.i16, qd.u16, qd.i32, qd.u32, qd.i64, qd.u64, qd.f16, qd.f32, qd.f64]
)
@test_utils.test(arch=[qd.cpu, qd.cuda, qd.vulkan, qd.amdgpu])
def test_native_upload_dtypes(dtype):
    from quadrants.lang.util import to_numpy_type

    test_utils.skip_if_f64_unsupported(dtype)
    source = np.arange(29, dtype=np.int32)
    dst = qd.ndarray(dtype, shape=source.shape)
    dst.from_numpy(source)
    np.testing.assert_array_equal(dst.to_numpy(), source.astype(to_numpy_type(dtype)))


@test_utils.test(arch=[qd.cpu, qd.cuda, qd.vulkan, qd.amdgpu])
def test_native_upload_boolean_conversion():
    source = np.array([0, 1, 2, -1, 0], dtype=np.int32)
    dst = qd.ndarray(qd.u1, shape=source.shape)
    dst.from_numpy(source)
    np.testing.assert_array_equal(dst.to_numpy(), source.astype(np.bool_))


@test_utils.test(arch=qd.cpu)
def test_native_upload_overlapping_cpu_source(monkeypatch):
    dst = qd.ndarray(qd.i32, shape=35)
    source = np.arange(35, dtype=np.int32)
    dst.from_numpy(source)
    # Construct a CPU view without involving Torch or DLPack, including in environments without Torch installed.
    import ctypes

    address = impl.get_runtime().prog.get_ndarray_data_ptr_as_int(dst.arr)
    view = np.ctypeslib.as_array((ctypes.c_int32 * 35).from_address(address))
    monkeypatch.setattr(_ndarray_upload, "_UPLOAD_CHUNK_BYTES", 32)
    dst.from_numpy(view[::-1])
    np.testing.assert_array_equal(dst.to_numpy(), source[::-1])


@test_utils.test()
def test_native_upload_production_chunk_boundary():
    count = _qd_core.NDARRAY_UPLOAD_CHUNK_BYTES // 4 + 3
    source = np.arange(count, dtype=np.int32)
    dst = qd.ndarray(qd.i32, shape=count)
    dst.from_numpy(source)

    @qd.kernel
    def count_errors(a: qd.types.ndarray()) -> qd.i32:
        errors = 0
        for i in a:
            errors += qd.cast(a[i] != i, qd.i32)
        return errors

    # Reading through a kernel also checks visibility without allocating a full-size readback staging buffer.
    assert count_errors(dst) == 0


@test_utils.test(arch=qd.cpu)
def test_native_upload_rejects_invalid_chunks():
    dst = qd.ndarray(qd.i32, shape=4)
    upload = impl.get_runtime().prog.upload_ndarray_chunk
    upload(dst.arr, np.zeros(0, dtype=np.uint8), 16)
    with pytest.raises(ValueError, match="bounds"):
        upload(dst.arr, np.zeros(20, dtype=np.uint8), 0)
    with pytest.raises(ValueError, match="bounds"):
        upload(dst.arr, np.zeros(4, dtype=np.uint8), 20)
    with pytest.raises(ValueError, match="whole scalar"):
        upload(dst.arr, np.zeros(3, dtype=np.uint8), 0)
    with pytest.raises(TypeError):
        upload(dst.arr, np.zeros(8, dtype=np.uint8)[::2], 0)
    with pytest.raises(TypeError):
        upload(dst.arr, np.zeros(4, dtype=np.float32), 0)


@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix"])
@test_utils.test()
def test_native_upload_from_strided_cpu_torch(monkeypatch, kind):
    from quadrants import _kernels

    torch = pytest.importorskip("torch")
    if kind == "scalar":
        dst = qd.ndarray(qd.i32, shape=(9, 7))
        components = ()
    elif kind == "vector":
        dst = qd.Vector.ndarray(3, qd.i32, shape=(9, 7))
        components = (3,)
    else:
        dst = qd.Matrix.ndarray(2, 3, qd.i32, shape=(9, 7))
        components = (2, 3)
    shape = (7, 9) + components
    source = torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape).transpose(0, 1).requires_grad_()
    monkeypatch.setattr(_ndarray_upload, "_UPLOAD_CHUNK_BYTES", 64)

    def reject_bridge(*args, **kwargs):
        raise AssertionError("CPU Torch upload must use the native host path")

    monkeypatch.setattr(_kernels, "ext_arr_to_ndarray", reject_bridge)
    monkeypatch.setattr(_kernels, "ext_arr_to_ndarray_matrix", reject_bridge)
    dst.from_torch(source)
    np.testing.assert_array_equal(dst.to_numpy(), source.detach().numpy())


@test_utils.test(arch=[qd.cuda, qd.amdgpu])
def test_native_upload_orders_active_stream():
    dst = qd.ndarray(qd.i32, shape=100_000)

    @qd.kernel
    def overwrite(a: qd.types.ndarray()):
        for i in a:
            a[i] = -1

    @qd.kernel
    def count_errors(a: qd.types.ndarray()) -> qd.i32:
        errors = 0
        for i in a:
            errors += qd.cast(a[i] != i, qd.i32)
        return errors

    program = impl.get_runtime().prog
    stream = program.stream_create()
    try:
        program.set_current_cuda_stream(stream)
        overwrite(dst)
        dst.from_numpy(np.arange(100_000, dtype=np.int32))
        assert count_errors(dst) == 0
    finally:
        program.stream_synchronize(stream)
        program.set_current_cuda_stream(0)
        program.stream_destroy(stream)
