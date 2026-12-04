#include <nanobind/ndarray.h>

#include "quadrants/python/export.h"
#include "quadrants/program/adstack_size_expr_eval.h"
#include "quadrants/program/ndarray.h"
#include "quadrants/program/program.h"

#ifdef QD_WITH_CUDA
#include "quadrants/rhi/cuda/cuda_context.h"
#endif
#ifdef QD_WITH_AMDGPU
#include "quadrants/rhi/amdgpu/amdgpu_context.h"
#endif

namespace quadrants {

namespace {
constexpr size_t kUploadChunkBytes = 64 * 1024 * 1024;
using HostBytes = nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

void upload_ndarray_chunk(lang::Program *program, lang::Ndarray *array, const HostBytes &bytes, size_t offset) {
  using namespace lang;
  const size_t capacity = array->get_nelement() * array->get_element_size();
  const size_t size = bytes.size();
  if (size > kUploadChunkBytes || offset > capacity || size > capacity - offset) {
    throw nb::value_error("ndarray upload chunk exceeds its buffer or allocation bounds");
  }
  const size_t scalar_size = data_type_size(array->get_element_data_type());
  if (offset % scalar_size != 0 || size % scalar_size != 0) {
    throw nb::value_error("ndarray upload chunk must contain whole scalar elements");
  }
  if (size == 0) {
    return;
  }

  // Wait before overwriting the allocation, including work on the active non-default CUDA/HIP stream. Host uploads
  // are synchronous, so the source buffer can be reused and subsequent kernels can consume the result on return.
#ifdef QD_WITH_CUDA
  std::unique_ptr<CUDAContext::ContextGuard> cuda_guard;
  if (program->compile_config().arch == Arch::cuda) {
    auto &context = CUDAContext::get_instance();
    cuda_guard = std::make_unique<CUDAContext::ContextGuard>(&context);
    CUDADriver::get_instance().stream_synchronize(context.get_stream());
  }
#endif
#ifdef QD_WITH_AMDGPU
  std::unique_ptr<AMDGPUContext::ContextGuard> amdgpu_guard;
  if (program->compile_config().arch == Arch::amdgpu) {
    auto &context = AMDGPUContext::get_instance();
    amdgpu_guard = std::make_unique<AMDGPUContext::ContextGuard>(&context);
    AMDGPUDriver::get_instance().stream_synchronize(context.get_stream());
  }
#endif
  program->synchronize_and_assert();
  auto ptr = array->get_device_allocation().get_ptr(offset);
  const void *data = bytes.data();
  size_t upload_size = size;
  // Invalidate before writing: even a failed transfer may have changed part of the destination.
  program->adstack_cache().bump_ndarray_data_gen(&array->ndarray_alloc_);
  auto result = ptr.device->upload_data(&ptr, &data, &upload_size);
  QD_ASSERT_INFO(result == RhiResult::success, "ndarray host upload failed ({})", static_cast<int>(result));
  program->synchronize_and_assert();
}
}  // namespace

void export_ndarray_upload(nb::module_ &m, nb::class_<lang::Program> &program_class) {
  m.attr("NDARRAY_UPLOAD_CHUNK_BYTES") = nb::int_(kUploadChunkBytes);
  program_class.def("upload_ndarray_chunk", &upload_ndarray_chunk, nb::arg("array"), nb::arg("bytes").noconvert(),
                    nb::arg("offset"));
}

}  // namespace quadrants
