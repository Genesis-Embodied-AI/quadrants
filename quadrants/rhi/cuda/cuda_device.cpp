#include "quadrants/rhi/cuda/cuda_device.h"
#include "quadrants/rhi/llvm/device_memory_pool.h"

#include "quadrants/jit/jit_module.h"

namespace quadrants::lang {

namespace cuda {

CudaDevice::CudaDevice() : CudaDevice(/*skip_initialize_memory_pool=*/false) {
}

CudaDevice::CudaDevice(bool skip_initialize_memory_pool) {
  if (!skip_initialize_memory_pool) {
    DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true);
  }
}

CudaDevice::AllocInfo CudaDevice::get_alloc_info(const DeviceAllocation handle) {
  validate_device_alloc(handle);
  return allocations_[handle.alloc_id];
}

RhiResult CudaDevice::allocate_memory(const AllocParams &params, DeviceAllocation *out_devalloc) {
  AllocInfo info;

  auto &mem_pool = DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true);

  bool managed = params.host_read || params.host_write;
  void *ptr = mem_pool.allocate(params.size, DeviceMemoryPool::page_size, managed);
  if (ptr == nullptr) {
    return RhiResult::out_of_memory;
  }

  info.ptr = ptr;
  info.size = params.size;
  info.is_imported = false;
  info.use_cached = false;
  info.use_preallocated = false;

  CUDADriver::get_instance().memset((void *)info.ptr, 0, info.size);

  *out_devalloc = DeviceAllocation{};
  out_devalloc->alloc_id = allocations_.size();
  out_devalloc->device = this;

  allocations_.push_back(info);
  return RhiResult::success;
}

DeviceAllocation CudaDevice::allocate_memory_runtime(const LlvmRuntimeAllocParams &params) {
  AllocInfo info;
  info.size = quadrants::iroundup(params.size, quadrants_page_size);
  if (info.size == 0) {
    info.ptr = nullptr;
  } else if (params.use_memory_pool) {
    CUDADriver::get_instance().malloc_async((void **)&info.ptr, info.size, nullptr);
  } else {
    info.ptr =
        DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true).allocate_with_cache(this, params);

    if (!info.ptr) {
      DeviceAllocation fail_alloc;
      fail_alloc.alloc_id = kDeviceAllocationFailed;
      fail_alloc.device = this;

      return fail_alloc;
    }
  }

  if (info.ptr)
    CUDADriver::get_instance().memset((void *)info.ptr, 0, info.size);

  info.is_imported = false;
  info.use_cached = true;
  info.use_preallocated = true;
  info.use_memory_pool = params.use_memory_pool;

  DeviceAllocation alloc;
  alloc.alloc_id = allocations_.size();
  alloc.device = this;

  allocations_.push_back(info);
  return alloc;
}

uint64_t *CudaDevice::allocate_llvm_runtime_memory_jit(const LlvmRuntimeAllocParams &params) {
  // An aborted allocation can leave the result slot untouched. Clear it first so the host detects failure instead
  // of using a stale pointer. Clear and wait on the allocation kernel's stream; a device memset needs no host buffer.
  void *active_stream = get_stream();
  allocation_memset(params.result_buffer, 0, sizeof(uint64), active_stream);
  params.runtime_jit->call<void *, std::size_t, std::size_t>("runtime_memory_allocate_aligned", params.runtime,
                                                             params.size, quadrants_page_size, params.result_buffer);
  allocation_synchronize(active_stream);
  uint64 *ret{nullptr};
  allocation_copy_to_host(&ret, params.result_buffer, sizeof(uint64));
  QD_ERROR_IF(ret == nullptr,
              "Out of CUDA pre-allocated memory. Consider using qd.init(device_memory_fraction=0.9) or "
              "qd.init(device_memory_GB=N) to allocate more GPU memory.");
  return ret;
}

void *CudaDevice::get_stream() {
  return CUDAContext::get_instance().get_stream();
}

void CudaDevice::allocation_memset(void *dst, uint8 value, std::size_t size, void *stream) {
  CUDADriver::get_instance().memset_async(dst, value, size, stream);
}

void CudaDevice::allocation_synchronize(void *stream) {
  CUDADriver::get_instance().stream_synchronize(stream);
}

void CudaDevice::allocation_copy_to_host(void *dst, void *src, std::size_t size) {
  CUDADriver::get_instance().memcpy_device_to_host(dst, src, size);
}

void CudaDevice::dealloc_memory(DeviceAllocation handle) {
  // After reset, all allocations are invalid
  if (allocations_.empty())
    return;

  validate_device_alloc(handle);
  AllocInfo &info = allocations_[handle.alloc_id];

  if (info.size == 0) {
    return;
  }
  if (info.ptr == nullptr) {
    QD_ERROR("the DeviceAllocation is already deallocated");
  }
  if (info.is_imported) {
    // Release the imported descriptor, never the memory owned by its external producer.
    info.ptr = nullptr;
    info.size = 0;
    return;
  }
  if (info.use_memory_pool) {
    CUDADriver::get_instance().mem_free_async(info.ptr, nullptr);
  } else if (info.use_cached) {
    DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true)
        .release(info.size, (uint64_t *)info.ptr, false);
  } else if (!info.use_preallocated) {
    auto &mem_pool = DeviceMemoryPool::get_instance(Arch::cuda, /*merge_upon_release=*/true);
    mem_pool.release(info.size, info.ptr, true /*release_raw*/);
  }
  info.ptr = nullptr;
}

RhiResult CudaDevice::upload_data(DevicePtr *device_ptr, const void **data, size_t *size, int num_alloc) noexcept {
  if (!device_ptr || !data || !size) {
    return RhiResult::invalid_usage;
  }

  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }

    AllocInfo &info = allocations_[device_ptr[i].alloc_id];
    CUDADriver::get_instance().memcpy_host_to_device((uint8_t *)info.ptr + device_ptr[i].offset, (void *)data[i],
                                                     size[i]);
  }

  return RhiResult::success;
}

RhiResult CudaDevice::readback_data(DevicePtr *device_ptr,
                                    void **data,
                                    size_t *size,
                                    int num_alloc,
                                    const std::vector<StreamSemaphore> &wait_sema) noexcept {
  if (!device_ptr || !data || !size) {
    return RhiResult::invalid_usage;
  }

  for (int i = 0; i < num_alloc; i++) {
    if (device_ptr[i].device != this || !data[i]) {
      return RhiResult::invalid_usage;
    }

    AllocInfo &info = allocations_[device_ptr[i].alloc_id];
    CUDADriver::get_instance().memcpy_device_to_host(data[i], (uint8_t *)info.ptr + device_ptr[i].offset, size[i]);
  }

  return RhiResult::success;
}

RhiResult CudaDevice::map(DeviceAllocation alloc, void **mapped_ptr) {
  AllocInfo &info = allocations_[alloc.alloc_id];
  size_t size = info.size;
  info.mapped = new char[size];
  // FIXME: there should be a better way to do this...
  CUDADriver::get_instance().memcpy_device_to_host(info.mapped, info.ptr, size);
  *mapped_ptr = info.mapped;
  return RhiResult::success;
}

void CudaDevice::unmap(DeviceAllocation alloc) {
  AllocInfo &info = allocations_[alloc.alloc_id];
  CUDADriver::get_instance().memcpy_host_to_device(info.ptr, info.mapped, info.size);
  delete[] static_cast<char *>(info.mapped);
  return;
}

void CudaDevice::memcpy_internal(DevicePtr dst, DevicePtr src, uint64_t size) {
  void *dst_ptr = static_cast<char *>(allocations_[dst.alloc_id].ptr) + dst.offset;
  void *src_ptr = static_cast<char *>(allocations_[src.alloc_id].ptr) + src.offset;
  CUDADriver::get_instance().memcpy_device_to_device(dst_ptr, src_ptr, size);
}

DeviceAllocation CudaDevice::import_memory(void *ptr, size_t size) {
  AllocInfo info;
  info.ptr = ptr;
  info.size = size;
  info.is_imported = true;

  DeviceAllocation alloc;
  alloc.alloc_id = allocations_.size();
  alloc.device = this;

  allocations_.push_back(info);
  return alloc;
}

}  // namespace cuda
}  // namespace quadrants::lang
