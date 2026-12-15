#include "quadrants/rhi/amdgpu/amdgpu_driver.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#if defined(QD_PLATFORM_LINUX)
#include <link.h>
#endif

#include "quadrants/common/dynamic_loader.h"
#include "quadrants/rhi/amdgpu/amdgpu_context.h"
#include "quadrants/util/environ_config.h"

namespace quadrants {
namespace lang {

#if defined(QD_PLATFORM_LINUX)
// Return the path of the first libamdhip64 already mapped into the process,
// or an empty string. A name-based dlopen cannot find this copy reliably:
// the name resolves through the search path, and a second installation of the
// same soname (e.g. a system ROCm next to a torch wheel's bundled runtime)
// would resolve to the *other* file (Genesis-Embodied-AI/Genesis#3351).
static std::string find_mapped_hip_runtime() {
  std::string found;
  dl_iterate_phdr(
      [](struct dl_phdr_info *info, size_t /*size*/, void *data) {
        if (info->dlpi_name != nullptr && info->dlpi_name[0] != '\0' &&
            std::strstr(info->dlpi_name, "libamdhip64.so") != nullptr) {
          *static_cast<std::string *>(data) = info->dlpi_name;
          return 1;
        }
        return 0;
      },
      &found);
  return found;
}

// Warn when more than one distinct libamdhip64 is mapped into the process: a
// second HIP runtime from another ROCm installation (for example a torch
// wheel's bundled copy next to a system ROCm) makes module loading target the
// wrong runtime, which surfaces far downstream as an empty kernel table
// (Genesis-Embodied-AI/Genesis#3351).
static void warn_on_duplicate_hip_runtime() {
  std::vector<std::string> copies;
  dl_iterate_phdr(
      [](struct dl_phdr_info *info, size_t /*size*/, void *data) {
        if (info->dlpi_name != nullptr && std::strstr(info->dlpi_name, "libamdhip64.so") != nullptr) {
          auto *out = static_cast<std::vector<std::string> *>(data);
          std::string path = info->dlpi_name[0] != '\0' ? info->dlpi_name : "(resolved by soname)";
          if (std::find(out->begin(), out->end(), path) == out->end()) {
            out->push_back(path);
          }
        }
        return 0;
      },
      &copies);
  if (copies.size() > 1) {
    std::string joined;
    for (const auto &path : copies) {
      if (!joined.empty()) {
        joined += ", ";
      }
      joined += path;
    }
    QD_WARN("more than one HIP runtime is mapped into this process ({}); "
            "module loading can target the wrong one (Genesis-Embodied-AI/Genesis#3351)",
            joined);
  }
}
#endif

std::string get_amdgpu_error_message(uint32 err) {
  auto err_name_ptr = AMDGPUDriver::get_instance_without_context().get_error_name(err);
  auto err_string_ptr = AMDGPUDriver::get_instance_without_context().get_error_string(err);
  return fmt::format("AMDGPU Error {}: {}", err_name_ptr, err_string_ptr);
}

AMDGPUDriverBase::AMDGPUDriverBase() {
  disabled_by_env_ = (get_environ_config("QD_ENABLE_AMDGPU", 1) == 0);
  if (disabled_by_env_) {
    QD_TRACE("AMDGPU driver disabled by enviroment variable \"QD_ENABLE_AMDGPU\".");
  }
}

bool AMDGPUDriverBase::load_lib(std::string lib_linux) {
#if defined(QD_PLATFORM_LINUX)
  auto lib_name = lib_linux;
#else
  static_assert(false, "Quadrants AMDGPU driver supports only Linux.");
#endif

#if defined(QD_PLATFORM_LINUX)
  // A HIP runtime already mapped into the process (a torch wheel's bundled
  // one, or an earlier init) must be reused: loading a second copy makes
  // module loading target the wrong runtime (Genesis-Embodied-AI/Genesis#3351).
  const std::string mapped = find_mapped_hip_runtime();
  if (!mapped.empty()) {
    loader_ = std::make_unique<DynamicLoader>(mapped, /*reuse_if_loaded=*/true);
    if (loader_->loaded()) {
      QD_TRACE("{} already mapped, reusing!", mapped);
      warn_on_duplicate_hip_runtime();
      return true;
    }
  }
#endif

  loader_ = std::make_unique<DynamicLoader>(lib_name, /*reuse_if_loaded=*/true);
  if (!loader_->loaded()) {
    QD_WARN("{} lib not found.", lib_name);
    return false;
  } else {
    QD_TRACE("{} {}!", lib_name, loader_->reused() ? "already mapped, reusing" : "loaded");
#if defined(QD_PLATFORM_LINUX)
    warn_on_duplicate_hip_runtime();
#endif
    return true;
  }
}

bool AMDGPUDriver::detected() {
  return !disabled_by_env_ && loader_->loaded();
}

AMDGPUDriver::AMDGPUDriver() {
  // Prefer the runtime SONAME: the unversioned name is a development symlink
  // that minimal installations (and unregistered /opt/rocm/lib layouts) lack.
  if (!load_lib("libamdhip64.so.7") && !load_lib("libamdhip64.so"))
    return;

  loader_->load_function("hipGetErrorName", get_error_name);
  loader_->load_function("hipGetErrorString", get_error_string);
  loader_->load_function("hipDriverGetVersion", driver_get_version);
  loader_->load_function("hipRuntimeGetVersion", runtime_get_version);

  int version;
  driver_get_version(&version);
  QD_TRACE("AMDGPU driver API (v{}.{}) loaded.", version / 1000, version % 1000 / 10);

#define PER_AMDGPU_FUNCTION(name, symbol_name, ...) \
  name.set(loader_->load_function(#symbol_name));   \
  name.set_lock(&lock_);                            \
  name.set_names(#name, #symbol_name);
#include "quadrants/rhi/amdgpu/amdgpu_driver_functions.inc.h"
#undef PER_AMDGPU_FUNCTION
}

AMDGPUDriver &AMDGPUDriver::get_instance_without_context() {
  // Thread safety guaranteed by C++ compiler
  // Note this is never deleted until the process finishes
  static AMDGPUDriver *instance = new AMDGPUDriver();
  return *instance;
}

AMDGPUDriver &AMDGPUDriver::get_instance() {
  // initialize the AMDGPU context so that the driver APIs can be called later
  AMDGPUContext::get_instance();
  return get_instance_without_context();
}

void AMDGPUDriver::malloc_async(void **dev_ptr, size_t size, void *stream) {
  if (AMDGPUContext::get_instance().supports_mem_pool()) {
    malloc_async_impl(dev_ptr, size, stream);
  } else {
    malloc(dev_ptr, size);
  }
}

void AMDGPUDriver::mem_free_async(void *dev_ptr, void *stream) {
  if (AMDGPUContext::get_instance().supports_mem_pool()) {
    mem_free_async_impl(dev_ptr, stream);
  } else {
    mem_free(dev_ptr);
  }
}

}  // namespace lang
}  // namespace quadrants
