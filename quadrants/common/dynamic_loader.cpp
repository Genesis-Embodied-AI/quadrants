#include "quadrants/common/dynamic_loader.h"

#ifdef WIN32
#include "quadrants/platform/windows/windows.h"
#else
#include <dlfcn.h>
#endif

namespace quadrants {

bool DynamicLoader::check_lib_loaded(const std::string &lib_path) {
  bool loaded = false;
#ifdef WIN32
  loaded = ((HMODULE)GetModuleHandleA(lib_path.c_str()) != nullptr);
#else
  loaded = (dlopen(lib_path.c_str(), RTLD_NOLOAD) != nullptr);
#endif
  return loaded;
}

DynamicLoader::DynamicLoader(const std::string &dll_path) : DynamicLoader(dll_path, false) {
}

DynamicLoader::DynamicLoader(const std::string &dll_path, bool reuse_if_loaded) {
  load_dll(dll_path, reuse_if_loaded);
}

void DynamicLoader::load_dll(const std::string &dll_path, bool reuse_if_loaded) {
#ifdef WIN32
  dll_ = (HMODULE)LoadLibraryA(dll_path.c_str());
#else
  if (reuse_if_loaded) {
    dll_ = dlopen(dll_path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    reused_ = (dll_ != nullptr);
  }
  if (dll_ == nullptr) {
    dll_ = dlopen(dll_path.c_str(), RTLD_LAZY);
  }
#endif
}

void *DynamicLoader::load_function(const std::string &func_name) {
  QD_ASSERT_INFO(loaded(), "DLL not opened");
#ifdef WIN32
  auto func = (void *)GetProcAddress((HMODULE)dll_, func_name.c_str());
#else
  auto func = dlsym(dll_, func_name.c_str());
  const char *dlsym_error = dlerror();
  QD_ERROR_IF(dlsym_error, "Cannot load function: {}", dlsym_error);
#endif
  QD_ERROR_IF(!func, "Function {} not found", func_name);
  return func;
}

void DynamicLoader::close_dll() {
  QD_ASSERT_INFO(loaded(), "DLL not opened");
#ifdef WIN32
  FreeLibrary((HMODULE)dll_);
#else
  dlclose(dll_);
#endif
  dll_ = nullptr;
}

DynamicLoader::~DynamicLoader() {
  if (loaded())
    close_dll();
}

bool DynamicLoader::loaded() const {
  return dll_ != nullptr;
}

bool DynamicLoader::reused() const {
  return reused_;
}

}  // namespace quadrants
