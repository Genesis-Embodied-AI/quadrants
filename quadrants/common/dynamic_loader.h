/*******************************************************************************
    Copyright (c) The Quadrants Authors (2016- ). All Rights Reserved.
    The use of this software is governed by the LICENSE file.
*******************************************************************************/

#pragma once

#include "quadrants/common/core.h"

namespace quadrants {

class DynamicLoader {
 public:
  static bool check_lib_loaded(const std::string &lib_path);

 private:
  void load_dll(const std::string &dll_path, bool reuse_if_loaded);

  void close_dll();

 public:
  explicit DynamicLoader(const std::string &dll_path);

  // With reuse_if_loaded, a library that is already mapped into the process
  // is reused instead of being mapped a second time (Linux only).
  DynamicLoader(const std::string &dll_path, bool reuse_if_loaded);

  void *load_function(const std::string &func_name);

  template <typename T>
  void load_function(const std::string &func_name, T &f) {
    f = (T)load_function(func_name);
  }

  bool loaded() const;

  // True when the library was already mapped into the process at construction
  // time (only possible when constructed with reuse_if_loaded).
  bool reused() const;

  ~DynamicLoader();

 private:
  void *dll_ = nullptr;
  bool reused_ = false;
};

}  // namespace quadrants
