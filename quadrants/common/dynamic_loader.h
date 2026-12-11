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
  void load_dll(const std::string &dll_path);

  void close_dll();

 public:
  explicit DynamicLoader(const std::string &dll_path);

  void *find_function(const char *func_name) const;

  void *load_function(const std::string &func_name);

  template <typename T>
  void load_function(const std::string &func_name, T &f) {
    f = (T)load_function(func_name);
  }

  bool loaded() const;

  ~DynamicLoader();

 private:
  void *dll_ = nullptr;
};

}  // namespace quadrants
