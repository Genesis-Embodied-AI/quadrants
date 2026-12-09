#pragma once

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "quadrants/program/compile_config.h"

namespace quadrants::lang {

// Share each option's type information between constructor arguments and read-only Python properties.
class CompileConfigBinding {
 public:
  explicit CompileConfigBinding(nanobind::module_ &module)
      : binding_(module, "CompileConfig"), initializers_(std::make_shared<Initializers>()) {
    binding_.def(nanobind::new_([initializers = initializers_](const nanobind::kwargs &kwargs) {
      CompileConfig config;
      for (auto [key, value] : kwargs) {
        auto name = nanobind::cast<std::string>(key);
        auto initializer = initializers->find(name);
        if (initializer == initializers->end()) {
          throw nanobind::type_error(("Unknown compiler setting: " + name).c_str());
        }
        initializer->second(config, value);
      }
      return config;
    }));
  }

  template <typename T>
  CompileConfigBinding &def_option(const char *name, T CompileConfig::*member, const char *description) {
    binding_.def_ro(name, member, description);
    initializers_->emplace(
        name, [member](CompileConfig &config, nanobind::handle value) { config.*member = nanobind::cast<T>(value); });
    return *this;
  }

 private:
  using Initializers = std::unordered_map<std::string, std::function<void(CompileConfig &, nanobind::handle)>>;
  nanobind::class_<CompileConfig> binding_;
  std::shared_ptr<Initializers> initializers_;
};

}  // namespace quadrants::lang
