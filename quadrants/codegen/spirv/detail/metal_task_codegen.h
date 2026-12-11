#pragma once

#include "quadrants/codegen/spirv/detail/spirv_codegen.h"

namespace quadrants::lang::spirv::detail {

class MetalTaskCodegen : public TaskCodegen {
 public:
  explicit MetalTaskCodegen(const Params &params);
};

}  // namespace quadrants::lang::spirv::detail
