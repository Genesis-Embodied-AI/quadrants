#pragma once

#include "quadrants/codegen/spirv/detail/spirv_codegen.h"

namespace quadrants::lang::spirv::detail {

class MoltenVKTaskCodegen : public TaskCodegen {
 public:
  explicit MoltenVKTaskCodegen(const Params &params);
};

}  // namespace quadrants::lang::spirv::detail
