#pragma once

#include "quadrants/codegen/spirv/detail/spirv_codegen.h"

namespace quadrants::lang::spirv::detail {

class MoltenVKTaskCodegen : public TaskCodegen {
 public:
  explicit MoltenVKTaskCodegen(const Params &params);

 protected:
  std::vector<spv::Decoration> get_buffer_member_decorations() const override;

 private:
  // Grid fences require coherent buffer accesses for cross-block publication through MoltenVK.
  bool task_contains_grid_memory_barriers_{false};
};

}  // namespace quadrants::lang::spirv::detail
