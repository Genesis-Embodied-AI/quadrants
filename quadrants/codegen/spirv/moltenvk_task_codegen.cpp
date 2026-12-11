#include "quadrants/codegen/spirv/detail/moltenvk_task_codegen.h"

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/statements.h"

namespace quadrants::lang::spirv::detail {

MoltenVKTaskCodegen::MoltenVKTaskCodegen(const Params &params) : TaskCodegen(params) {
  if (params.task_ir->body) {
    const auto grid_memory_barriers = irpass::analysis::gather_statements(params.task_ir->body.get(), [](Stmt *stmt) {
      auto *call = stmt->cast<InternalFuncStmt>();
      return call && call->func_name == "gridMemoryBarrier";
    });
    task_contains_grid_memory_barriers_ = !grid_memory_barriers.empty();
  }
}

std::vector<spv::Decoration> MoltenVKTaskCodegen::get_buffer_member_decorations() const {
  if (task_contains_grid_memory_barriers_) {
    return {spv::DecorationCoherent};
  }

  return {};
}

}  // namespace quadrants::lang::spirv::detail
