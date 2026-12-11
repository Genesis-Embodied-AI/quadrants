#include "quadrants/codegen/spirv/detail/moltenvk_task_codegen.h"

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/statements.h"

namespace quadrants::lang::spirv::detail {

MoltenVKTaskCodegen::MoltenVKTaskCodegen(const Params &params) : TaskCodegen(params) {
  if (params.task_ir->body) {
    const std::vector<Stmt *> grid_memory_barriers =
        irpass::analysis::gather_statements(params.task_ir->body.get(), [](Stmt *stmt) {
          InternalFuncStmt *call = stmt->cast<InternalFuncStmt>();
          return call && call->func_name == "gridMemoryBarrier";
        });
    if (!grid_memory_barriers.empty()) {
      // Grid fences require coherent buffer accesses for cross-block publication through MoltenVK.
      buffer_member_decorations_.push_back(spv::DecorationCoherent);
    }
  }
}

}  // namespace quadrants::lang::spirv::detail
