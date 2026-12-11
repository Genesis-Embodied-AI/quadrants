#include "quadrants/codegen/spirv/detail/metal_task_codegen.h"

#include "quadrants/ir/analysis.h"
#include "quadrants/ir/statements.h"

namespace quadrants::lang::spirv::detail {

MetalTaskCodegen::MetalTaskCodegen(const Params &params) : TaskCodegen(params) {
  if (params.task_ir->body) {
    const std::vector<Stmt *> grid_memory_barriers =
        irpass::analysis::gather_statements(params.task_ir->body.get(), [](Stmt *stmt) {
          InternalFuncStmt *call = stmt->cast<InternalFuncStmt>();
          return call && call->func_name == "gridMemoryBarrier";
        });
    if (!grid_memory_barriers.empty()) {
      // Sharing a payload between threadgroups needs both this decoration and device-scope fences.
      // This decoration becomes Metal's coherent(device), so a properly synchronized reader in another threadgroup
      // can observe the writer's payload. Without it, Metal only guarantees this within the writer's threadgroup.
      // The fences establish the ordering: write the payload before setting the atomic ready flag, and read the
      // payload after observing that flag atomically. This decoration alone does not establish that ordering;
      // fences alone do not extend the visibility guarantee to other threadgroups.
      buffer_member_decorations_.push_back(spv::DecorationCoherent);
    }
  }
}

}  // namespace quadrants::lang::spirv::detail
