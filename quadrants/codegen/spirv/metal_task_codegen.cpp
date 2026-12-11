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
      // Cross-threadgroup publication needs both coherent buffer accesses and device-scope fences.
      // Coherent becomes Metal's coherent(device): properly synchronized writes can be visible across threadgroups,
      // rather than only within one threadgroup. Fences order payload accesses around the atomic ready flag;
      // they do not expand the buffer's coherence scope. Coherent does not provide that ordering or make accesses
      // atomic, so the producer must fence before publishing the flag and the consumer must fence after observing it.
      buffer_member_decorations_.push_back(spv::DecorationCoherent);
    }
  }
}

}  // namespace quadrants::lang::spirv::detail
