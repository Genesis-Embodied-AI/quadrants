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

spirv::Value MoltenVKTaskCodegen::create_physical_buffer_pointer(spirv::IRBuilder &ir,
                                                                 spirv::SType elem_type,
                                                                 spirv::Value address,
                                                                 const PhysicalPtrComponents *components) {
  if (!task_contains_grid_memory_barriers_) {
    return TaskCodegen::create_physical_buffer_pointer(ir, elem_type, address, components);
  }

  // Give SPIRV-Cross a coherent array member without combining the base-address cast and element index.
  auto &wrapper = coherent_physical_types_[elem_type.id];
  if (!wrapper.id) {
    wrapper = ir.get_struct_array_type(elem_type, 0);
    for (auto decoration : get_buffer_member_decorations()) {
      ir.decorate(spv::OpMemberDecorate, wrapper, 0, decoration);
    }
  }

  const auto wrapper_ptr = ir.get_pointer_type(wrapper, spv::StorageClassPhysicalStorageBuffer);
  const auto ptr_elem_type = ir.get_pointer_type(elem_type, spv::StorageClassPhysicalStorageBuffer);
  const auto base = components ? components->base_ptr : address;
  const auto index = components ? components->element_index : ir.const_i32_zero_;
  const auto buffer_ptr = ir.make_value(spv::OpConvertUToPtr, wrapper_ptr, base);
  auto elem_ptr = ir.make_value(spv::OpAccessChain, ptr_elem_type, buffer_ptr, ir.const_i32_zero_, index);
  elem_ptr.flag = ValueKind::kPhysicalPtr;
  return elem_ptr;
}

}  // namespace quadrants::lang::spirv::detail
