#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/detail/moltenvk_task_codegen.h"
#include "quadrants/ir/statements.h"

namespace quadrants::lang::spirv::detail {
namespace {

template <typename Codegen>
class BufferCodegen : public Codegen {
 public:
  using Codegen::Codegen;
  using Codegen::create_physical_buffer_pointer;
  using Codegen::get_buffer_member_decorations;
  using typename Codegen::PhysicalPtrComponents;
};

// Check that only MoltenVK tasks with grid fences emit coherent buffer members, with valid physical-pointer accesses.
TEST(MoltenVKTaskCodegen, CoherenceForGridFencesOnly) {
  for (const std::string barrier : {"", "workgroupMemoryBarrier", "gridMemoryBarrier"}) {
    for (bool moltenvk : {false, true}) {
      SCOPED_TRACE(barrier);
      SCOPED_TRACE(moltenvk);
      OffloadedStmt task(OffloadedTaskType::serial, Arch::vulkan, nullptr);
      if (!barrier.empty()) {
        task.body->insert(std::make_unique<InternalFuncStmt>(barrier, std::vector<Stmt *>{}));
      }
      DeviceCapabilityConfig caps;
      caps.set(DeviceCapability::spirv_version, 0x10500);
      caps.set(DeviceCapability::spirv_has_int64, 1);
      caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
      TaskCodegen::Params params{};
      params.task_ir = &task;
      params.arch = Arch::vulkan;
      params.caps = &caps;
      params.qd_kernel_name = "buffer_codegen";

      auto check_module = [&](auto &codegen) {
        IRBuilder ir(Arch::vulkan, &caps);
        ir.init_header();
        const auto buffer = ir.buffer_argument(ir.u32_type(), 0, 0, "payload", codegen.get_buffer_member_decorations());
        const auto main = ir.new_function();
        ir.start_function(main);
        const auto value = ir.uint_immediate_number(ir.u32_type(), 7);
        ir.store_variable(ir.struct_array_access(ir.u32_type(), buffer, ir.const_i32_zero_), value);
        const auto address = ir.uint_immediate_number(ir.u64_type(), 4096);
        typename std::decay_t<decltype(codegen)>::PhysicalPtrComponents components{
            address, ir.int_immediate_number(ir.i32_type(), 3)};
        for (bool decomposed : {false, true}) {
          auto ptr =
              codegen.create_physical_buffer_pointer(ir, ir.u32_type(), address, decomposed ? &components : nullptr);
          ir.store_variable(ptr, value);
        }
        ir.make_inst(spv::OpReturn);
        ir.make_inst(spv::OpFunctionEnd);
        ir.commit_kernel_function(main, "main", {buffer}, {1, 1, 1});
        const auto module = ir.finalize();
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
        std::string diagnostics;
        tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
          diagnostics += message;
          diagnostics += '\n';
        });
        EXPECT_TRUE(tools.Validate(module)) << diagnostics;
        size_t coherent_members = 0;
        for (size_t i = 5; i < module.size(); i += module[i] >> 16) {
          if ((module[i] & 0xffff) == spv::OpMemberDecorate && module[i + 3] == spv::DecorationCoherent) {
            ++coherent_members;
          }
        }
        // One ordinary buffer and one reused physical-pointer wrapper need the decoration.
        EXPECT_EQ(coherent_members, moltenvk && barrier == "gridMemoryBarrier" ? 2u : 0u);
      };
      if (moltenvk) {
        BufferCodegen<MoltenVKTaskCodegen> codegen(params);
        check_module(codegen);
      } else {
        BufferCodegen<TaskCodegen> codegen(params);
        check_module(codegen);
      }
    }
  }
}

}  // namespace
}  // namespace quadrants::lang::spirv::detail
