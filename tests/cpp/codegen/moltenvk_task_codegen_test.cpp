#include <functional>

#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/detail/moltenvk_task_codegen.h"
#include "quadrants/ir/statements.h"
#include "quadrants/program/compile_config.h"

namespace quadrants::lang::spirv::detail {
namespace {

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
      Stmt *payload = task.body->push_back<GlobalTemporaryStmt>(0, PrimitiveType::u32);
      Stmt *value = task.body->push_back<ConstStmt>(TypedConstant(uint32_t(7)));
      task.body->push_back<GlobalStoreStmt>(payload, value);
      // Repeated numeric addresses exercise physical-pointer generation and wrapper reuse through at_buffer().
      for (uint64_t address : {4096u, 4100u}) {
        Stmt *ptr = task.body->push_back<ConstStmt>(TypedConstant(address));
        task.body->push_back<GlobalStoreStmt>(ptr, value);
      }
      CompileConfig config;
      KernelContextAttributes context;
      DeviceCapabilityConfig caps;
      caps.set(DeviceCapability::spirv_version, 0x10500);
      caps.set(DeviceCapability::spirv_has_int64, 1);
      caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
      TaskCodegen::Params params{};
      params.task_ir = &task;
      params.arch = Arch::vulkan;
      params.caps = &caps;
      params.compile_config = &config;
      params.ctx_attribs = &context;
      params.qd_kernel_name = "buffer_codegen";

      std::function<void(TaskCodegen &)> check_module = [&](TaskCodegen &codegen) {
        const std::vector<uint32_t> module = codegen.run().spirv_code;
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
        MoltenVKTaskCodegen codegen(params);
        check_module(codegen);
      } else {
        TaskCodegen codegen(params);
        check_module(codegen);
      }
    }
  }
}

}  // namespace
}  // namespace quadrants::lang::spirv::detail
