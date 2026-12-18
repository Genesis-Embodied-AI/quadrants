#include <functional>

#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/metal_task_codegen.h"
#include "quadrants/ir/statements.h"
#include "quadrants/program/compile_config.h"

#ifdef QD_WITH_METAL
#include "spirv_msl.hpp"
#endif

namespace quadrants::lang::spirv::detail {
namespace {

// Check that only Metal and MoltenVK tasks with grid fences emit coherent buffer members, with valid physical-pointer
// accesses.
TEST(MetalTaskCodegen, CoherenceForGridFencesOnly) {
  for (const std::string barrier : {"", "workgroupMemoryBarrier", "gridMemoryBarrier"}) {
    for (Arch arch : {Arch::vulkan, Arch::metal}) {
      SCOPED_TRACE(arch_name(arch));
      for (bool metal_codegen : {false, true}) {
        SCOPED_TRACE(barrier);
        SCOPED_TRACE(metal_codegen);
        OffloadedStmt task(OffloadedTaskType::serial, arch, nullptr);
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
        params.arch = arch;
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
          // One ordinary buffer plus the library's three typed physical-buffer wrappers carry the decoration.
          // Repeated accesses reuse the same library instead of adding wrappers.
          const bool coherent = metal_codegen && barrier == "gridMemoryBarrier";
          EXPECT_EQ(coherent_members, coherent ? 4u : 0u);
#ifdef QD_WITH_METAL
          spirv_cross::CompilerMSL compiler(module);
          spirv_cross::CompilerMSL::Options options;
          options.set_msl_version(3, 2);
          compiler.set_msl_options(options);
          const std::string msl = compiler.compile();
          EXPECT_EQ(msl.find("coherent device") != std::string::npos, coherent);
          if (barrier == "gridMemoryBarrier") {
            EXPECT_NE(msl.find("thread_scope_device"), std::string::npos);
            EXPECT_NE(msl.find("atomic_thread_fence"), std::string::npos);
          }
#endif
        };
        if (metal_codegen) {
          MetalTaskCodegen codegen(params);
          check_module(codegen);
        } else {
          TaskCodegen codegen(params);
          check_module(codegen);
        }
      }
    }
  }
}

// Check that coherent physical loads and stores link typed GLSL helpers into valid Vulkan shader modules.
TEST(MetalTaskCodegen, CompiledCoherentBufferHelpers) {
  for (DataType dtype : {PrimitiveType::u1, PrimitiveType::u8, PrimitiveType::i8, PrimitiveType::u16,
                         PrimitiveType::i16, PrimitiveType::u32, PrimitiveType::i32, PrimitiveType::u64,
                         PrimitiveType::i64, PrimitiveType::f16, PrimitiveType::f32, PrimitiveType::f64}) {
    SCOPED_TRACE(dtype->to_string());
    OffloadedStmt task(OffloadedTaskType::serial, Arch::metal, nullptr);
    task.body->push_back<InternalFuncStmt>("gridMemoryBarrier", std::vector<Stmt *>{});
    auto *address = task.body->push_back<ConstStmt>(TypedConstant(uint64_t(4096)));
    auto *sink = task.body->push_back<GlobalTemporaryStmt>(0, dtype);
    auto *loaded = task.body->push_back<GlobalLoadStmt>(address);
    loaded->ret_type = dtype;
    task.body->push_back<GlobalStoreStmt>(address, loaded);
    task.body->push_back<GlobalStoreStmt>(sink, loaded);
    CompileConfig config;
    KernelContextAttributes context;
    DeviceCapabilityConfig caps;
    caps.set(DeviceCapability::spirv_version, 0x10500);
    caps.set(DeviceCapability::spirv_has_int64, 1);
    caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
    const bool narrow8 = dtype == PrimitiveType::u1 || dtype == PrimitiveType::u8 || dtype == PrimitiveType::i8;
    const bool narrow16 = dtype == PrimitiveType::u16 || dtype == PrimitiveType::i16;
    caps.set(DeviceCapability::spirv_has_int8, narrow8);
    caps.set(DeviceCapability::spirv_has_int16, narrow16);
    caps.set(DeviceCapability::spirv_has_float16, dtype == PrimitiveType::f16);
    caps.set(DeviceCapability::spirv_has_float64, dtype == PrimitiveType::f64);
    caps.set(DeviceCapability::spirv_has_storage_buffer_8bit_access, narrow8);
    caps.set(DeviceCapability::spirv_has_storage_buffer_16bit_access, narrow16 || dtype == PrimitiveType::f16);
    TaskCodegen::Params params{};
    params.task_ir = &task;
    params.arch = Arch::metal;
    params.caps = &caps;
    params.compile_config = &config;
    params.ctx_attribs = &context;
    params.qd_kernel_name = "compiled_buffer_helpers";
    MetalTaskCodegen codegen(params);
    const auto module = codegen.run().spirv_code;
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string diagnostics;
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
      diagnostics += message;
      diagnostics += '\n';
    });
    EXPECT_TRUE(tools.Validate(module)) << diagnostics;
    std::string assembly;
    ASSERT_TRUE(tools.Disassemble(module, &assembly));
    // Booleans retain the existing u8-load/i8-store representation.
    const std::string load_type = dtype == PrimitiveType::u1 ? "u8" : dtype->to_string();
    const std::string store_type = dtype == PrimitiveType::u1 ? "i8" : dtype->to_string();
    EXPECT_NE(assembly.find("load_coherent_" + load_type), std::string::npos);
    EXPECT_NE(assembly.find("store_coherent_" + store_type), std::string::npos);
    EXPECT_EQ(assembly.find("OpCapability Float64") != std::string::npos, dtype == PrimitiveType::f64);
    EXPECT_EQ(assembly.find("OpCapability Float16") != std::string::npos, dtype == PrimitiveType::f16);
    EXPECT_EQ(assembly.find("OpCapability Int8") != std::string::npos, narrow8);
    EXPECT_EQ(assembly.find("OpCapability Int16") != std::string::npos, narrow16);
    EXPECT_NE(assembly.find("Coherent"), std::string::npos);
    EXPECT_NE(assembly.find("Volatile"), std::string::npos);
    EXPECT_EQ(assembly.find(" Import"), std::string::npos);
  }
}

// Check that coherent physical atomics fail explicitly instead of using a handwritten SPIR-V fallback.
TEST(MetalTaskCodegen, RejectsCoherentPhysicalAtomics) {
    OffloadedStmt task(OffloadedTaskType::serial, Arch::metal, nullptr);
    task.body->push_back<InternalFuncStmt>("gridMemoryBarrier", std::vector<Stmt *>{});
    auto *address = task.body->push_back<ConstStmt>(TypedConstant(uint64_t(4096)));
    auto *value = task.body->push_back<ConstStmt>(TypedConstant(uint32_t(7)));
    auto *atomic = task.body->push_back<AtomicOpStmt>(AtomicOpType::add, address, value);
    atomic->ret_type = PrimitiveType::u32;
    CompileConfig config;
    KernelContextAttributes context;
    DeviceCapabilityConfig caps;
    caps.set(DeviceCapability::spirv_version, 0x10500);
    caps.set(DeviceCapability::spirv_has_int64, 1);
    caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
    TaskCodegen::Params params{};
    params.task_ir = &task;
    params.arch = Arch::metal;
    params.caps = &caps;
    params.compile_config = &config;
    params.ctx_attribs = &context;
    params.qd_kernel_name = "unsupported_coherent_access";
    MetalTaskCodegen codegen(params);
    try {
      codegen.run();
      ADD_FAILURE() << "Expected coherent physical atomics to be rejected";
    } catch (const std::string &message) {
      const std::string expected = "require GLSL helpers";
      EXPECT_NE(message.find(expected), std::string::npos) << message;
    }
}

}  // namespace
}  // namespace quadrants::lang::spirv::detail
