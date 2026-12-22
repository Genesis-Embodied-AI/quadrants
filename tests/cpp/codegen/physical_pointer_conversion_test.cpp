#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/spirv_ir_builder.h"
#include "quadrants/codegen/spirv/task_codegen.h"
#include "quadrants/program/compile_config.h"

#ifdef QD_WITH_METAL
#include "spirv_msl.hpp"
#endif

namespace quadrants::lang::spirv {

// Check that a bare physical-pointer conversion supports atomic add without a scalar wrapper.
TEST(PhysicalPointerConversion, BarePointerSupportsAtomicAdd) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int64, 1);
  caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  const auto address = ir.uint_immediate_number(ir.u64_type(), 8192);
  const auto main = ir.new_function();
  ir.start_function(main);
  auto pointer = ir.make_value(spv::OpConvertUToPtr,
                               ir.get_pointer_type(ir.u32_type(), spv::StorageClassPhysicalStorageBuffer), address);
  pointer.flag = ValueKind::kPhysicalPtr;
  EXPECT_EQ(pointer.flag, ValueKind::kPhysicalPtr);
  ir.make_value(spv::OpAtomicIAdd, ir.u32_type(), pointer, ir.uint_immediate_number(ir.u32_type(), spv::ScopeDevice),
                ir.uint_immediate_number(ir.u32_type(), spv::MemorySemanticsMaskNone),
                ir.uint_immediate_number(ir.u32_type(), 1));
  ir.make_inst(spv::OpReturn);
  ir.make_inst(spv::OpFunctionEnd);
  ir.commit_kernel_function(main, "main", {}, {1, 1, 1});
  const auto module = ir.finalize();
  spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
  std::string diagnostics;
  tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
    diagnostics += message;
    diagnostics += '\n';
  });
  ASSERT_TRUE(tools.Validate(module)) << diagnostics;
#ifdef QD_WITH_METAL
  spirv_cross::CompilerMSL compiler(module);
  spirv_cross::CompilerMSL::Options options;
  options.set_msl_version(3, 2, 0);
  compiler.set_msl_options(options);
  const auto msl = compiler.compile();
  EXPECT_NE(msl.find("atomic_fetch_add_explicit"), std::string::npos);
  EXPECT_EQ(msl.find("&(reinterpret_cast"), std::string::npos);
  EXPECT_EQ(msl.find("struct "), std::string::npos);
#endif
}

// Check that TaskCodegen constructs a valid bare pointer for atomic accesses without a recorded base/index.
TEST(PhysicalPointerConversion, TaskCodegenHandlesBareAtomicPointer) {
  for (Arch arch : {Arch::vulkan, Arch::metal}) {
    SCOPED_TRACE(arch_name(arch));
    OffloadedStmt task(OffloadedTaskType::serial, arch, nullptr);
    Stmt *address = task.body->push_back<ConstStmt>(TypedConstant(uint64_t(8192)));
    // The generated value is a numeric address; its pointee is a 32-bit element.
    address->ret_type = TypeFactory::get_instance().get_pointer_type(PrimitiveType::u32);
    Stmt *value = task.body->push_back<ConstStmt>(TypedConstant(uint32_t(7)));
    task.body->push_back<GlobalStoreStmt>(address, value);
    auto *atomic = task.body->push_back<AtomicOpStmt>(AtomicOpType::add, address, value);
    atomic->ret_type = PrimitiveType::u32;
    CompileConfig config;
    KernelContextAttributes context;
    DeviceCapabilityConfig caps;
    caps.set(DeviceCapability::spirv_version, 0x10500);
    caps.set(DeviceCapability::spirv_has_int64, 1);
    caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
    detail::TaskCodegen::Params params{};
    params.task_ir = &task;
    params.arch = arch;
    params.caps = &caps;
    params.compile_config = &config;
    params.ctx_attribs = &context;
    params.qd_kernel_name = "bare_atomic_pointer";
    detail::TaskCodegen codegen(params);
    const auto module = codegen.run().spirv_code;
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    std::string diagnostics;
    tools.SetMessageConsumer([&](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
      diagnostics += message;
      diagnostics += '\n';
    });
    ASSERT_TRUE(tools.Validate(module)) << diagnostics;
    bool found_atomic = false;
    for (size_t i = 5; i < module.size(); i += module[i] >> 16) {
      if ((module[i] & 0xffff) == spv::OpAtomicIAdd) {
        found_atomic = true;
      }
    }
    EXPECT_TRUE(found_atomic);
#ifdef QD_WITH_METAL
    spirv_cross::CompilerMSL compiler(module);
    spirv_cross::CompilerMSL::Options options;
    options.set_msl_version(3, 2, 0);
    compiler.set_msl_options(options);
    EXPECT_NE(compiler.compile().find("atomic_fetch_add_explicit"), std::string::npos);
#endif
  }
}

}  // namespace quadrants::lang::spirv
