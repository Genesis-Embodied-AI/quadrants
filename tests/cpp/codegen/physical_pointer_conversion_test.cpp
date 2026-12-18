#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/spirv_ir_builder.h"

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

}  // namespace quadrants::lang::spirv
