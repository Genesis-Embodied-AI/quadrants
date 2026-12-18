#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/spirv_ir_builder.h"

#ifdef QD_WITH_METAL
#include "spirv_msl.hpp"
#endif

namespace quadrants::lang::spirv {

// Check that converting a numeric address provides an addressable scalar member for Metal atomic expressions.
TEST(PhysicalPointerConversion, AtomicUsesScalarMember) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int64, 1);
  caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  const auto address = ir.uint_immediate_number(ir.u64_type(), 8192);
  const auto main = ir.new_function();
  ir.start_function(main);
  const auto pointer = ir.convert_address_to_pointer(ir.u32_type(), address);
  EXPECT_EQ(pointer.flag, ValueKind::kPhysicalPtr);
  ir.make_value(spv::OpAtomicIAdd, ir.u32_type(), pointer,
                ir.uint_immediate_number(ir.u32_type(), spv::ScopeDevice),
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
  EXPECT_NE(msl.find("->_m0"), std::string::npos);
#endif
}

}  // namespace quadrants::lang::spirv
