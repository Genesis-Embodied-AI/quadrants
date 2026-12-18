#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/physical_address.h"

#ifdef QD_WITH_METAL
#include "spirv_msl.hpp"
#endif

namespace quadrants::lang::spirv {

// Check that physical accesses preserve the original base before indexing, including a recorded zero index, and
// use the supplied final address when no calculation was recorded, and produce valid atomic operands with and
// without a caller-supplied array wrapper. No GPU execution is required.
TEST(PhysicalAddress, PreservesBaseBeforeIndexing) {
  for (Arch arch : {Arch::vulkan, Arch::metal}) {
    for (bool use_array_wrapper : {false, true}) {
      for (int index : {-1, 0, 3}) {
        SCOPED_TRACE(arch_name(arch));
        SCOPED_TRACE(use_array_wrapper);
        SCOPED_TRACE(index);
        DeviceCapabilityConfig caps;
        caps.set(DeviceCapability::spirv_version, 0x10500);
        caps.set(DeviceCapability::spirv_has_int64, 1);
        caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
        IRBuilder ir(arch, &caps);
        ir.init_header();
        const auto base = ir.uint_immediate_number(ir.u64_type(), 4096);
        const std::optional<Value> element_index =
            index < 0 ? std::nullopt : std::optional<Value>(ir.int_immediate_number(ir.i32_type(), index));
        PhysicalAddresses addresses(ir);
        const auto stmt = Stmt::make<ConstStmt>(TypedConstant(0));
        const auto final_address = ir.uint_immediate_number(ir.u64_type(), 8192);
        if (element_index) {
          addresses.record_address(stmt.get(), base, *element_index);
        }
        const auto address = addresses.get_address(stmt.get(), final_address);
        const auto main = ir.new_function();
        ir.start_function(main);
        Value pointer;
        if (use_array_wrapper) {
          const auto wrapper_type = ir.get_struct_array_type(ir.u32_type(), 0);
          pointer = address.get_wrapped_element_pointer(ir.u32_type(), wrapper_type);
          pointer.flag = ValueKind::kPhysicalPtr;
        } else {
          pointer = address.get_element_pointer(ir.u32_type());
        }
        EXPECT_EQ(pointer.flag, ValueKind::kPhysicalPtr);
        ir.store_variable(pointer, ir.uint_immediate_number(ir.u32_type(), 99));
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

        size_t base_casts = 0;
        size_t element_accesses = 0;
        for (size_t i = 5; i < module.size(); i += module[i] >> 16) {
          const auto opcode = static_cast<spv::Op>(module[i] & 0xffff);
          if (opcode == spv::OpConvertUToPtr) {
            EXPECT_EQ(module[i + 3], element_index ? base.id : final_address.id);
            ++base_casts;
          }
          if (opcode == spv::OpAccessChain || opcode == spv::OpPtrAccessChain) {
            EXPECT_EQ(module[i + 2], pointer.id);
            const auto expected_index = element_index.value_or(ir.const_i32_zero_);
            EXPECT_EQ(module[i + (module[i] >> 16) - 1], expected_index.id);
            EXPECT_EQ(opcode == spv::OpPtrAccessChain, !use_array_wrapper && element_index.has_value());
            ++element_accesses;
          }
        }
        EXPECT_EQ(base_casts, 1u);
        EXPECT_EQ(element_accesses, 1u);
#ifdef QD_WITH_METAL
        spirv_cross::CompilerMSL compiler(module);
        spirv_cross::CompilerMSL::Options options;
        options.set_msl_version(3, 2, 0);
        compiler.set_msl_options(options);
        EXPECT_NE(compiler.compile().find("atomic_fetch_add_explicit"), std::string::npos);
#endif
      }
    }
  }
}

}  // namespace quadrants::lang::spirv
