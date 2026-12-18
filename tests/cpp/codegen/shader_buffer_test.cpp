#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "quadrants/codegen/spirv/shader_buffer.h"

namespace quadrants::lang::spirv {
namespace {

std::vector<uint32_t> build_buffer_accesses(bool typed, BufferCoherence coherence) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int64, 1);
  caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  ShaderBufferBuilder shader(ir);
  auto main = ir.new_function();
  ir.start_function(main);
  auto base = ir.uint_immediate_number(ir.get_primitive_type(PrimitiveType::u64), 4096);
  SType wrapper;
  for (int i : {0, 3}) {
    auto index = ir.int_immediate_number(ir.i32_type(), i);
    if (typed) {
      auto buffer = shader.create_buffer_reference(base, PrimitiveType::u32, coherence);
      auto value = buffer[index].load();
      buffer[index].store(value);
    } else {
      // Equivalent direct lowering: reuse the struct type, but lower each address at its use site.
      const auto address = [&]() {
        if (!wrapper.id) {
          wrapper = ir.get_struct_array_type(ir.u32_type(), 0);
          if (coherence == BufferCoherence::coherent) {
            ir.decorate(spv::OpMemberDecorate, wrapper, 0, spv::DecorationCoherent);
          }
        }
        auto wrapper_ptr = ir.get_pointer_type(wrapper, spv::StorageClassPhysicalStorageBuffer);
        auto buffer = ir.make_value(spv::OpConvertUToPtr, wrapper_ptr, base);
        auto element_ptr = ir.get_pointer_type(ir.u32_type(), spv::StorageClassPhysicalStorageBuffer);
        auto element = ir.make_value(spv::OpAccessChain, element_ptr, buffer, ir.const_i32_zero_, index);
        element.flag = ValueKind::kPhysicalPtr;
        return element;
      };
      auto value = ir.load_variable(address(), ir.u32_type());
      ir.store_variable(address(), value);
    }
  }
  ir.make_inst(spv::OpReturn);
  ir.make_inst(spv::OpFunctionEnd);
  ir.commit_kernel_function(main, "main", {}, {1, 1, 1});
  return ir.finalize();
}

// Check that typed indexing, loads and stores produce exactly the direct SPIR-V, including layout reuse and flags.
TEST(ShaderBuffer, MatchesDirectLowering) {
  for (auto coherence : {BufferCoherence::ordinary, BufferCoherence::coherent}) {
    auto module = build_buffer_accesses(true, coherence);
    EXPECT_EQ(module, build_buffer_accesses(false, coherence));
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    EXPECT_TRUE(tools.Validate(module));
    std::string assembly;
    ASSERT_TRUE(tools.Disassemble(module, &assembly));
    EXPECT_EQ(assembly.find("Coherent") != std::string::npos, coherence == BufferCoherence::coherent);
    EXPECT_NE(assembly.find("Volatile|Aligned 4"), std::string::npos);
    EXPECT_EQ(assembly.find("OpFunctionCall"), std::string::npos);
  }
}

// Check that invalid base/index types and mismatched stores are rejected before emitting memory operations.
TEST(ShaderBuffer, RejectsTypeMismatches) {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int64, 1);
  caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  ShaderBufferBuilder shader(ir);
  auto base = ir.uint_immediate_number(ir.get_primitive_type(PrimitiveType::u64), 4096);
  auto index = ir.const_i32_zero_;
  EXPECT_THROW(shader.create_buffer_reference(index, PrimitiveType::u32, BufferCoherence::coherent), std::string);
  EXPECT_THROW(shader.create_buffer_reference(base, PrimitiveType::u1, BufferCoherence::coherent), std::string);
  auto buffer = shader.create_buffer_reference(base, PrimitiveType::u32, BufferCoherence::coherent);
  Value invalid_index;
  invalid_index.stype.dt = PrimitiveType::f32;
  EXPECT_THROW(buffer[invalid_index], std::string);
  EXPECT_THROW(buffer[index].store(index), std::string);
}

}  // namespace
}  // namespace quadrants::lang::spirv
