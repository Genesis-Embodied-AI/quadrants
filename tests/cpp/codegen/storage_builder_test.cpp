#include "gtest/gtest.h"
#include "spirv-tools/libspirv.hpp"
#include "spirv-tools/optimizer.hpp"
#include "quadrants/codegen/spirv/storage_builder.h"

namespace quadrants::lang::spirv {
namespace {

DeviceCapabilityConfig storage_caps() {
  DeviceCapabilityConfig caps;
  caps.set(DeviceCapability::spirv_version, 0x10500);
  caps.set(DeviceCapability::spirv_has_int64, 1);
  caps.set(DeviceCapability::spirv_has_physical_storage_buffer, 1);
  return caps;
}

std::vector<uint32_t> build_accesses(bool convenience, bool physical) {
  auto caps = storage_caps();
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  auto &storage = ir.get_storage_builder();
  auto main = ir.new_function();
  ir.start_function(main);
  auto base = ir.uint_immediate_number(ir.u64_type(), 4096);
  auto index = ir.int_immediate_number(ir.i32_type(), 3);
  const auto storage_class = physical ? spv::StorageClassPhysicalStorageBuffer : spv::StorageClassStorageBuffer;
  // Declare types in the same order in both paths; debug names are stripped before comparing the modules.
  auto element_pointer_type = ir.get_pointer_type(ir.u32_type(), storage_class);
  Value root;
  if (convenience) {
    auto layout = storage.create_struct({create_member("elements", storage.create_runtime_array(ir.u32_type()))
                                             .set_decorations({spv::DecorationCoherent})});
    auto buffer =
        physical ? storage.create_pointer_from_address(base, layout, PhysicalAccess::naturally_aligned_volatile_loads)
                 : storage.bind_storage_buffer(layout, 0, 2, "payload");
    root = buffer.get_address();
    auto value = buffer.get_member("elements")[index].load();
    buffer.get_member("elements")[index].store(value);
  } else {
    // #1219's layout, pointer conversion/declaration and access-chain operations.
    auto layout = ir.get_struct_array_type(ir.u32_type(), 0);
    ir.decorate(spv::OpMemberDecorate, layout, 0, spv::DecorationCoherent);
    auto pointer_type = ir.get_pointer_type(layout, storage_class);
    if (physical) {
      root = ir.make_value(spv::OpConvertUToPtr, pointer_type, base);
    } else {
      root = ir.new_value(pointer_type, ValueKind::kStructArrayPtr);
      ir.declare_global(spv::OpVariable, pointer_type, root, storage_class);
      ir.decorate(spv::OpDecorate, root, spv::DecorationDescriptorSet, 0);
      ir.decorate(spv::OpDecorate, root, spv::DecorationBinding, 2);
    }
    const auto address = [&]() {
      auto pointer = ir.make_value(spv::OpAccessChain, element_pointer_type, root, ir.const_i32_zero_, index);
      pointer.flag = physical ? ValueKind::kPhysicalPtr : ValueKind::kVariablePtr;
      return pointer;
    };
    auto value = ir.load_variable(address(), ir.u32_type());
    ir.store_variable(address(), value);
  }
  ir.make_inst(spv::OpReturn);
  ir.make_inst(spv::OpFunctionEnd);
  ir.commit_kernel_function(main, "main", physical ? std::vector<Value>{} : std::vector<Value>{root}, {1, 1, 1});
  return ir.finalize();
}

std::vector<uint32_t> normalize(const std::vector<uint32_t> &module) {
  spvtools::Optimizer optimizer(SPV_ENV_VULKAN_1_2);
  optimizer.RegisterPass(spvtools::CreateStripDebugInfoPass());
  optimizer.RegisterPass(spvtools::CreateCompactIdsPass());
  std::vector<uint32_t> result;
  EXPECT_TRUE(optimizer.Run(module.data(), module.size(), &result));
  return result;
}

// Check both pointer sources against #1219's operations, including types, layout and load/store access operands.
TEST(StorageBuilder, MatchesDirectPhysicalAndDescriptorAccess) {
  for (bool physical : {false, true}) {
    SCOPED_TRACE(physical);
    auto module = build_accesses(true, physical);
    auto reference = build_accesses(false, physical);
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    EXPECT_TRUE(tools.Validate(module));
    EXPECT_TRUE(tools.Validate(reference));
    EXPECT_EQ(normalize(module), normalize(reference));
    std::string assembly;
    ASSERT_TRUE(tools.Disassemble(module, &assembly));
    EXPECT_EQ(assembly.find("Volatile|Aligned 4") != std::string::npos, physical);
    EXPECT_NE(assembly.find("Coherent"), std::string::npos);
    EXPECT_EQ(assembly.find("OpFunctionCall"), std::string::npos);
  }
}

// Check that the same named scalar/array layout supports both pointer sources and nonzero member/element indices.
TEST(StorageBuilder, SharesNamedMemberAndIndexOperations) {
  for (bool physical : {false, true}) {
    auto caps = storage_caps();
    IRBuilder ir(Arch::metal, &caps);
    ir.init_header();
    auto &storage = ir.get_storage_builder();
    auto layout = storage.create_struct(
        {create_member("count", ir.u32_type()), create_member("values", storage.create_runtime_array(ir.f32_type()))
                                                    .set_offset(4)
                                                    .set_decorations({spv::DecorationCoherent})});
    auto main = ir.new_function();
    ir.start_function(main);
    auto base = ir.uint_immediate_number(ir.u64_type(), 4096);
    auto buffer =
        physical ? storage.create_pointer_from_address(base, layout, PhysicalAccess::naturally_aligned_volatile_loads)
                 : storage.bind_storage_buffer(layout, 0, 0, "data");
    auto count = buffer.get_member("count").load();
    auto value = buffer.get_member("values")[count].load();
    buffer.get_member("values")[count].store(value);
    buffer.get_member("count").store(count);
    ir.make_inst(spv::OpReturn);
    ir.make_inst(spv::OpFunctionEnd);
    ir.commit_kernel_function(main, "main", physical ? std::vector<Value>{} : std::vector<Value>{buffer.get_address()},
                              {1, 1, 1});
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
    EXPECT_TRUE(tools.Validate(ir.finalize()));
  }
}

// Check immutable layout reuse and separation by member properties, offsets and scalar types.
TEST(StorageBuilder, InternsCompleteLayouts) {
  auto caps = storage_caps();
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  auto &storage = ir.get_storage_builder();
  auto member = create_member("elements", storage.create_runtime_array(ir.u32_type()));
  auto plain = storage.create_struct({member});
  EXPECT_EQ(plain, storage.create_struct({member}));
  auto coherent = storage.create_struct({member.set_decorations({spv::DecorationCoherent})});
  EXPECT_NE(plain, coherent);
  EXPECT_EQ(coherent,
            storage.create_struct({member.set_decorations({spv::DecorationCoherent, spv::DecorationCoherent})}));
  EXPECT_EQ(plain, storage.create_struct({member}));
  EXPECT_NE(plain, storage.create_struct({member.set_offset(4)}));
  EXPECT_NE(plain, storage.create_struct({create_member("elements", storage.create_runtime_array(ir.f32_type()))}));
}

// Check rejection of invalid layout, member/index and value types, and use of layouts from another module.
TEST(StorageBuilder, RejectsUnsupportedLayoutsAndAccesses) {
  auto caps = storage_caps();
  IRBuilder ir(Arch::metal, &caps);
  ir.init_header();
  auto &storage = ir.get_storage_builder();
  auto scalar = create_member("count", ir.u32_type());
  auto array = create_member("values", storage.create_runtime_array(ir.u32_type()));
  EXPECT_THROW(storage.create_struct({scalar, array}), std::string);
  EXPECT_THROW(storage.create_struct({array, scalar.set_offset(4)}), std::string);
  EXPECT_THROW(storage.create_struct({scalar.set_offset(1)}), std::string);
  EXPECT_THROW(storage.create_struct({scalar, scalar.set_offset(4)}), std::string);
  EXPECT_THROW(storage.create_struct({create_member("bool", ir.bool_type())}), std::string);
  auto layout = storage.create_struct({scalar, array.set_offset(4)});
  auto buffer = storage.bind_storage_buffer(layout, 0, 0, "data");
  EXPECT_THROW(buffer.get_member("missing"), std::string);
  EXPECT_THROW(buffer.get_member("count")[ir.const_i32_zero_], std::string);
  EXPECT_THROW(buffer.get_member("values").get_address(), std::string);
  EXPECT_THROW(buffer.get_member("count").store(ir.const_i32_zero_), std::string);
  Value invalid_index;
  invalid_index.stype = ir.f32_type();
  EXPECT_THROW(buffer.get_member("values")[invalid_index], std::string);
  EXPECT_THROW(
      storage.create_pointer_from_address(ir.const_i32_zero_, layout, PhysicalAccess::naturally_aligned_volatile_loads),
      std::string);
  IRBuilder other(Arch::metal, &caps);
  other.init_header();
  EXPECT_THROW(other.get_storage_builder().bind_storage_buffer(layout, 0, 0, "foreign"), std::string);
}

}  // namespace
}  // namespace quadrants::lang::spirv
