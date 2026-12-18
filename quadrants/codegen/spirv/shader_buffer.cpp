#include "quadrants/codegen/spirv/shader_buffer.h"

namespace quadrants::lang::spirv {

ShaderBufferBuilder::ShaderBufferBuilder(IRBuilder &ir) : ir_(ir) {
}

ShaderBufferReference ShaderBufferBuilder::create_buffer_reference(Value base,
                                                                   DataType type,
                                                                   BufferCoherence coherence) {
  QD_ERROR_IF(base.stype.dt != PrimitiveType::u64, "A shader buffer base must be a u64 device address");
  QD_ERROR_IF(!type->is<PrimitiveType>() || type == PrimitiveType::u1 || (!is_integral(type) && !is_real(type)),
              "A shader buffer requires a scalar storage type; got {}", type->to_string());
  return ShaderBufferReference(*this, base, type, coherence);
}

ShaderBufferReference::ShaderBufferReference(ShaderBufferBuilder &builder,
                                             Value base,
                                             DataType type,
                                             BufferCoherence coherence)
    : builder_(builder), base_(base), type_(type), coherence_(coherence) {
}

ShaderBufferElement ShaderBufferReference::operator[](Value index) const {
  QD_ERROR_IF(!is_integral(index.stype.dt) || index.stype.dt == PrimitiveType::u1,
              "A shader buffer index must be an integer scalar");
  return ShaderBufferElement(builder_, base_, type_, coherence_, index);
}

ShaderBufferElement::ShaderBufferElement(ShaderBufferBuilder &builder,
                                         Value base,
                                         DataType type,
                                         BufferCoherence coherence,
                                         Value index)
    : builder_(builder), base_(base), type_(type), coherence_(coherence), index_(index) {
}

Value ShaderBufferElement::load() const {
  auto address = get_address();
  return builder_.ir_.load_variable(address, builder_.ir_.get_primitive_type(type_));
}

void ShaderBufferElement::store(Value value) const {
  QD_ERROR_IF(value.stype.dt != type_, "Cannot store {} in a shader buffer of {}", value.stype.dt->to_string(),
              type_->to_string());
  builder_.ir_.store_variable(get_address(), value);
}

Value ShaderBufferElement::get_address() const {
  return builder_.lower_address(base_, type_, coherence_, index_);
}

Value ShaderBufferBuilder::lower_address(Value base, DataType type, BufferCoherence coherence, Value index) {
  const auto element_type = ir_.get_primitive_type(type);
  auto &array_wrapper = array_wrappers_[{element_type.id, coherence}];
  if (!array_wrapper.id) {
    // Conceptually: struct Buffer { ElementType elements[]; }.
    // Zero selects a runtime-sized array, starting at byte offset zero; this declares a type, not GPU storage.
    // Coherent requires a struct member as its target, so an array type alone is insufficient.
    array_wrapper = ir_.get_struct_array_type(element_type, /*num_elems=*/0);
    if (coherence == BufferCoherence::coherent) {
      // Member zero is the entire elements array, not elements[0].
      ir_.decorate(spv::OpMemberDecorate, array_wrapper, /*member_index=*/0, spv::DecorationCoherent);
    }
  }
  // Buffer *buffer = reinterpret_cast<Buffer *>(base);
  const auto buffer_type = ir_.get_pointer_type(array_wrapper, spv::StorageClassPhysicalStorageBuffer);
  const auto buffer = ir_.make_value(spv::OpConvertUToPtr, buffer_type, base);
  // ElementType *element = &buffer->elements[index];
  // Preserve base and index separately to avoid Metal's per-element pointer-cast miscompilation.
  const auto pointer_type = ir_.get_pointer_type(element_type, spv::StorageClassPhysicalStorageBuffer);
  auto element = ir_.make_value(spv::OpAccessChain, pointer_type, buffer, ir_.const_i32_zero_, index);
  // This compiler flag makes existing load/store lowering emit natural alignment and Volatile loads.
  element.flag = ValueKind::kPhysicalPtr;
  return element;
}

}  // namespace quadrants::lang::spirv
