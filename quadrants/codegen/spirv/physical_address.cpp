#include "quadrants/codegen/spirv/physical_address.h"

namespace quadrants::lang::spirv {

PhysicalAddress::PhysicalAddress(IRBuilder &ir, Value base, std::optional<Value> element_index)
    : ir_(&ir), base_address_(base), element_index_(element_index) {
}

Value PhysicalAddress::get_element_pointer(SType element_type) const {
  if (element_index_) {
    return get_indexed_element_pointer(element_type);
  }

  const auto element_pointer_type = ir_->get_pointer_type(element_type, spv::StorageClassPhysicalStorageBuffer);
  // ElementType *element_pointer = reinterpret_cast<ElementType *>(base_address_);
  auto element_pointer = ir_->make_value(spv::OpConvertUToPtr, element_pointer_type, base_address_);
  element_pointer.flag = ValueKind::kPhysicalPtr;
  return element_pointer;
}

// Metal physical-pointer store workaround (Apple Feedback FB26036749).
//
// A standalone Metal reproducer silently drops stores when the element's integer GPU address is calculated
// before casting to a device pointer, the offset includes a runtime stride multiplication, and the stored value
// is constant within a row. For a 4x7 array filled with 99, only the first row is written (7/28 correct).
// A row-index store leaves all elements zero. Command buffers complete without errors.
//
// Failing form (int elements, stride measured in elements):
//   *reinterpret_cast<device int*>(address + ulong((row * runtime_stride + col) * sizeof(int))) = 99;
// Working form:
//   device int* base = reinterpret_cast<device int*>(address);
//   base[row * runtime_stride + col] = 99;
//
// Preserve the separate base and index so OpConvertUToPtr followed by OpPtrAccessChain produces the working
// typed-indexing form in SPIRV-Cross. Casting the calculated element address and appending [0] does not preserve
// that distinction. These are expression shapes, not requirements about Metal allocation boundaries.
//
// In the reproducer, a volatile pointer or struct wrapper does not fix the failure. A hardcoded stride, linear
// addressing without row/column decomposition, or a value depending on both row and column passes. These are
// observed controls, not a complete characterization of which address expressions the compiler handles safely.
//
// Reproduced on physical Apple M4 and M5 GPUs. The M5 recheck on macOS 27.3 (26C62), Xcode 27.3 (27C47), fails
// identically under MSL 3.0 and 3.2 in three runs each. Apple Paravirtual devices in macOS 15/26 CI do not
// reproduce the dropped-row failure, so passing there is insufficient evidence to remove this workaround.
// The exact faulty stage in Apple's Metal compiler has not been isolated.
Value PhysicalAddress::get_indexed_element_pointer(SType element_type) const {
  const auto element_pointer_type = ir_->get_pointer_type(element_type, spv::StorageClassPhysicalStorageBuffer);
  // ElementType *base_pointer = reinterpret_cast<ElementType *>(base_address_);
  const auto base_pointer = ir_->make_value(spv::OpConvertUToPtr, element_pointer_type, base_address_);
  // ElementType *element_pointer = &base_pointer[element_index];
  auto element_pointer = ir_->make_value(spv::OpPtrAccessChain, element_pointer_type, base_pointer, *element_index_);
  element_pointer.flag = ValueKind::kPhysicalPtr;
  return element_pointer;
}

// Requires wrapper_type to describe a struct whose first member is an array of element_type at byte offset zero:
//
//   struct Buffer {
//     ElementType elements[];
//   };
//
// The access selects struct member 0, then indexes that array. This method does not verify the layout; the caller
// must supply the correct wrapper type.
Value PhysicalAddress::get_wrapped_element_pointer(SType element_type, SType wrapper_type) const {
  // using wrapper_pointer_type = Buffer *;
  const auto wrapper_pointer_type = ir_->get_pointer_type(wrapper_type, spv::StorageClassPhysicalStorageBuffer);
  // Buffer *buffer = reinterpret_cast<wrapper_pointer_type>(base_address_);
  const auto buffer = ir_->make_value(spv::OpConvertUToPtr, wrapper_pointer_type, base_address_);
  // using pointer_type = ElementType *;
  const auto pointer_type = ir_->get_pointer_type(element_type, spv::StorageClassPhysicalStorageBuffer);
  // return &buffer->elements[element_index_.value_or(0)];
  return ir_->make_value(spv::OpAccessChain, pointer_type, buffer, /*member_index=*/ir_->const_i32_zero_,
                         element_index_.value_or(/*default_value=*/ir_->const_i32_zero_));
}

PhysicalAddresses::PhysicalAddresses(IRBuilder &ir) : ir_(&ir) {
}

void PhysicalAddresses::record_address(const Stmt *address_returning_stmt, Value base, Value element_index) {
  addresses_by_stmt_.insert_or_assign(address_returning_stmt, PhysicalAddress(*ir_, base, element_index));
}

// ExternalPtrStmt records the base and index; derived pointers such as MatrixPtrStmt do not propagate them.
// Without recorded components, return the final address with no index: the base/index workaround is unavailable.
PhysicalAddress PhysicalAddresses::get_address(const Stmt *address_returning_stmt, Value final_address) const {
  const auto it = addresses_by_stmt_.find(address_returning_stmt);
  if (it != addresses_by_stmt_.end()) {
    return it->second;
  }

  return PhysicalAddress(*ir_, final_address);
}

}  // namespace quadrants::lang::spirv
