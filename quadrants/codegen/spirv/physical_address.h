#pragma once

#include <optional>

#include "quadrants/codegen/spirv/spirv_ir_builder.h"

namespace quadrants::lang::spirv {

// Own physical-pointer construction so callers do not need to handle the Metal workaround or its fallbacks.
// Keep the base and optional index separate: a recorded zero index is different from an unavailable decomposition.
class PhysicalAddress {
 public:
  PhysicalAddress(IRBuilder &ir, Value base, std::optional<Value> element_index = std::nullopt);

  Value get_element_pointer(SType element_type) const;

  // The supplied struct type must have a runtime array of element_type as member zero.
  // Decorations belong to that type; this method only constructs the pointer through its array member.
  Value get_array_element_pointer(SType element_type, SType array_wrapper_type) const;

 private:
  Value get_indexed_element_pointer(SType element_pointer_type) const;
  Value get_scalar_member_pointer(SType element_type, SType element_pointer_type) const;

  IRBuilder *ir_;
  // Original base when recorded; otherwise the final element address.
  Value base_;
  // Absent when the original base/index decomposition is unavailable.
  std::optional<Value> element_index_;
};

}  // namespace quadrants::lang::spirv
