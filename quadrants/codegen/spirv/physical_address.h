#pragma once

#include <optional>
#include <unordered_map>

#include "quadrants/codegen/spirv/spirv_ir_builder.h"

namespace quadrants::lang::spirv {

// Own physical-pointer construction so callers do not need to handle the Metal workaround or its fallbacks.
// Keep the base and optional index separate: a recorded zero index is different from an unavailable decomposition.
class PhysicalAddress {
 public:
  PhysicalAddress(IRBuilder &ir, Value base, std::optional<Value> element_index = std::nullopt);

  Value get_element_pointer(SType element_type) const;

  // Access the element through member zero of a caller-supplied struct containing a runtime array.
  Value get_wrapped_element_pointer(SType element_type, SType wrapper_type) const;

 private:
  Value get_indexed_element_pointer(SType element_pointer_type) const;
  Value get_scalar_member_pointer(SType element_type, SType element_pointer_type) const;

  IRBuilder *ir_;
  // Original base when recorded; otherwise the final element address.
  Value base_address_;
  // Absent when the original base/index decomposition is unavailable.
  std::optional<Value> element_index_;
};

// Own the recorded address calculations and missing-entry policy for the Metal workaround.
// Callers supply address calculations without managing the workaround's map or fallback.
class PhysicalAddresses {
 public:
  explicit PhysicalAddresses(IRBuilder &ir);

  void record_address(const Stmt *address_returning_stmt, Value base, Value element_index);
  PhysicalAddress get_address(const Stmt *address_returning_stmt, Value final_address) const;

 private:
  IRBuilder *ir_;
  std::unordered_map<const Stmt *, PhysicalAddress> addresses_by_stmt_;
};

}  // namespace quadrants::lang::spirv
