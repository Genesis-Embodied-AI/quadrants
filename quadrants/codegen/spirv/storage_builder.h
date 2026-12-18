#pragma once

#include <map>
#include <memory>
#include <optional>
#include "quadrants/codegen/spirv/spirv_ir_builder.h"

namespace quadrants::lang::spirv {

// Descriptions are completed before interning; changing a description never mutates an existing SPIR-V type.
struct StorageType {
  SType element;
  bool runtime_array{false};
};

struct StorageMember {
  std::string name;
  StorageType type;
  uint32_t offset{0};
  std::vector<spv::Decoration> decorations;
  StorageMember set_offset(uint32_t bytes) const;
  StorageMember set_decorations(std::vector<spv::Decoration> properties) const;
};

StorageMember create_member(std::string name, SType scalar);
StorageMember create_member(std::string name, StorageType type);

class StorageBuilder;
class StorageReference;

class StorageLayout {
 public:
  const SType &get_type() const {
    return type_;
  }

 private:
  friend class StorageBuilder;
  friend class StorageReference;
  StorageLayout() = default;
  StorageBuilder *owner_{nullptr};
  SType type_;
  std::vector<StorageMember> members_;
};
using StorageLayoutPtr = std::shared_ptr<const StorageLayout>;

// The caller guarantees natural alignment of the physical base address. This preserves the existing Volatile-load
// workaround and aligned stores; it does not insert synchronization or imply a volatile store.
enum class PhysicalAccess { naturally_aligned_volatile_loads };

// A reference carries its layout, storage class and access policy. Member/index selection accumulates a path; only
// get_address/load/store emit access instructions. References and layouts must not outlive their IRBuilder.
class StorageReference {
 public:
  StorageReference get_member(const std::string &name) const;
  StorageReference operator[](Value index) const;
  Value get_address() const;
  Value load() const;
  void store(Value value) const;

 private:
  friend class StorageBuilder;
  StorageReference(StorageBuilder &builder, Value root, StorageLayoutPtr layout);
  const StorageMember &get_selected_member() const;
  StorageBuilder *builder_;
  Value root_;
  StorageLayoutPtr layout_;
  std::optional<uint32_t> member_;
  std::optional<Value> index_;
};

// Shared operations for physical and descriptor-backed storage buffers. Layout interning is module-local; computed
// SSA addresses are never cached. Descriptor bindings, entry-point interfaces and aliasing policy stay with callers.
class StorageBuilder {
 public:
  explicit StorageBuilder(IRBuilder &ir);
  StorageType create_runtime_array(SType element) const;
  StorageLayoutPtr create_struct(std::vector<StorageMember> members);
  StorageReference create_pointer_from_address(Value base, StorageLayoutPtr layout, PhysicalAccess access);
  StorageReference bind_storage_buffer(StorageLayoutPtr layout,
                                       uint32_t set,
                                       uint32_t binding,
                                       const std::string &name);
  StorageReference get_bound_buffer(Value variable);

 private:
  friend class StorageReference;
  using MemberKey = std::tuple<std::string, uint32_t, bool, uint32_t, std::vector<spv::Decoration>>;
  IRBuilder &ir_;
  std::map<std::vector<MemberKey>, StorageLayoutPtr> layouts_;
  std::unordered_map<uint32_t, StorageLayoutPtr> bound_layouts_;
  void validate_members(const std::vector<StorageMember> &members) const;
  void validate_layout(const StorageLayoutPtr &layout) const;
  SType emit_struct(const std::vector<StorageMember> &members);
};

}  // namespace quadrants::lang::spirv
