#include "quadrants/codegen/spirv/storage_builder.h"

#include <algorithm>
#include <unordered_set>

namespace quadrants::lang::spirv {

StorageMember StorageMember::set_offset(uint32_t bytes) const {
  auto member = *this;
  member.offset = bytes;
  return member;
}

StorageMember StorageMember::set_decorations(std::vector<spv::Decoration> properties) const {
  auto member = *this;
  member.decorations = std::move(properties);
  return member;
}

StorageMember create_member(std::string name, SType scalar) {
  return create_member(std::move(name), StorageType{scalar, false});
}

StorageMember create_member(std::string name, StorageType type) {
  return {std::move(name), type, 0, {}};
}

StorageBuilder::StorageBuilder(IRBuilder &ir) : ir_(ir) {
}

StorageType StorageBuilder::create_runtime_array(SType element) const {
  return {element, true};
}

void StorageBuilder::validate_members(const std::vector<StorageMember> &members) const {
  QD_ERROR_IF(members.empty(), "A storage struct requires at least one member");
  std::unordered_set<std::string> names;
  uint64_t end = 0;
  for (size_t i = 0; i < members.size(); ++i) {
    const auto &member = members[i];
    const auto &element = member.type.element;
    QD_ERROR_IF(member.name.empty() || !names.insert(member.name).second, "Storage member names must be unique");
    QD_ERROR_IF(element.flag != TypeKind::kPrimitive || element.dt == PrimitiveType::u1 ||
                    (!is_integral(element.dt) && !is_real(element.dt)),
                "Storage members require scalar storage types; got {}", element.dt.to_string());
    const auto width = ir_.get_primitive_type_size(element.dt);
    QD_ERROR_IF(width == 0 || member.offset % width != 0 || member.offset < end,
                "Storage member {} is misaligned or overlaps a previous member", member.name);
    QD_ERROR_IF(member.type.runtime_array && i + 1 != members.size(), "A runtime array must be the final member");
    end = uint64_t(member.offset) + width;
    for (auto decoration : member.decorations) {
      QD_ERROR_IF(decoration != spv::DecorationCoherent && decoration != spv::DecorationVolatile &&
                      decoration != spv::DecorationAliased && decoration != spv::DecorationRestrict &&
                      decoration != spv::DecorationNonWritable && decoration != spv::DecorationNonReadable,
                  "Unsupported storage member decoration {}", int(decoration));
    }
  }
}

SType StorageBuilder::emit_struct(const std::vector<StorageMember> &members) {
  std::vector<std::tuple<SType, std::string, size_t>> fields;
  for (const auto &member : members) {
    auto type =
        member.type.runtime_array ? ir_.get_array_type(member.type.element, /*num_elems=*/0) : member.type.element;
    fields.emplace_back(type, member.name, member.offset);
  }
  auto type = ir_.create_struct_type(fields);
  ir_.decorate(spv::OpDecorate, type, spv::DecorationBlock);
  for (size_t i = 0; i < members.size(); ++i) {
    for (auto decoration : members[i].decorations) {
      ir_.decorate(spv::OpMemberDecorate, type, uint32_t(i), decoration);
    }
  }
  return type;
}

StorageLayoutPtr StorageBuilder::create_struct(std::vector<StorageMember> members) {
  validate_members(members);
  std::vector<MemberKey> key;
  for (auto &member : members) {
    auto &decorations = member.decorations;
    std::sort(decorations.begin(), decorations.end());
    decorations.erase(std::unique(decorations.begin(), decorations.end()), decorations.end());
    key.emplace_back(member.name, member.type.element.id, member.type.runtime_array, member.offset, decorations);
  }
  auto found = layouts_.find(key);
  if (found != layouts_.end()) {
    return found->second;
  }
  auto layout = std::shared_ptr<StorageLayout>(new StorageLayout);
  layout->owner_ = this;
  layout->type_ = emit_struct(members);
  layout->members_ = std::move(members);
  layouts_.emplace(std::move(key), layout);
  return layout;
}

void StorageBuilder::validate_layout(const StorageLayoutPtr &layout) const {
  QD_ERROR_IF(!layout || layout->owner_ != this, "Storage layouts belong to the builder that created them");
}

StorageReference StorageBuilder::create_pointer_from_address(Value base,
                                                             StorageLayoutPtr layout,
                                                             PhysicalAccess access) {
  validate_layout(layout);
  QD_ERROR_IF(base.stype.flag != TypeKind::kPrimitive || base.stype.dt != PrimitiveType::u64,
              "A physical buffer base must be a u64 device address");
  QD_ERROR_IF(access != PhysicalAccess::naturally_aligned_volatile_loads, "Unsupported physical memory-access policy");
  auto type = ir_.get_pointer_type(layout->type_, spv::StorageClassPhysicalStorageBuffer);
  auto pointer = ir_.make_value(spv::OpConvertUToPtr, type, base);
  return StorageReference(*this, pointer, std::move(layout));
}

StorageReference StorageBuilder::bind_storage_buffer(StorageLayoutPtr layout,
                                                     uint32_t set,
                                                     uint32_t binding,
                                                     const std::string &name) {
  validate_layout(layout);
  auto type = ir_.get_pointer_type(layout->type_, spv::StorageClassStorageBuffer);
  auto variable = ir_.new_value(type, ValueKind::kStructArrayPtr);
  ir_.declare_global(spv::OpVariable, type, variable, spv::StorageClassStorageBuffer);
  ir_.decorate(spv::OpDecorate, variable, spv::DecorationDescriptorSet, set);
  ir_.decorate(spv::OpDecorate, variable, spv::DecorationBinding, binding);
  ir_.debug_name(spv::OpName, variable, name);
  bound_layouts_.emplace(variable.id, layout);
  return StorageReference(*this, variable, std::move(layout));
}

StorageReference StorageBuilder::get_bound_buffer(Value variable) {
  const auto found = bound_layouts_.find(variable.id);
  QD_ERROR_IF(found == bound_layouts_.end(), "Buffer was not declared by this storage builder");
  return StorageReference(*this, variable, found->second);
}

StorageReference::StorageReference(StorageBuilder &builder, Value root, StorageLayoutPtr layout)
    : builder_(&builder), root_(root), layout_(std::move(layout)) {
}

StorageReference StorageReference::get_member(const std::string &name) const {
  QD_ERROR_IF(member_.has_value(), "Nested storage structs are not supported");
  for (uint32_t i = 0; i < layout_->members_.size(); ++i) {
    if (layout_->members_[i].name == name) {
      auto reference = *this;
      reference.member_ = i;
      return reference;
    }
  }
  QD_ERROR("Unknown storage member {}", name);
}

const StorageMember &StorageReference::get_selected_member() const {
  QD_ERROR_IF(!member_.has_value(), "Select a storage member first");
  return layout_->members_[*member_];
}

StorageReference StorageReference::operator[](Value index) const {
  QD_ERROR_IF(!get_selected_member().type.runtime_array || index_.has_value(),
              "Only runtime array members can be indexed");
  QD_ERROR_IF(
      index.stype.flag != TypeKind::kPrimitive || !is_integral(index.stype.dt) || index.stype.dt == PrimitiveType::u1,
      "A storage array index must be an integer scalar");
  auto reference = *this;
  reference.index_ = index;
  return reference;
}

Value StorageReference::get_address() const {
  if (!member_) {
    return root_;
  }
  const auto &member = get_selected_member();
  QD_ERROR_IF(member.type.runtime_array && !index_, "Select an element before requesting an array member's address");
  auto &ir = builder_->ir_;
  const auto storage = root_.stype.storage_class;
  auto type = ir.get_pointer_type(member.type.element, storage);
  auto member_index = ir.int_immediate_number(ir.i32_type(), *member_);
  auto address = index_ ? ir.make_value(spv::OpAccessChain, type, root_, member_index, *index_)
                        : ir.make_value(spv::OpAccessChain, type, root_, member_index);
  address.flag = storage == spv::StorageClassPhysicalStorageBuffer ? ValueKind::kPhysicalPtr : ValueKind::kVariablePtr;
  return address;
}

Value StorageReference::load() const {
  const auto &member = get_selected_member();
  QD_ERROR_IF(std::find(member.decorations.begin(), member.decorations.end(), spv::DecorationNonReadable) !=
                  member.decorations.end(),
              "Cannot load a NonReadable storage member");
  return builder_->ir_.load_variable(get_address(), member.type.element);
}

void StorageReference::store(Value value) const {
  const auto &member = get_selected_member();
  QD_ERROR_IF(value.stype.id != member.type.element.id, "Stored value does not match the storage member's type");
  QD_ERROR_IF(std::find(member.decorations.begin(), member.decorations.end(), spv::DecorationNonWritable) !=
                  member.decorations.end(),
              "Cannot store a NonWritable storage member");
  builder_->ir_.store_variable(get_address(), value);
}

}  // namespace quadrants::lang::spirv
