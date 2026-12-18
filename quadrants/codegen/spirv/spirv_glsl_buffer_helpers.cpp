#include "quadrants/codegen/spirv/spirv_ir_builder.h"

#include <iterator>

#include "coherent_buffer_u32_spv.h"
#include "coherent_buffer_i32_spv.h"
#include "coherent_buffer_f32_spv.h"

namespace quadrants::lang::spirv {

bool IRBuilder::supports_coherent_buffer_helper(DataType dtype) {
  return dtype == PrimitiveType::u32 || dtype == PrimitiveType::i32 || dtype == PrimitiveType::f32;
}

Value IRBuilder::load_coherent_buffer(Value base, Value index, const SType &element_type) {
  QD_ASSERT(supports_coherent_buffer_helper(element_type.dt));
  return call_coherent_buffer_helper("load_coherent_" + element_type.dt->to_string(), element_type, {base, index});
}

void IRBuilder::store_coherent_buffer(Value base, Value index, Value value) {
  QD_ASSERT(supports_coherent_buffer_helper(value.stype.dt));
  call_coherent_buffer_helper("store_coherent_" + value.stype.dt->to_string(), t_void_, {base, index, value});
}

// GLSL scalar parameters are Function-storage pointers. Each call copies arguments into local variables, matching
// glslang's ABI, while the compiled helper supplies the buffer layout, decorations, address conversion and access.
Value IRBuilder::call_coherent_buffer_helper(const std::string &name,
                                             const SType &return_type,
                                             const std::vector<Value> &arguments) {
  auto &function = coherent_buffer_helpers_[name];
  if (!function.id) {
    std::vector<SType> parameter_types;
    for (const auto &argument : arguments) {
      parameter_types.push_back(get_pointer_type(argument.stype, spv::StorageClassFunction));
    }
    SType function_type;
    function_type.id = id_counter_++;
    auto &type_declaration = ib_.begin(spv::OpTypeFunction).add_seq(function_type, return_type);
    for (const auto &parameter_type : parameter_types) {
      type_declaration.add(parameter_type);
    }
    type_declaration.commit(&global_);
    function = new_value(function_type, ValueKind::kFunction);
    decorate(spv::OpDecorate, function, spv::DecorationLinkageAttributes, name, spv::LinkageTypeImport);
    ib_.begin(spv::OpFunction)
        .add_seq(return_type, function, 0, function_type)
        .commit(&imported_glsl_function_declarations_);
    for (const auto &parameter_type : parameter_types) {
      Value parameter = new_value(parameter_type, ValueKind::kVariablePtr);
      ib_.begin(spv::OpFunctionParameter)
          .add_seq(parameter_type, parameter)
          .commit(&imported_glsl_function_declarations_);
    }
    ib_.begin(spv::OpFunctionEnd).commit(&imported_glsl_function_declarations_);
  }

  std::vector<Value> parameters;
  for (const auto &argument : arguments) {
    Value parameter = alloca_variable(argument.stype);
    store_variable(parameter, argument);
    parameters.push_back(parameter);
  }
  Value result = new_value(return_type, ValueKind::kNormal);
  auto &call = ib_.begin(spv::OpFunctionCall).add_seq(return_type, result, function);
  for (const auto &parameter : parameters) {
    call.add(parameter);
  }
  call.commit(&function_);
  return result;
}

std::vector<std::vector<uint32_t>> IRBuilder::get_coherent_buffer_libraries() const {
  std::vector<std::vector<uint32_t>> libraries;
  const auto append = [&](const char *type, const auto &code) {
    if (coherent_buffer_helpers_.count(std::string("load_coherent_") + type) ||
        coherent_buffer_helpers_.count(std::string("store_coherent_") + type)) {
      libraries.emplace_back(std::begin(code), std::end(code));
    }
  };
  append("u32", coherent_buffer_u32_spv);
  append("i32", coherent_buffer_i32_spv);
  append("f32", coherent_buffer_f32_spv);
  return libraries;
}

}  // namespace quadrants::lang::spirv
