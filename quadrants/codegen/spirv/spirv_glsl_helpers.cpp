#include "quadrants/codegen/spirv/spirv_ir_builder.h"

#include <iterator>

#include "coherent_buffer_base_spv.h"
#include "coherent_buffer_int8_spv.h"
#include "coherent_buffer_int16_spv.h"
#include "coherent_buffer_float16_spv.h"
#include "coherent_buffer_int64_spv.h"
#include "coherent_buffer_float64_spv.h"
#include "workgroup_spv.h"

namespace quadrants::lang::spirv {

bool IRBuilder::supports_coherent_buffer_helper(DataType dtype) {
  return dtype->is<PrimitiveType>() && dtype != PrimitiveType::u1 && (is_integral(dtype) || is_real(dtype));
}

Value IRBuilder::load_coherent_buffer(Value base, Value index, const SType &element_type) {
  QD_ERROR_IF(!supports_coherent_buffer_helper(element_type.dt),
              "Unsupported coherent GLSL buffer load type: {}", element_type.dt->to_string());
  return call_glsl_function("load_coherent_" + element_type.dt->to_string(), element_type, {base, index});
}

void IRBuilder::store_coherent_buffer(Value base, Value index, Value value) {
  QD_ERROR_IF(!supports_coherent_buffer_helper(value.stype.dt),
              "Unsupported coherent GLSL buffer store type: {}", value.stype.dt->to_string());
  call_glsl_function("store_coherent_" + value.stype.dt->to_string(), t_void_, {base, index, value});
}

// Emit a call to a named GLSL function and return the value representing its result.
//
// glslang represents this GLSL value parameter as a pointer in SPIR-V. SPIR-V also supports value parameters; the
// pointer representation is glslang's choice. The caller must match the compiled helper. Equivalent C++-style
// pseudocode:
//
// GLSL source, with an illustrative caller:
//   uint get_work_group_id(uint dim_index) {
//     return gl_WorkGroupID[dim_index];
//   }
//
//   void caller() {
//     uint result = get_work_group_id(0);
//   }
//
// Equivalent pointer passing, not literal generated source:
//   uint get_work_group_id(uint* dim_index_ptr) {
//     return gl_WorkGroupID[*dim_index_ptr];
//   }
//
//   void caller() {
//     uint argument = 0;  // Function storage: private to this thread's call.
//     uint result = get_work_group_id(&argument);
//   }
//
// This method emits the two statements inside caller() into the kernel being compiled; it does not create a separate
// caller function. On first use, it also declares the imported helper and caches its reference in
// glsl_functions_. glslang supplies the helper body. The GLSL parameter retains value semantics: a
// write through the pointer changes only the temporary argument, not the caller's original input.
Value IRBuilder::call_glsl_function(const std::string &name,
                                    const SType &return_type,
                                    const std::vector<Value> &arguments) {
  auto &function = glsl_functions_[name];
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

std::vector<std::vector<uint32_t>> IRBuilder::get_glsl_libraries() const {
  std::vector<std::vector<uint32_t>> libraries;
  const auto append_if_used = [&](std::initializer_list<const char *> types, const auto &code) {
    for (const char *type : types) {
      if (glsl_functions_.count(std::string("load_coherent_") + type) ||
          glsl_functions_.count(std::string("store_coherent_") + type)) {
        libraries.emplace_back(std::begin(code), std::end(code));
        return;
      }
    }
  };
  append_if_used({"u32", "i32", "f32"}, coherent_buffer_base_spv);
  append_if_used({"u8", "i8"}, coherent_buffer_int8_spv);
  append_if_used({"u16", "i16"}, coherent_buffer_int16_spv);
  append_if_used({"f16"}, coherent_buffer_float16_spv);
  append_if_used({"u64", "i64"}, coherent_buffer_int64_spv);
  append_if_used({"f64"}, coherent_buffer_float64_spv);
  if (glsl_functions_.count("get_work_group_id")) {
    libraries.emplace_back(std::begin(workgroup_helper_spv), std::end(workgroup_helper_spv));
  }
  return libraries;
}

}  // namespace quadrants::lang::spirv
