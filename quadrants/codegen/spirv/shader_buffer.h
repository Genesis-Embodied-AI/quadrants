#pragma once

#include <map>
#include "quadrants/codegen/spirv/spirv_ir_builder.h"

namespace quadrants::lang::spirv {

enum class BufferCoherence { ordinary, coherent };

class ShaderBufferBuilder;
class ShaderBufferReference;

// A typed buffer-element expression, not a host pointer. Loading, storing or requesting its address lowers the
// expression directly to SPIR-V at the current insertion point. References must not outlive their builder.
class ShaderBufferElement {
 public:
  Value load() const;
  void store(Value value) const;
  // Interoperate with existing atomic lowering without duplicating its operation and memory-order rules.
  Value get_address() const;

 private:
  friend class ShaderBufferReference;
  ShaderBufferElement(ShaderBufferBuilder &builder, Value base, DataType type, BufferCoherence coherence, Value index);
  ShaderBufferBuilder &builder_;
  Value base_;
  DataType type_;
  BufferCoherence coherence_;
  Value index_;
};

// Indexing constructs an expression; it emits no instructions and performs no host-memory access.
class ShaderBufferReference {
 public:
  ShaderBufferElement operator[](Value index) const;

 private:
  friend class ShaderBufferBuilder;
  ShaderBufferReference(ShaderBufferBuilder &builder, Value base, DataType type, BufferCoherence coherence);
  ShaderBufferBuilder &builder_;
  Value base_;
  DataType type_;
  BufferCoherence coherence_;
};

// A small typed buffer language over IRBuilder. Element types are supplied at kernel compilation time; there are no
// precompiled specializations or helper-function calls. For example:
//
//   auto buffer = shader.create_buffer_reference(base, dtype, BufferCoherence::coherent);
//   auto value = buffer[index].load();
//   buffer[index].store(value);
//
// The builder owns a per-module cache of buffer layouts. Physical loads preserve the existing Volatile workaround,
// and loads/stores retain natural alignment. Coherent describes visibility; it does not insert a fence.
class ShaderBufferBuilder {
 public:
  explicit ShaderBufferBuilder(IRBuilder &ir);
  ShaderBufferReference create_buffer_reference(Value base, DataType type, BufferCoherence coherence);

 private:
  friend class ShaderBufferElement;
  IRBuilder &ir_;
  std::map<std::pair<uint32_t, BufferCoherence>, SType> array_wrappers_;
  Value lower_address(Value base, DataType type, BufferCoherence coherence, Value index);
};

}  // namespace quadrants::lang::spirv
