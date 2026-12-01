#pragma once

#include "quadrants/ir/adstack_size_expr.h"
#include "quadrants/ir/ir.h"
#include "quadrants/ir/offloaded_task_type.h"
#include "quadrants/ir/stmt_op_types.h"
#include "quadrants/rhi/arch.h"
#include "quadrants/rhi/device.h"
#include "quadrants/ir/mesh.h"

#include <optional>

namespace quadrants::lang {

class Function;

/**
 * Allocate a local variable with initial value 0.
 */
class AllocaStmt : public Stmt, public ir_traits::Store {
 public:
  explicit AllocaStmt(DataType type, const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info), is_shared(false) {
    if (type->is_primitive(PrimitiveTypeID::unknown)) {
      ret_type = type;
    } else {
      ret_type = TypeFactory::get_instance().get_pointer_type(type);
    }
    QD_STMT_REG_FIELDS;
  }

  AllocaStmt(const std::vector<int> &shape,
             DataType type,
             bool is_shared = false,
             const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), is_shared(is_shared) {
    ret_type = TypeFactory::get_instance().get_pointer_type(TypeFactory::create_tensor_type(shape, type));
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    // The statement itself provides a data source (const [0]).
    return (Stmt *)this;
  }

  Stmt *get_store_data() const override {
    // For convenience, return store_stmt instead of the const [0] it actually
    // stores.
    return (Stmt *)this;
  }

  bool is_shared;
  QD_STMT_DEF_FIELDS(ret_type, is_shared);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Updates mask, break if all bits of the mask are 0.
 */
class WhileControlStmt : public Stmt {
 public:
  Stmt *mask;
  Stmt *cond;
  WhileControlStmt(Stmt *mask, Stmt *cond) : mask(mask), cond(cond) {
    QD_STMT_REG_FIELDS;
  }

  QD_STMT_DEF_FIELDS(mask, cond);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * Jump to the next loop iteration, i.e., `continue` in C++.
 */
class ContinueStmt : public Stmt {
 public:
  // This is the loop on which this continue stmt has effects. It can be either
  // an offloaded task, or a for/while loop inside the kernel.
  Stmt *scope;

  ContinueStmt() : scope(nullptr) {
    QD_STMT_REG_FIELDS;
  }

  // For top-level loops, since they are parallelized to multiple threads (on
  // either CPU or GPU), `continue` becomes semantically equivalent to `return`.
  //
  // Caveat:
  // We should wrap each backend's kernel body into a function (as LLVM does).
  // The reason is that, each thread may handle more than one element,
  // depending on the backend's implementation.
  //
  // For example, CUDA uses grid-stride loops, the snippet below illustrates
  // the idea:
  //
  // __global__ foo_kernel(...) {
  //   for (int i = lower; i < upper; i += gridDim) {
  //     auto coord = compute_coords(i);
  //     // run_foo_kernel is produced by codegen
  //     run_foo_kernel(coord);
  //   }
  // }
  //
  // If run_foo_kernel() is directly inlined within foo_kernel(), `return`
  // could prematurely terminate the entire kernel.

  QD_STMT_DEF_FIELDS(scope);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * A decoration statement. The decorated "operands" will keep this decoration.
 */
class DecorationStmt : public Stmt {
 public:
  enum class Decoration : uint32_t { kUnknown, kLoopUnique };

  Stmt *operand;
  std::vector<uint32_t> decoration;

  DecorationStmt(Stmt *operand, const std::vector<uint32_t> &decoration);

  bool same_operation(DecorationStmt *o) const {
    return false;
  }

  bool is_cast() const {
    return false;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool dead_instruction_eliminable() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(operand, decoration);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A unary operation. The field |cast_type| is used only when is_cast() is true.
 */
class UnaryOpStmt : public Stmt {
 public:
  UnaryOpType op_type;
  Stmt *operand;
  DataType cast_type;

  UnaryOpStmt(UnaryOpType op_type, Stmt *operand, const DebugInfo &dbg_info = DebugInfo());

  bool same_operation(UnaryOpStmt *o) const;
  bool is_cast() const;

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, op_type, operand, cast_type);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Load a kernel argument. The data type should be known when constructing this
 * statement. |is_ptr| should be true iff the result can be used as a base
 * pointer of an ExternalPtrStmt. |arg_depth| indicates the nested depth in the
 * argpack of this value. |argpack_ptr| holds buffer for argpack, only valid if
 * |arg_depth| > 0.
 */
class ArgLoadStmt : public Stmt {
 public:
  std::vector<int> arg_id;

  /* TODO(zhanlue): more organized argument-type information

     ArgLoadStmt is able to load everything passed into the kernel,
     including but not limited to: scalar, matrix, snode_tree_types(WIP),
     ndarray, ...

     Therefore we need to add a field to indicate the type of the argument. For
     now, only "is_ptr" is needed.

  */
  bool is_ptr;

  bool create_load;

  ArgLoadStmt(const std::vector<int> &arg_id,
              const DataType &dt,
              bool is_ptr,
              bool create_load,
              const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), arg_id(arg_id), is_ptr(is_ptr), create_load(create_load) {
    this->ret_type = dt;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, arg_id, is_ptr);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A random value. For i32, u32, i64, and u64, the result is randomly sampled
 * from all possible values with equal probability. For f32 and f64 data types,
 * the result is uniformly sampled in the interval [0, 1).
 * When Quadrants runtime initializes, each CUDA thread / CPU thread gets a
 * different (but deterministic as long as the thread id doesn't change)
 * random seed. Each invocation of a RandStmt compiles to a call of a
 * deterministic PRNG to generate a random value in the backend.
 */
class RandStmt : public Stmt {
 public:
  explicit RandStmt(const DataType &dt, const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info) {
    ret_type = dt;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A binary operation.
 */
class BinaryOpStmt : public Stmt {
 public:
  BinaryOpType op_type;
  Stmt *lhs, *rhs;
  bool is_bit_vectorized;  // TODO: remove this field

  BinaryOpStmt(BinaryOpType op_type,
               Stmt *lhs,
               Stmt *rhs,
               bool is_bit_vectorized = false,
               const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), op_type(op_type), lhs(lhs), rhs(rhs), is_bit_vectorized(is_bit_vectorized) {
    QD_ASSERT(!lhs->is<AllocaStmt>());
    QD_ASSERT(!rhs->is<AllocaStmt>());
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, op_type, lhs, rhs, is_bit_vectorized);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A ternary operation. Currently "select" (the ternary conditional operator,
 * "?:" in C++) is the only supported ternary operation.
 */
class TernaryOpStmt : public Stmt {
 public:
  TernaryOpType op_type;
  Stmt *op1, *op2, *op3;

  TernaryOpStmt(TernaryOpType op_type, Stmt *op1, Stmt *op2, Stmt *op3, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), op_type(op_type), op1(op1), op2(op2), op3(op3) {
    QD_ASSERT(!op1->is<AllocaStmt>());
    QD_ASSERT(!op2->is<AllocaStmt>());
    QD_ASSERT(!op3->is<AllocaStmt>());
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, op1, op2, op3);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * An atomic operation.
 */
class AtomicOpStmt : public Stmt, public ir_traits::Store, public ir_traits::Load {
 public:
  AtomicOpType op_type;
  Stmt *dest, *val;
  // Only used when `op_type == AtomicOpType::cas`. For all other atomic ops this is `nullptr` and ignored.
  // CAS uses three operands (dest, expected, val) and returns the value originally at `dest`; the success
  // flag is recovered by the user via `(returned == expected)`.
  Stmt *expected;
  bool is_reduction;

  AtomicOpStmt(AtomicOpType op_type, Stmt *dest, Stmt *val, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), op_type(op_type), dest(dest), val(val), expected(nullptr), is_reduction(false) {
    QD_STMT_REG_FIELDS;
  }

  AtomicOpStmt(AtomicOpType op_type, Stmt *dest, Stmt *expected, Stmt *val, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), op_type(op_type), dest(dest), val(val), expected(expected), is_reduction(false) {
    QD_STMT_REG_FIELDS;
  }

  static std::unique_ptr<AtomicOpStmt> make_for_reduction(AtomicOpType op_type, Stmt *dest, Stmt *val) {
    auto stmt = std::make_unique<AtomicOpStmt>(op_type, dest, val);
    stmt->is_reduction = true;
    return stmt;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    return dest;
  }

  Stmt *get_store_data() const override {
    return nullptr;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return dest;
  }

  QD_STMT_DEF_FIELDS(ret_type, op_type, dest, val, expected);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * An external pointer. |base_ptr| should be ArgLoadStmt with
 * |is_ptr| == true.
 */
class ExternalPtrStmt : public Stmt {
 public:
  Stmt *base_ptr;

  std::vector<Stmt *> indices;

  // Number of dimensions of external shape
  int ndim;

  // Shape of element type
  std::vector<int> element_shape;

  // irpass::vectorize_half2() will override the ret_type of ExternalPtrStmt.
  // We use "overrided_dtype" to prevent type inference from
  // irpass::type_check()
  bool overrided_dtype = false;

  bool is_grad = false;
  BoundaryMode boundary{BoundaryMode::kUnsafe};

  ExternalPtrStmt(Stmt *base_ptr,
                  const std::vector<Stmt *> &indices,
                  bool is_grad = false,
                  BoundaryMode boundary = BoundaryMode::kUnsafe);

  ExternalPtrStmt(Stmt *base_ptr,
                  const std::vector<Stmt *> &indices,
                  int ndim,
                  const std::vector<int> &element_shape,
                  bool is_grad = false,
                  BoundaryMode boundary = BoundaryMode::kUnsafe);

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, base_ptr, indices, is_grad);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A global pointer, currently only able to represent an address in a SNode.
 * When |activate| is true, this statement activates the address it points to,
 * so it has "global side effect" in this case.
 * After the "lower_access" pass, all GlobalPtrStmts should be lowered into
 * SNodeLookupStmts and GetChStmts, and should not appear in the final lowered
 * IR.
 */
class GlobalPtrStmt : public Stmt {
 public:
  SNode *snode;
  std::vector<Stmt *> indices;
  bool activate;
  bool is_cell_access;
  bool is_bit_vectorized;  // for bit_loop_vectorize pass

  GlobalPtrStmt(SNode *snode,
                const std::vector<Stmt *> &indices,
                bool activate = true,
                bool is_cell_access = false,
                const DebugInfo &dbg_info = DebugInfo());

  bool has_global_side_effect() const override {
    return activate;
  }

  bool common_statement_eliminable() const override {
    return true;
  }

  QD_STMT_DEF_FIELDS(ret_type, snode, indices, activate, is_bit_vectorized);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * An "abstract" pointer for an element of a MatrixField, which logically
 * contains a matrix of GlobalPtrStmts. Upon construction, only snodes, indices,
 * dynamic_indexable, dynamic_index_stride and activate are initialized. After
 * the lower_matrix_ptr pass, this stmt will either be eliminated (constant
 * index) or have ptr_base initialized (dynamic index or whole-matrix access).
 */
class MatrixOfGlobalPtrStmt : public Stmt {
 public:
  std::vector<SNode *> snodes;
  std::vector<Stmt *> indices;
  Stmt *ptr_base{nullptr};
  bool dynamic_indexable{false};
  int dynamic_index_stride{0};
  bool activate{true};

  MatrixOfGlobalPtrStmt(const std::vector<SNode *> &snodes,
                        const std::vector<Stmt *> &indices,
                        bool dynamic_indexable,
                        int dynamic_index_stride,
                        DataType dt,
                        bool activate = true);

  bool has_global_side_effect() const override {
    return activate;
  }

  bool common_statement_eliminable() const override {
    return true;
  }

  QD_STMT_DEF_FIELDS(ret_type, snodes, indices, ptr_base, dynamic_indexable, dynamic_index_stride, activate);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A matrix of MatrixPtrStmts. The purpose of this stmt is to handle matrix
 * slice and vector swizzle. This stmt will be eliminated after the
 * lower_matrix_ptr pass.
 *
 * TODO(yi/zhanlue): Keep scalarization pass alive for MatrixOfMatrixPtrStmt
 * operations even with real_matrix_scalarize=False
 */
class MatrixOfMatrixPtrStmt : public Stmt {
 public:
  std::vector<Stmt *> stmts;

  MatrixOfMatrixPtrStmt(const std::vector<Stmt *> &stmts, DataType dt);

  QD_STMT_DEF_FIELDS(ret_type, stmts);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A pointer to an element of a matrix.
 */
class MatrixPtrStmt : public Stmt {
 public:
  Stmt *origin{nullptr};
  Stmt *offset{nullptr};

  MatrixPtrStmt(Stmt *, Stmt *, const DebugInfo & = DebugInfo());

  /* TODO(zhanlue/yi): Unify semantics of offset in MatrixPtrStmt

    There is a hack in MatrixPtrStmt in terms of the semantics of "offset",
    where "offset" can be interpreted as "number of bytes" or "index" in
    different upper-level code paths

    Here we created this offset_used_as_index() function to help indentify
    "offset"'s semantic, but in the end we should unify these two semantics.
  */
  bool offset_used_as_index() const {
    if (origin->is<AllocaStmt>() || origin->is<GlobalTemporaryStmt>() || origin->is<ExternalPtrStmt>() ||
        origin->is<MatrixPtrStmt>()) {
      QD_ASSERT_INFO(origin->ret_type.ptr_removed()->is<TensorType>(),
                     "MatrixPtrStmt can only be used for TensorType.");
      return true;
    }
    return false;
  }

  std::vector<int> get_origin_shape() const {
    if (offset_used_as_index()) {
      return origin->ret_type.ptr_removed()->cast<TensorType>()->get_shape();
    }
    QD_NOT_IMPLEMENTED;
  }

  bool is_unlowered_global_ptr() const {
    return origin->is<GlobalPtrStmt>();
  }

  bool has_global_side_effect() const override {
    // After access lowered, activate info will be recorded in SNodeLookupStmt's
    // activate for AOS sparse data structure. We don't support SOA sparse data
    // structure for now.
    return false;
  }

  bool common_statement_eliminable() const override;

  QD_STMT_DEF_FIELDS(ret_type, origin, offset);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * An operation to a SNode (not necessarily a leaf SNode).
 */
class SNodeOpStmt : public Stmt, public ir_traits::Store {
 public:
  SNodeOpType op_type;
  SNode *snode;
  Stmt *ptr;
  Stmt *val;

  SNodeOpStmt(SNodeOpType op_type,
              SNode *snode,
              Stmt *ptr,
              Stmt *val = nullptr,
              const DebugInfo &dbg_info = DebugInfo());

  static bool activation_related(SNodeOpType op);

  static bool need_activation(SNodeOpType op);

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    if (op_type == SNodeOpType::allocate) {
      return std::vector<Stmt *>{val, ptr};
    } else {
      return nullptr;
    }
  }

  Stmt *get_store_data() const override {
    return nullptr;
  }

  QD_STMT_DEF_FIELDS(ret_type, op_type, snode, ptr, val);
  QD_DEFINE_ACCEPT_AND_CLONE
};

// TODO: remove this
// (penguinliong) This Stmt is used for ND-arrays. This is
// subject to change in the future.
class ExternalTensorShapeAlongAxisStmt : public Stmt {
 public:
  int axis;
  std::vector<int> arg_id;

  ExternalTensorShapeAlongAxisStmt(int axis, const std::vector<int> &arg_id, const DebugInfo &dbg_info = DebugInfo());

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, axis, arg_id);
  QD_DEFINE_ACCEPT_AND_CLONE
};

class ExternalTensorBasePtrStmt : public Stmt {
 public:
  std::vector<int> arg_id;
  bool is_grad;

  ExternalTensorBasePtrStmt(const std::vector<int> &arg_id, bool is_grad, const DebugInfo &dbg_info = DebugInfo());

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, arg_id, is_grad);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * An assertion.
 * If |cond| is false, print the formatted |text| with |args|, and terminate
 * the program.
 */
class AssertStmt : public Stmt {
 public:
  Stmt *cond;
  std::string text;
  std::vector<Stmt *> args;

  AssertStmt(Stmt *cond,
             const std::string &text,
             const std::vector<Stmt *> &args,
             const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), cond(cond), text(text), args(args) {
    QD_ASSERT(cond);
    QD_STMT_REG_FIELDS;
  }

  QD_STMT_DEF_FIELDS(cond, text, args);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Call an external (C++) function.
 */
class ExternalFuncCallStmt : public Stmt, public ir_traits::Store, public ir_traits::Load {
 public:
  enum Type { SHARED_OBJECT = 0, ASSEMBLY = 1, BITCODE = 2 };

  Type type;
  void *so_func;            // SHARED_OBJECT
  std::string asm_source;   // ASM
  std::string bc_filename;  // BITCODE
  std::string bc_funcname;  // BITCODE
  std::vector<Stmt *> arg_stmts;
  std::vector<Stmt *> output_stmts;  // BITCODE doesn't use this

  ExternalFuncCallStmt(Type type,
                       void *so_func,
                       std::string asm_source,
                       std::string bc_filename,
                       std::string bc_funcname,
                       const std::vector<Stmt *> &arg_stmts,
                       const std::vector<Stmt *> &output_stmts)
      : type(type),
        so_func(so_func),
        asm_source(asm_source),
        bc_filename(bc_filename),
        bc_funcname(bc_funcname),
        arg_stmts(arg_stmts),
        output_stmts(output_stmts) {
    QD_STMT_REG_FIELDS;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    if (type == ExternalFuncCallStmt::BITCODE) {
      return arg_stmts;
    } else {
      return output_stmts;
    }
  }

  Stmt *get_store_data() const override {
    return nullptr;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return arg_stmts;
  }

  QD_STMT_DEF_FIELDS(type, so_func, asm_source, bc_filename, bc_funcname, arg_stmts, output_stmts);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A hint to the Quadrants compiler about the relation of the values of two
 * statements.
 * This statement simply returns the input statement at the backend, and hints
 * the Quadrants compiler that |base| + |low| <= |input| < |base| + |high|.
 */
class RangeAssumptionStmt : public Stmt {
 public:
  Stmt *input;
  Stmt *base;
  int low, high;

  RangeAssumptionStmt(Stmt *input, Stmt *base, int low, int high, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), input(input), base(base), low(low), high(high) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, input, base, low, high);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A hint to the Quadrants compiler that a statement has unique values among
 * the top-level loop. This statement simply returns the input statement at
 * the backend, and hints the Quadrants compiler that this statement never
 * evaluate to the same value across different iterations of the top-level
 * loop. This statement's value set among all iterations of the top-level loop
 * also covers all active indices of each SNodes with id in the |covers| field
 * of this statement. Since this statement can only evaluate to one value,
 * the SNodes with id in the |covers| field should have only one dimension.
 */
class LoopUniqueStmt : public Stmt {
 public:
  Stmt *input;
  std::unordered_set<int> covers;  // Stores SNode id
  // std::unordered_set<> provides operator==, and StmtFieldManager will
  // use that to check if two LoopUniqueStmts are the same.

  LoopUniqueStmt(Stmt *input, const std::vector<SNode *> &covers, const DebugInfo &dbg_info = DebugInfo());

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, input, covers);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A load from a global address, including SNodes, external arrays, TLS, BLS,
 * and global temporary variables.
 */
class GlobalLoadStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *src;
  // When true, codegen emits a volatile load (LLVM `load volatile`, lowered to PTX `ld.volatile.global` /
  // unhoistable AMDGPU `global_load_*`; SPIR-V `OpLoad` with the `Volatile` `MemoryAccess` mask).  Loop-invariant
  // caching, redundant-load elimination, and the CUDA `!invariant.load` metadata are suppressed for volatile
  // loads so the compiler cannot fold or hoist the access.  Used by `qd.volatile_load(target)` to implement
  // spin-wait patterns (e.g. decoupled-look-back scans) where another thread / block writes the cell and the
  // reader must observe the update on every iteration.
  bool is_volatile;

  explicit GlobalLoadStmt(Stmt *src, const DebugInfo &dbg_info = DebugInfo())
      : GlobalLoadStmt(src, /*is_volatile=*/false, dbg_info) {
  }

  GlobalLoadStmt(Stmt *src, bool is_volatile, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), src(src), is_volatile(is_volatile) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return src;
  }

  QD_STMT_DEF_FIELDS(ret_type, src, is_volatile);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * A store to a global address, including SNodes, external arrays, TLS, BLS,
 * and global temporary variables.
 */
class GlobalStoreStmt : public Stmt, public ir_traits::Store {
 public:
  Stmt *dest;
  Stmt *val;

  GlobalStoreStmt(Stmt *dest, Stmt *val, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), dest(dest), val(val) {
    QD_STMT_REG_FIELDS;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    return dest;
  }

  Stmt *get_store_data() const override {
    return val;
  }

  QD_STMT_DEF_FIELDS(ret_type, dest, val);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * A load from a local variable, i.e., an "alloca".
 */
class LocalLoadStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *src;

  explicit LocalLoadStmt(Stmt *src, const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info), src(src) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return src;
  }

  QD_STMT_DEF_FIELDS(ret_type, src);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * A store to a local variable, i.e., an "alloca".
 */
class LocalStoreStmt : public Stmt, public ir_traits::Store {
 public:
  Stmt *dest;
  Stmt *val;

  LocalStoreStmt(Stmt *dest, Stmt *val, const DebugInfo &dbg_info = DebugInfo()) : dest(dest), val(val) {
    QD_ASSERT(dest->is<AllocaStmt>() || dest->is<MatrixPtrStmt>() || dest->is<MatrixOfMatrixPtrStmt>() ||
              dest->is<GetElementStmt>());
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool dead_instruction_eliminable() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override {
    return dest;
  }

  Stmt *get_store_data() const override {
    return val;
  }

  QD_STMT_DEF_FIELDS(ret_type, dest, val);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

/**
 * Same as "if (cond) true_statements; else false_statements;" in C++.
 * |true_mask| and |false_mask| are used to support vectorization.
 */
class IfStmt : public Stmt {
 public:
  Stmt *cond;
  std::unique_ptr<Block> true_statements, false_statements;

  explicit IfStmt(Stmt *cond, const DebugInfo &dbg_info = DebugInfo());

  // Use these setters to set Block::parent_stmt at the same time.
  void set_true_statements(std::unique_ptr<Block> &&new_true_statements);
  void set_false_statements(std::unique_ptr<Block> &&new_false_statements);

  bool is_container_statement() const override {
    return true;
  }

  std::unique_ptr<Stmt> clone() const override;

  QD_STMT_DEF_FIELDS(cond);
  QD_DEFINE_ACCEPT
};

/**
 * Print the contents in this statement. Each entry in the contents can be
 * either a statement or a string, and they are printed one by one, separated
 * by a comma and a space.
 */
class PrintStmt : public Stmt {
 public:
  using EntryType = std::variant<Stmt *, std::string>;
  using FormatType = std::optional<std::string>;
  const std::vector<EntryType> contents;
  const std::vector<FormatType> formats;

  PrintStmt(const std::vector<EntryType> &contents_, const std::vector<FormatType> &formats_)
      : contents(contents_), formats(formats_) {
    QD_STMT_REG_FIELDS;
  }

  template <typename... Args>
  explicit PrintStmt(Stmt *t, Args &&...args) : contents(make_entries(t, std::forward<Args>(args)...)) {
    QD_STMT_REG_FIELDS;
  }

  template <typename... Args>
  explicit PrintStmt(const std::string &str, Args &&...args)
      : contents(make_entries(str, std::forward<Args>(args)...)) {
    QD_STMT_REG_FIELDS;
  }

  QD_STMT_DEF_FIELDS(ret_type, contents);
  QD_DEFINE_ACCEPT_AND_CLONE

 private:
  static void make_entries_helper(std::vector<PrintStmt::EntryType> &entries) {
  }

  template <typename T, typename... Args>
  static void make_entries_helper(std::vector<PrintStmt::EntryType> &entries, T &&t, Args &&...values) {
    entries.push_back(EntryType{t});
    make_entries_helper(entries, std::forward<Args>(values)...);
  }

  template <typename... Args>
  static std::vector<EntryType> make_entries(Args &&...values) {
    std::vector<EntryType> ret;
    make_entries_helper(ret, std::forward<Args>(values)...);
    return ret;
  }
};

/**
 * A constant value.
 */
class ConstStmt : public Stmt {
 public:
  TypedConstant val;

  explicit ConstStmt(const TypedConstant &val, const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info), val(val) {
    ret_type = val.dt;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, val);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A general range for, similar to "for (i = begin; i < end; i++) body;" in C++.
 * When |reversed| is true, the for loop is reversed, i.e.,
 * "for (i = end - 1; i >= begin; i--) body;".
 * When the statement is in the top level before offloading, it will be
 * offloaded to a parallel for loop. Otherwise, it will be offloaded to a
 * serial for loop.
 */
class RangeForStmt : public Stmt {
 public:
  Stmt *begin, *end;
  std::unique_ptr<Block> body;
  bool reversed;
  bool is_bit_vectorized;
  int num_cpu_threads;
  int block_dim;
  bool strictly_serialized;
  std::string range_hint;
  int stream_parallel_group_id{0};
  // Per-kernel `qd.graph_parallel_context()` region id (0 outside any region). Propagated from
  // `FrontendForStmt::graph_parallel_region_id` by `lower_ast.cpp` and on to `OffloadedStmt` by `offload.cpp`. See
  // ForLoopConfig comment in `frontend_ir.h`.
  int graph_parallel_region_id{0};
  // `cp_id` of the enclosing `qd.checkpoint(...)` block (`-1` outside any checkpoint). Propagated from
  // `FrontendForStmt::checkpoint_id` by `lower_ast.cpp`, then carried into the post-offload
  // `OffloadedStmt::checkpoint_id` by `offload.cpp`. See ForLoopConfig comment in `frontend_ir.h` for the full
  // pipeline.
  int checkpoint_id{-1};
  // Innermost enclosing `graph_do_while` level id (-1 if none). Propagated to the OffloadedStmt at offload time so the
  // runtime can reconstruct nested graph_do_while loops. See graph_do_while docs.
  int graph_do_while_level_id{-1};
  std::string loop_name;
  // Registers per thread that the GPU kernel of this loop may use, 0 for no cap. Propagated from
  // `FrontendForStmt::max_registers` by `lower_ast.cpp` and on to `OffloadedStmt` by `offload.cpp`.
  int max_registers{0};

  RangeForStmt(Stmt *begin,
               Stmt *end,
               std::unique_ptr<Block> &&body,
               bool is_bit_vectorized,
               int num_cpu_threads,
               int block_dim,
               bool strictly_serialized,
               std::string range_hint = "",
               std::string loop_name = "");

  bool is_container_statement() const override {
    return true;
  }

  void reverse() {
    reversed = !reversed;
  }

  std::unique_ptr<Stmt> clone() const override;

  QD_STMT_DEF_FIELDS(begin,
                     end,
                     reversed,
                     is_bit_vectorized,
                     num_cpu_threads,
                     block_dim,
                     strictly_serialized,
                     stream_parallel_group_id,
                     graph_parallel_region_id,
                     checkpoint_id,
                     graph_do_while_level_id,
                     max_registers);
  QD_DEFINE_ACCEPT
};

/**
 * A parallel for loop over a SNode, similar to "for i in snode: body"
 * in Python. This statement must be at the top level before offloading.
 */
class StructForStmt : public Stmt {
 public:
  SNode *snode;
  std::unique_ptr<Block> body;
  std::unique_ptr<Block> block_initialization;
  std::unique_ptr<Block> block_finalization;
  std::vector<int> index_offsets;
  bool is_bit_vectorized;
  int num_cpu_threads;
  int block_dim;
  MemoryAccessOptions mem_access_opt;
  int stream_parallel_group_id{0};
  // See `RangeForStmt::graph_parallel_region_id` -- same lifecycle.
  int graph_parallel_region_id{0};
  // See `RangeForStmt::checkpoint_id` -- same lifecycle, same `-1` sentinel.
  int checkpoint_id{-1};
  int graph_do_while_level_id{-1};
  std::string loop_name;
  // See `RangeForStmt::max_registers` -- same lifecycle.
  int max_registers{0};

  StructForStmt(SNode *snode,
                std::unique_ptr<Block> &&body,
                bool is_bit_vectorized,
                int num_cpu_threads,
                int block_dim);

  bool is_container_statement() const override {
    return true;
  }

  std::unique_ptr<Stmt> clone() const override;

  QD_STMT_DEF_FIELDS(snode,
                     index_offsets,
                     is_bit_vectorized,
                     num_cpu_threads,
                     block_dim,
                     mem_access_opt,
                     stream_parallel_group_id,
                     graph_parallel_region_id,
                     checkpoint_id,
                     graph_do_while_level_id,
                     max_registers);
  QD_DEFINE_ACCEPT
};

/**
 * meshfor
 */
class MeshForStmt : public Stmt {
 public:
  mesh::Mesh *mesh;
  std::unique_ptr<Block> body;
  bool is_bit_vectorized;
  int num_cpu_threads;
  int block_dim;
  mesh::MeshElementType major_from_type;
  std::unordered_set<mesh::MeshElementType> major_to_types{};
  std::unordered_set<mesh::MeshRelationType> minor_relation_types{};
  MemoryAccessOptions mem_access_opt;
  int graph_do_while_level_id{-1};
  // See `RangeForStmt::max_registers` -- same lifecycle.
  int max_registers{0};

  MeshForStmt(mesh::Mesh *mesh,
              mesh::MeshElementType element_type,
              std::unique_ptr<Block> &&body,
              bool is_bit_vectorized,
              int num_cpu_threads,
              int block_dim);

  bool is_container_statement() const override {
    return true;
  }

  std::unique_ptr<Stmt> clone() const override;

  QD_STMT_DEF_FIELDS(mesh,
                     is_bit_vectorized,
                     num_cpu_threads,
                     block_dim,
                     major_from_type,
                     major_to_types,
                     minor_relation_types,
                     mem_access_opt,
                     graph_do_while_level_id,
                     max_registers);
  QD_DEFINE_ACCEPT
};

/**
 * Call an inline Quadrants function.
 */
class FuncCallStmt : public Stmt, public ir_traits::Store {
 public:
  Function *func;
  std::vector<Stmt *> args;
  bool global_side_effect{true};

  FuncCallStmt(Function *func, const std::vector<Stmt *> &args);

  bool has_global_side_effect() const override {
    return global_side_effect;
  }

  // IR Trait: Store
  stmt_refs get_store_destination() const override;

  Stmt *get_store_data() const override {
    return nullptr;
  }

  QD_STMT_DEF_FIELDS(ret_type, func, args);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A reference to a variable.
 */
class ReferenceStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *var;
  bool global_side_effect{false};

  explicit ReferenceStmt(Stmt *var, const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info), var(var) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return global_side_effect;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return var;
  }

  QD_STMT_DEF_FIELDS(ret_type, var);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Gets an element from a struct
 */
class GetElementStmt : public Stmt {
 public:
  Stmt *src;
  std::vector<int> index;
  GetElementStmt(Stmt *src, const std::vector<int> &index, const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), src(src), index(index) {
    QD_STMT_REG_FIELDS;
  }

  QD_STMT_DEF_FIELDS(ret_type, src, index);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Exit the kernel or function with a return value.
 */
class ReturnStmt : public Stmt {
 public:
  std::vector<Stmt *> values;

  explicit ReturnStmt(const std::vector<Stmt *> &values) : values(values) {
    QD_STMT_REG_FIELDS;
  }

  explicit ReturnStmt(Stmt *value) : values({value}) {
    QD_STMT_REG_FIELDS;
  }

  std::vector<DataType> element_types() {
    std::vector<DataType> ele_types;
    for (auto &x : values) {
      ele_types.push_back(x->element_type());
    }
    return ele_types;
  }

  std::string values_raw_names() {
    std::string names;
    for (auto &x : values) {
      names += x->raw_name() + ", ";
    }
    names.pop_back();
    names.pop_back();
    return names;
  }

  QD_STMT_DEF_FIELDS(values);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A serial while-true loop. |mask| is to support vectorization.
 */
class WhileStmt : public Stmt {
 public:
  Stmt *mask;
  std::unique_ptr<Block> body;

  explicit WhileStmt(std::unique_ptr<Block> &&body);

  bool is_container_statement() const override {
    return true;
  }

  std::unique_ptr<Stmt> clone() const override;

  QD_STMT_DEF_FIELDS(mask);
  QD_DEFINE_ACCEPT
};

// TODO: remove this (replace with input + ConstStmt(offset))
class IntegerOffsetStmt : public Stmt {
 public:
  Stmt *input;
  int64 offset;

  IntegerOffsetStmt(Stmt *input, int64 offset) : input(input), offset(offset) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, input, offset);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * All indices of an address fused together.
 */
class LinearizeStmt : public Stmt {
 public:
  std::vector<Stmt *> inputs;
  std::vector<int> strides;

  LinearizeStmt(const std::vector<Stmt *> &inputs, const std::vector<int> &strides) : inputs(inputs), strides(strides) {
    QD_ASSERT(inputs.size() == strides.size());
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, inputs, strides);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * The SNode root.
 */
class GetRootStmt : public Stmt {
 public:
  explicit GetRootStmt(SNode *root = nullptr) : root_(root) {
    if (this->root_ != nullptr) {
      while (this->root_->parent) {
        this->root_ = this->root_->parent;
      }
    }
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, root_);
  QD_DEFINE_ACCEPT_AND_CLONE

  SNode *root() {
    return root_;
  }

  const SNode *root() const {
    return root_;
  }

 private:
  SNode *root_;
};

/**
 * Lookup a component of a SNode.
 */
class SNodeLookupStmt : public Stmt {
 public:
  SNode *snode;
  Stmt *input_snode;
  Stmt *input_index;
  bool activate;

  SNodeLookupStmt(SNode *snode, Stmt *input_snode, Stmt *input_index, bool activate)
      : snode(snode), input_snode(input_snode), input_index(input_index), activate(activate) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return activate;
  }

  bool common_statement_eliminable() const override {
    return true;
  }

  QD_STMT_DEF_FIELDS(ret_type, snode, input_snode, input_index, activate);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Get a child of a SNode on the hierarchical SNode tree.
 */
class GetChStmt : public Stmt {
 public:
  Stmt *input_ptr;
  SNode *input_snode, *output_snode;
  int chid;
  bool is_bit_vectorized;
  // irpass::vectorize_half2() will override the ret_type of GetChStmt.
  // We use "overrided_dtype" to prevent type inference from
  // irpass::type_check()
  bool overrided_dtype = false;

  GetChStmt(Stmt *input_ptr, int chid, bool is_bit_vectorized = false, const DebugInfo &dbg_info = DebugInfo());
  GetChStmt(Stmt *input_ptr,
            SNode *snode,
            int chid,
            bool is_bit_vectorized = false,
            const DebugInfo &dbg_info = DebugInfo());

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, input_ptr, input_snode, output_snode, chid, is_bit_vectorized);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * The statement corresponding to an offloaded task.
 */
class OffloadedStmt : public Stmt {
 public:
  using TaskType = OffloadedTaskType;

  Kernel *kernel_;
  TaskType task_type;
  Arch device;
  SNode *snode{nullptr};
  std::size_t begin_offset{0};
  std::size_t end_offset{0};
  bool const_begin{false};
  bool const_end{false};
  int32 begin_value{0};
  int32 end_value{0};
  int grid_dim{1};
  int block_dim{1};
  bool reversed{false};
  bool is_bit_vectorized{false};
  int num_cpu_threads{1};
  Stmt *end_stmt{nullptr};
  std::string range_hint = "";
  std::string loop_name;
  // Registers per thread that the GPU kernel of this task may use, 0 for no cap. Set by `offload.cpp` from the source
  // `RangeForStmt` / `StructForStmt` / `MeshForStmt`; the CUDA codegen turns it into the kernel's `.maxnreg`.
  int max_registers{0};

  mesh::Mesh *mesh{nullptr};
  mesh::MeshElementType major_from_type;
  std::unordered_set<mesh::MeshElementType> major_to_types;
  std::unordered_set<mesh::MeshRelationType> minor_relation_types;

  std::unordered_map<mesh::MeshElementType, Stmt *> owned_offset_local;  // |owned_offset[idx]|
  std::unordered_map<mesh::MeshElementType, Stmt *> total_offset_local;  // |total_offset[idx]|
  std::unordered_map<mesh::MeshElementType, Stmt *> owned_num_local;     // |owned_offset[idx+1] - owned_offset[idx]|
  std::unordered_map<mesh::MeshElementType, Stmt *> total_num_local;     // |total_offset[idx+1] - total_offset[idx]|

  std::vector<int> index_offsets;

  std::unique_ptr<Block> tls_prologue;
  std::unique_ptr<Block> mesh_prologue;  // mesh-for only block
  std::unique_ptr<Block> bls_prologue;
  std::unique_ptr<Block> body;
  std::unique_ptr<Block> bls_epilogue;
  std::unique_ptr<Block> tls_epilogue;
  std::size_t tls_size{1};  // avoid allocating dynamic memory with 0 byte
  std::size_t bls_size{0};
  MemoryAccessOptions mem_access_opt;
  int stream_parallel_group_id{0};
  // Per-kernel `qd.graph_parallel_context()` region id (0 outside any region). Set by `offload.cpp` from the source
  // `RangeForStmt` / `StructForStmt`. The CUDA LLVM codegen copies it into `OffloadedTask::graph_parallel_region_id`
  // so the GraphManager keeps adjacent regions' fork/join groups apart.
  int graph_parallel_region_id{0};
  // `cp_id` of the enclosing `qd.checkpoint(...)` block for this offloaded task (`-1` outside any checkpoint). Set by
  // `offload.cpp` from the source `RangeForStmt::checkpoint_id` / `StructForStmt::checkpoint_id`. Read by the CUDA /
  // AMDGPU LLVM codegen to populate `OffloadedTask::checkpoint_id`, which the GraphManager will consume in slice 1c.
  int checkpoint_id{-1};
  // Innermost enclosing `graph_do_while` level id (-1 if none), propagated from the source for-stmt (or, for serial
  // bound/listgen tasks, from the for-stmt that flushed them). The runtime uses these per-task tags plus the
  // launch-context level table to rebuild nested graph_do_while loops.
  int graph_do_while_level_id{-1};

  // Kernel-wide index of this task among the kernel's offloaded tasks (`-1` until numbered). Set unconditionally
  // by `compile_kernel_to_module` before per-task codegen; currently read only to give QD_DUMP_CFG per-task CFG
  // dumps a stable, collision-free `_task<N>` suffix. Pure metadata: never affects the compiled result.
  int task_index{-1};

  // Pre-chunking loop trip-count `SizeExpr` captured by `determine_ad_stack_size`. Set on adstack-bearing
  // range-for tasks before `make_cpu_per_worker_range_for` rewrites the loop into per-thread chunks, so the
  // SizeExpr still describes the original user-loop bound (handles both compile-time constants and
  // runtime-bounded shapes like `for j in range(field[i])` via the same `FieldLoad` / `ExternalTensorRead` /
  // `MaxOverRange` grammar `compute_bounded_adstack_size` already uses for per-thread stack sizing). Read by
  // `analyze_adstack_static_bounds` at codegen time, serialised into `StaticAdStackBoundExpr::loop_iter_size_expr`,
  // and evaluated at launch time as the per-task row-claim upper bound for the float-heap clip.
  std::shared_ptr<SizeExpr> pre_chunk_loop_trip_count_expr;

  OffloadedStmt(TaskType task_type, Arch arch, Kernel *kernel);

  std::string task_name() const;

  static std::string task_type_name(TaskType tt);

  bool has_body() const {
    return task_type != TaskType::listgen && task_type != TaskType::gc;
  }

  Callable *get_callable() const override {
    return (Callable *)kernel_;
  }

  bool is_container_statement() const override {
    return has_body();
  }

  std::unique_ptr<Stmt> clone() const override;

  void all_blocks_accept(IRVisitor *visitor, bool skip_mesh_prologue = false);

  QD_STMT_DEF_FIELDS(ret_type /*inherited from Stmt*/,
                     task_type,
                     device,
                     snode,
                     begin_offset,
                     end_offset,
                     const_begin,
                     const_end,
                     begin_value,
                     end_value,
                     grid_dim,
                     block_dim,
                     reversed,
                     num_cpu_threads,
                     index_offsets,
                     mem_access_opt,
                     stream_parallel_group_id,
                     graph_parallel_region_id,
                     checkpoint_id,
                     graph_do_while_level_id,
                     max_registers);
  QD_DEFINE_ACCEPT
};

/**
 * The |index|-th index of the |loop|.
 */
class LoopIndexStmt : public Stmt {
 public:
  Stmt *loop;
  int index;

  LoopIndexStmt(Stmt *loop, int index) : loop(loop), index(index) {
    QD_STMT_REG_FIELDS;
  }

  bool is_mesh_index() const {
    if (auto offload = loop->cast<OffloadedStmt>()) {
      return offload->task_type == OffloadedTaskType::mesh_for;
    } else if (loop->cast<MeshForStmt>()) {
      return true;
    } else {
      return false;
    }
  }

  mesh::MeshElementType mesh_index_type() const {
    QD_ASSERT(is_mesh_index());
    if (auto offload = loop->cast<OffloadedStmt>()) {
      return offload->major_from_type;
    } else if (auto mesh_for = loop->cast<MeshForStmt>()) {
      return mesh_for->major_from_type;
    } else {
      QD_NOT_IMPLEMENTED;
    }
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, loop, index);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * thread index within a CUDA block
 * TODO: Remove this. Have a better way for retrieving thread index.
 */
class LoopLinearIndexStmt : public Stmt {
 public:
  Stmt *loop;

  explicit LoopLinearIndexStmt(Stmt *loop) : loop(loop) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, loop);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * global thread index, i.e. thread_idx() + block_idx() * block_dim()
 */
class GlobalThreadIndexStmt : public Stmt {
 public:
  explicit GlobalThreadIndexStmt() {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * The lowest |index|-th index of the |loop| among the iterations iterated by
 * the block.
 */
class BlockCornerIndexStmt : public Stmt {
 public:
  Stmt *loop;
  int index;

  BlockCornerIndexStmt(Stmt *loop, int index) : loop(loop), index(index) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, loop, index);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A global temporary variable, located at |offset| in the global temporary
 * buffer.
 */
class GlobalTemporaryStmt : public Stmt {
 public:
  std::size_t offset;

  GlobalTemporaryStmt(std::size_t offset, const DataType &ret_type) : offset(offset) {
    this->ret_type = ret_type;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, offset);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A thread-local pointer, located at |offset| in the thread-local storage.
 */
class ThreadLocalPtrStmt : public Stmt {
 public:
  std::size_t offset;

  ThreadLocalPtrStmt(std::size_t offset, const DataType &ret_type) : offset(offset) {
    this->ret_type = ret_type;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, offset);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A block-local pointer, located at |offset| in the block-local storage.
 */
class BlockLocalPtrStmt : public Stmt {
 public:
  Stmt *offset;

  BlockLocalPtrStmt(Stmt *offset, const DataType &ret_type) : offset(offset) {
    this->ret_type = ret_type;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, offset);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * The statement corresponding to a clear-list task.
 */
class ClearListStmt : public Stmt {
 public:
  explicit ClearListStmt(SNode *snode);

  SNode *snode;

  QD_STMT_DEF_FIELDS(ret_type, snode);
  QD_DEFINE_ACCEPT_AND_CLONE
};

// Checks if the task represented by |stmt| contains a single ClearListStmt.
bool is_clear_list_task(const OffloadedStmt *stmt);

class InternalFuncStmt : public Stmt {
 public:
  std::string func_name;
  std::vector<Stmt *> args;
  bool with_runtime_context;

  explicit InternalFuncStmt(const std::string &func_name,
                            const std::vector<Stmt *> &args,
                            Type *ret_type = nullptr,
                            bool with_runtime_context = true)
      : func_name(func_name), args(args), with_runtime_context(with_runtime_context) {
    if (ret_type == nullptr) {
      this->ret_type = PrimitiveType::i32;
    } else {
      this->ret_type = ret_type;
    }
    QD_STMT_REG_FIELDS;
  }

  QD_STMT_DEF_FIELDS(ret_type, func_name, args, with_runtime_context);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A local AD-stack.
 */
class AdStackAllocaStmt : public Stmt {
 public:
  DataType dt;
  std::size_t max_size{0};  // 0 = adaptive
  // Compile-time captured symbolic expression for `max_size`, populated by
  // `determine_ad_stack_size` when the bound is derivable from constants and scalar field loads.
  // Host-evaluated pre-launch to size the adstack heap; null until the pre-pass runs.
  std::shared_ptr<SizeExpr> size_expr;
  // Stable identifier assigned during codegen pre-scan; indexes into the runtime adstack-metadata
  // arrays (offsets, max_sizes). -1 until the pre-scan runs.
  int stack_id{-1};

  AdStackAllocaStmt(const DataType &dt, std::size_t max_size) : dt(dt), max_size(max_size) {
    ret_type = dt;
    QD_STMT_REG_FIELDS;
  }

  std::size_t element_size_in_bytes() const {
    return data_type_size(ret_type);
  }

  std::size_t entry_size_in_bytes() const {
    return element_size_in_bytes() * 2;
  }

  std::size_t size_in_bytes() const {
    // Header is a `u64` (see `stack_init`/`stack_push`/`stack_top_primal` in runtime.cpp), so use
    // `sizeof(int64)` - not `sizeof(int32)` - to size the LLVM alloca matching the runtime layout.
    return sizeof(int64) + entry_size_in_bytes() * max_size;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, dt, max_size);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Load the top primal value of an AD-stack.
 */
class AdStackLoadTopStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *stack;

  // return the pointer to the top element instead of the stack, instead of
  // loading the value
  bool return_ptr = false;

  explicit AdStackLoadTopStmt(Stmt *stack, bool return_ptr = false) {
    QD_ASSERT(stack->is<AdStackAllocaStmt>());
    this->stack = stack;
    this->return_ptr = return_ptr;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return stack;
  }

  QD_STMT_DEF_FIELDS(ret_type, stack);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Load the top adjoint value of an AD-stack.
 */
class AdStackLoadTopAdjStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *stack;

  explicit AdStackLoadTopAdjStmt(Stmt *stack) {
    QD_ASSERT(stack->is<AdStackAllocaStmt>());
    this->stack = stack;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  bool common_statement_eliminable() const override {
    return false;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return stack;
  }

  QD_STMT_DEF_FIELDS(ret_type, stack);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Pop the top primal and adjoint values in the AD-stack.
 */
class AdStackPopStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *stack;

  explicit AdStackPopStmt(Stmt *stack) {
    QD_ASSERT(stack->is<AdStackAllocaStmt>());
    this->stack = stack;
    QD_STMT_REG_FIELDS;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    // This is to make dead store elimination not eliminate consequent pops.
    return stack;
  }

  // Mark has_global_side_effect == true to prevent being moved out of an if
  // clause in the simplify pass for now.

  QD_STMT_DEF_FIELDS(ret_type, stack);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Push a primal value to the AD-stack, and set the corresponding adjoint
 * value to 0.
 */
class AdStackPushStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *stack;
  Stmt *v;

  AdStackPushStmt(Stmt *stack, Stmt *v) {
    QD_ASSERT(stack->is<AdStackAllocaStmt>());
    this->stack = stack;
    this->v = v;
    QD_STMT_REG_FIELDS;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    // This is to make dead store elimination not eliminate consequent pushes.
    return stack;
  }

  // Mark has_global_side_effect == true to prevent being moved out of an if
  // clause in the simplify pass for now.

  QD_STMT_DEF_FIELDS(ret_type, stack, v);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Accumulate |v| to the top adjoint value of the AD-stack.
 * This statement loads and stores the adjoint data.
 */
class AdStackAccAdjointStmt : public Stmt, public ir_traits::Load {
 public:
  Stmt *stack;
  Stmt *v;

  AdStackAccAdjointStmt(Stmt *stack, Stmt *v) {
    QD_ASSERT(stack->is<AdStackAllocaStmt>());
    this->stack = stack;
    this->v = v;
    QD_STMT_REG_FIELDS;
  }

  // IR Trait: Load
  stmt_refs get_load_pointers() const override {
    return stack;
  }

  // Mark has_global_side_effect == true to prevent being moved out of an if
  // clause in the simplify pass for now.

  QD_STMT_DEF_FIELDS(ret_type, stack, v);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * A global store to one or more children of a bit struct.
 */
class BitStructStoreStmt : public Stmt {
 public:
  Stmt *ptr;
  std::vector<int> ch_ids;
  std::vector<Stmt *> values;
  bool is_atomic;

  BitStructStoreStmt(Stmt *ptr, const std::vector<int> &ch_ids, const std::vector<Stmt *> &values)
      : ptr(ptr), ch_ids(ch_ids), values(values), is_atomic(true) {
    QD_ASSERT(ch_ids.size() == values.size());
    QD_STMT_REG_FIELDS;
  }

  BitStructType *get_bit_struct() const;

  bool common_statement_eliminable() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, ptr, ch_ids, values, is_atomic);
  QD_DEFINE_ACCEPT_AND_CLONE;
};

// Mesh related.

/**
 * The relation access, mesh_idx -> to_type[neighbor_idx]
 * If neibhor_idex has no value, it returns the number of neighbors (length of
 * relation) of a mesh idx
 */
class MeshRelationAccessStmt : public Stmt {
 public:
  mesh::Mesh *mesh;
  Stmt *mesh_idx;
  mesh::MeshElementType to_type;
  Stmt *neighbor_idx;

  MeshRelationAccessStmt(mesh::Mesh *mesh,
                         Stmt *mesh_idx,
                         mesh::MeshElementType to_type,
                         Stmt *neighbor_idx,
                         const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), mesh(mesh), mesh_idx(mesh_idx), to_type(to_type), neighbor_idx(neighbor_idx) {
    this->ret_type = PrimitiveType::u16;
    QD_STMT_REG_FIELDS;
  }

  MeshRelationAccessStmt(mesh::Mesh *mesh,
                         Stmt *mesh_idx,
                         mesh::MeshElementType to_type,
                         const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), mesh(mesh), mesh_idx(mesh_idx), to_type(to_type), neighbor_idx(nullptr) {
    this->ret_type = PrimitiveType::u16;
    QD_STMT_REG_FIELDS;
  }

  bool is_size() const {
    return neighbor_idx == nullptr;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  mesh::MeshElementType from_type() const {
    if (auto idx = mesh_idx->cast<LoopIndexStmt>()) {
      QD_ASSERT(idx->is_mesh_index());
      return idx->mesh_index_type();
    } else if (auto idx = mesh_idx->cast<MeshRelationAccessStmt>()) {
      QD_ASSERT(!idx->is_size());
      return idx->to_type;
    } else {
      QD_NOT_IMPLEMENTED;
    }
  }

  QD_STMT_DEF_FIELDS(ret_type, mesh, mesh_idx, to_type, neighbor_idx);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 *  Convert a mesh index to another index space
 */
class MeshIndexConversionStmt : public Stmt {
 public:
  mesh::Mesh *mesh;
  mesh::MeshElementType idx_type;
  Stmt *idx;

  mesh::ConvType conv_type;

  MeshIndexConversionStmt(mesh::Mesh *mesh,
                          mesh::MeshElementType idx_type,
                          Stmt *idx,
                          mesh::ConvType conv_type,
                          const DebugInfo &dbg_info = DebugInfo())
      : Stmt(dbg_info), mesh(mesh), idx_type(idx_type), idx(idx), conv_type(conv_type) {
    this->ret_type = PrimitiveType::i32;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type, mesh, idx_type, idx, conv_type);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * The patch index of the |mesh_loop|.
 */
class MeshPatchIndexStmt : public Stmt {
 public:
  explicit MeshPatchIndexStmt(const DebugInfo &dbg_info = DebugInfo()) : Stmt(dbg_info) {
    this->ret_type = PrimitiveType::i32;
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }

  QD_STMT_DEF_FIELDS(ret_type);
  QD_DEFINE_ACCEPT_AND_CLONE
};

/**
 * Initialization of a local matrix
 */
class MatrixInitStmt : public Stmt {
 public:
  std::vector<Stmt *> values;

  explicit MatrixInitStmt(const std::vector<Stmt *> &values) : values(values) {
    QD_STMT_REG_FIELDS;
  }

  bool has_global_side_effect() const override {
    return false;
  }
  QD_STMT_DEF_FIELDS(ret_type, values);
  QD_DEFINE_ACCEPT_AND_CLONE
};

template <typename T>
std::vector<std::unique_ptr<Stmt>> get_const_stmt_with_value(DataType dt, T value) {
  if (dt->is<PrimitiveType>()) {
    TypedConstant constant(dt, value);
    auto const_stmt = std::make_unique<ConstStmt>(constant);

    std::vector<std::unique_ptr<Stmt>> ret;
    ret.push_back(std::move(const_stmt));
    return ret;

  } else if (dt->is<TensorType>()) {
    DataType element_dt = dt.get_element_type();
    std::vector<std::unique_ptr<Stmt>> stmts = get_const_stmt_with_value(element_dt, value);

    Stmt *elem_stmt = stmts.back().get();
    std::vector<Stmt *> elem_stmts(dt->as<TensorType>()->get_num_elements(), elem_stmt);

    auto matrix_init_stmt = std::make_unique<MatrixInitStmt>(elem_stmts);
    matrix_init_stmt->ret_type = dt;

    stmts.push_back(std::move(matrix_init_stmt));
    return stmts;
  } else {
    QD_NOT_IMPLEMENTED
  }
}

}  // namespace quadrants::lang
