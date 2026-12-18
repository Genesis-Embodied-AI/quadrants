#include "gtest/gtest.h"

#ifdef QD_WITH_AMDGPU
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "quadrants/rhi/amdgpu/amdgpu_context.h"
#include "quadrants/runtime/llvm/llvm_context_pass.h"

namespace quadrants::lang {
namespace {

constexpr const char *kFlatWorkGroupSize = "amdgpu-flat-work-group-size";
constexpr const char *kWavesPerEu = "amdgpu-waves-per-eu";

// A function taking one pointer and storing through it, so the pass has a pointer parameter to move to the global
// address space. `amdgpu_kernel` gives it the AMDGPU kernel calling convention, as codegen does for offloaded tasks.
llvm::Function *make_function(llvm::Module &module, const char *name, bool amdgpu_kernel) {
  auto &context = module.getContext();
  auto *type = llvm::FunctionType::get(llvm::Type::getVoidTy(context), {llvm::PointerType::get(context, 0)}, false);
  auto *function = llvm::Function::Create(type, llvm::GlobalValue::ExternalLinkage, name, module);
  if (amdgpu_kernel) {
    function->setCallingConv(llvm::CallingConv::AMDGPU_KERNEL);
  }
  llvm::IRBuilder<> builder(llvm::BasicBlock::Create(context, "entry", function));
  builder.CreateStore(builder.getInt32(1), function->getArg(0));
  builder.CreateRetVoid();
  return function;
}

// The value of attribute `kind` on the function named `name` after the pass, or "" if it has none.
std::string attribute_of(llvm::Module &module, const char *name, const char *kind) {
  llvm::Function *function = module.getFunction(name);
  EXPECT_NE(function, nullptr) << name;
  if (function == nullptr || !function->hasFnAttribute(kind)) {
    return "";
  }
  return function->getFnAttribute(kind).getValueAsString().str();
}

// AMDGPUConvertFuncParamAddressSpacePass re-creates every AMDGPU kernel. The re-created kernel must keep the launch
// bounds declared on the original (`mark_function_as_amdgpu_kernel`): the work-group size, and the waves per EU when
// declared. A kernel that declares no work-group size gets the default "1, 1024", and so do the runtime kernels, which
// the pass itself tags. In the JIT the pass only sees runtime kernels, so the kernels with declared or missing bounds
// are built here.
TEST(AMDGPU, ConvertFuncParamAddressSpacePassKeepsLaunchBounds) {
  if (!AMDGPUContext::get_instance().detected()) {
    GTEST_SKIP() << "no AMDGPU device";
  }
  llvm::LLVMContext context;
  llvm::Module module("launch_bounds", context);
  make_function(module, "runtime_helper", false);
  auto *declared = make_function(module, "task_declared", true);
  declared->addFnAttr(kFlatWorkGroupSize, "1,256");
  declared->addFnAttr(kWavesPerEu, "2");
  auto *size_only = make_function(module, "task_size_only", true);
  size_only->addFnAttr(kFlatWorkGroupSize, "1,64");
  make_function(module, "task_undeclared", true);

  llvm::legacy::PassManager module_pass_manager;
  module_pass_manager.add(new AMDGPUConvertFuncParamAddressSpacePass());
  module_pass_manager.run(module);

  EXPECT_EQ(attribute_of(module, "runtime_helper", kFlatWorkGroupSize), "1, 1024");
  EXPECT_EQ(attribute_of(module, "runtime_helper", kWavesPerEu), "");
  EXPECT_EQ(attribute_of(module, "task_declared", kFlatWorkGroupSize), "1,256");
  EXPECT_EQ(attribute_of(module, "task_declared", kWavesPerEu), "2");
  EXPECT_EQ(attribute_of(module, "task_size_only", kFlatWorkGroupSize), "1,64");
  EXPECT_EQ(attribute_of(module, "task_size_only", kWavesPerEu), "");
  EXPECT_EQ(attribute_of(module, "task_undeclared", kFlatWorkGroupSize), "1, 1024");
  EXPECT_EQ(attribute_of(module, "task_undeclared", kWavesPerEu), "");
  for (const char *name : {"runtime_helper", "task_declared", "task_size_only", "task_undeclared"}) {
    llvm::Function *function = module.getFunction(name);
    ASSERT_NE(function, nullptr) << name;
    EXPECT_EQ(function->getCallingConv(), llvm::CallingConv::AMDGPU_KERNEL) << name;
    EXPECT_EQ(function->getArg(0)->getType()->getPointerAddressSpace(), 1u) << name;
  }
  EXPECT_FALSE(llvm::verifyModule(module, &llvm::errs()));
}

}  // namespace
}  // namespace quadrants::lang
#endif
