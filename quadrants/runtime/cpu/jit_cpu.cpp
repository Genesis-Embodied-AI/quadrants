// A LLVM JIT compiler for CPU archs wrapper

#include <memory>

#ifdef QD_WITH_LLVM
#ifdef _WIN32
#ifndef _M_X64
#error "Windows JITLink requires an x64 target; Windows ARM64 and x86 are not supported."
#endif
#endif

#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ExecutionEngine/ExecutionEngine.h"
#include "llvm/ExecutionEngine/JITSymbol.h"
#include "llvm/ExecutionEngine/Orc/Core.h"
#include "llvm/ExecutionEngine/Orc/CompileOnDemandLayer.h"
#include "llvm/ExecutionEngine/Orc/CompileUtils.h"
#include "llvm/ExecutionEngine/Orc/ExecutionUtils.h"
#include "llvm/ExecutionEngine/Orc/IRCompileLayer.h"
#include "llvm/ExecutionEngine/Orc/IRTransformLayer.h"
// From https://github.com/JuliaLang/julia/pull/43664
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(_WIN32)
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#else
#include "llvm/ExecutionEngine/Orc/RTDyldObjectLinkingLayer.h"
#endif
#include "llvm/ExecutionEngine/RTDyldMemoryManager.h"
#include "llvm/ExecutionEngine/RuntimeDyld.h"
#include "llvm/ExecutionEngine/SectionMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/SelfExecutorProcessControl.h"
#include "llvm/ExecutionEngine/Orc/ThreadSafeModule.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/DataLayout.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/Support/DynamicLibrary.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Support/Error.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar.h"
#include "llvm/Transforms/Scalar/GVN.h"
#include "llvm/Transforms/IPO.h"

#include "llvm/MC/TargetRegistry.h"
#include "llvm/TargetParser/Host.h"

#endif

#include "quadrants/jit/jit_module.h"
#include "quadrants/util/lang_util.h"
#include "quadrants/program/program.h"
#include "quadrants/jit/jit_session.h"
#include "quadrants/util/file_sequence_writer.h"
#include "quadrants/runtime/llvm/llvm_context.h"

namespace quadrants::lang {

#ifdef QD_WITH_LLVM
using namespace llvm;
using namespace llvm::orc;
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(_WIN32)
typedef orc::ObjectLinkingLayer ObjLayerT;
#else
typedef orc::RTDyldObjectLinkingLayer ObjLayerT;
#endif
#endif

std::pair<JITTargetMachineBuilder, llvm::DataLayout> get_host_target_info() {
  auto expected_jtmb = JITTargetMachineBuilder::detectHost();
  if (!expected_jtmb)
    QD_ERROR("LLVM TargetMachineBuilder has failed.");
  auto jtmb = *expected_jtmb;
  auto expected_data_layout = jtmb.getDefaultDataLayoutForTarget();
  if (!expected_data_layout) {
    QD_ERROR("LLVM TargetMachineBuilder has failed when getting data layout.");
  }
  auto data_layout = *expected_data_layout;
  return std::make_pair(jtmb, data_layout);
}

class JITSessionCPU;

#if defined(_WIN32)
// This plugin finds the allocated block with the lowest memory address in a single compiled object and assigns
// its address to the object's unresolved __ImageBase symbol. The symbol is then resolved and local to this object.
//
// COFF relocations use __ImageBase as the origin of their 32-bit offsets. Each JIT object needs its own origin,
// rather than the base of the Python executable or a previously linked object.
class COFFImageBasePlugin : public ObjectLinkingLayer::Plugin {
 public:
  void modifyPassConfig(MaterializationResponsibility &,
                        jitlink::LinkGraph &,
                        jitlink::PassConfiguration &config) override {
    // This registered pass runs after addresses are assigned, but before external symbol lookup and relocation.

    config.PostAllocationPasses.push_back([](jitlink::LinkGraph &graph) -> Error {
      auto *image_base = graph.findExternalSymbolByName(graph.intern("__ImageBase"));
      if (!image_base)
        return Error::success();

      auto first_block = get_first_allocated_block(graph);
      if (!first_block)
        return first_block.takeError();

      // Resolve __ImageBase symbol, and make local.
      // makeAbsolute also makes the symbol local, so it cannot conflict with another object's image base.
      graph.makeAbsolute(*image_base, (*first_block)->getAddress());
      return Error::success();
    });
  }

  Error notifyFailed(MaterializationResponsibility &) override {
    // Success means the plugin handled the notification successfully, not that linking succeeded.
    // The original linking error still propagates.
    return Error::success();
  }
  Error notifyRemovingResources(JITDylib &, ResourceKey) override {
    return Error::success();
  }
  void notifyTransferringResources(JITDylib &, ResourceKey, ResourceKey) override {
  }

 private:
  // Return the allocated block with the lowest memory address, or an error if the graph has no allocated blocks.
  static Expected<jitlink::Block *> get_first_allocated_block(jitlink::LinkGraph &graph) {
    jitlink::Block *first_block = nullptr;
    for (auto *block : graph.blocks()) {
      if (block->getSection().getMemLifetime() == MemLifetime::NoAlloc)
        continue;
      if (!first_block || block->getAddress() < first_block->getAddress())
        first_block = block;
    }
    if (!first_block)
      return make_error<StringError>("COFF object has no allocated block for __ImageBase", inconvertibleErrorCode());
    return first_block;
  }
};
#endif

class JITModuleCPU : public JITModule {
 private:
  JITSessionCPU *session_;
  JITDylib *dylib_;

 public:
  JITModuleCPU(JITSessionCPU *session, JITDylib *dylib) : session_(session), dylib_(dylib) {
  }

  void *lookup_function(const std::string &name) override;

  bool direct_dispatch() const override {
    return true;
  }
};

class JITSessionCPU : public JITSession {
 private:
  ExecutionSession execution_session_;
  ObjLayerT object_layer_;
  IRCompileLayer compile_layer_;
  DataLayout data_layout_;
  MangleAndInterner mangle_;
  std::mutex mut_;
  std::vector<llvm::orc::JITDylib *> all_libs_;
  int module_counter_;

 public:
  JITSessionCPU(QuadrantsLLVMContext *tlctx,
                std::unique_ptr<ExecutorProcessControl> execution_process_control,
                const CompileConfig &config,
                JITTargetMachineBuilder JTMB,
                DataLayout DL)
      : JITSession(tlctx, config),
        execution_session_(std::move(execution_process_control)),
#if (defined(__APPLE__) && defined(__aarch64__)) || defined(_WIN32)
        // JITLink uses the executor's InProcessMemoryManager, which allocates one contiguous block per object.
        // An object can contain code, read-only data, and writable data. Keeping these sections together avoids
        // overflowing Windows COFF's 32-bit image-relative relocations when the address space is fragmented.
        // If the block cannot be allocated, JITLink returns an error through the pending lookup. Unlike
        // SectionMemoryManager's reservation mode, it does not fall back to separate section allocations.
        object_layer_(execution_session_),
#else
        object_layer_(execution_session_,
                      [](const MemoryBuffer &) { return std::make_unique<SectionMemoryManager>(); }),
#endif
        compile_layer_(execution_session_, object_layer_, std::make_unique<ConcurrentIRCompiler>(JTMB)),
        data_layout_(DL),
        mangle_(execution_session_, this->data_layout_),
        module_counter_(0) {
#if defined(_WIN32)
    object_layer_.addPlugin(std::make_unique<COFFImageBasePlugin>());
#endif
#if defined(__linux__) && defined(__aarch64__)
    // On ELF-based targets LLVM's ORC JIT expects the object layer to claim
    // responsibility for every symbol emitted by the module. Without this the
    // resolver may encounter symbols that were not pre-registered in the
    // materialization responsibility set and abort with
    // "Resolving symbol outside this responsibility set" (observed on
    // manylinux aarch64).
    object_layer_.setOverrideObjectFlagsWithResponsibilityFlags(true);
    object_layer_.setAutoClaimResponsibilityForObjectSymbols(true);
#else
    if (JTMB.getTargetTriple().isOSBinFormatCOFF()) {
      object_layer_.setOverrideObjectFlagsWithResponsibilityFlags(true);
      object_layer_.setAutoClaimResponsibilityForObjectSymbols(true);
    }
#endif
  }

  ~JITSessionCPU() override {
    std::lock_guard<std::mutex> _(mut_);
    // The object layer owns the memory managers and deregisters their unwind information during endSession().
    // A failed link can destroy its manager immediately, so retaining a raw pointer here would be unsafe.
    if (auto Err = execution_session_.endSession())
      execution_session_.reportError(std::move(Err));
  }

  DataLayout get_data_layout() override {
    return data_layout_;
  }

  JITModule *add_module(std::unique_ptr<llvm::Module> M, int max_reg, bool /*cache*/ = false) override {
    QD_ASSERT(max_reg == 0);  // No need to specify max_reg on CPUs
    QD_ASSERT(M);
    std::lock_guard<std::mutex> _(mut_);
    auto dylib_expect = execution_session_.createJITDylib(fmt::format("{}", module_counter_));
    QD_ASSERT(dylib_expect);
    auto &dylib = dylib_expect.get();
    dylib.addGenerator(
        cantFail(llvm::orc::DynamicLibrarySearchGenerator::GetForCurrentProcess(data_layout_.getGlobalPrefix())));
    auto *thread_safe_context = this->tlctx_->get_this_thread_thread_safe_context();
    cantFail(compile_layer_.add(dylib, llvm::orc::ThreadSafeModule(std::move(M), *thread_safe_context)));
    all_libs_.push_back(&dylib);
    auto new_module = std::make_unique<JITModuleCPU>(this, &dylib);
    auto new_module_raw_ptr = new_module.get();
    modules.push_back(std::move(new_module));
    module_counter_++;
    return new_module_raw_ptr;
  }

  void *lookup(const std::string Name) override {
    std::lock_guard<std::mutex> _(mut_);
#ifdef __APPLE__
    auto symbol = execution_session_.lookup(all_libs_, mangle_(Name));
#else
    auto symbol = execution_session_.lookup(all_libs_, execution_session_.intern(Name));
#endif
    if (!symbol) {
      auto error = llvm::toString(symbol.takeError());
      QD_ERROR("Failed to look up CPU function \"{}\": {}", Name, error);
    }
    return symbol->getAddress().toPtr<void *>();
  }

  void *lookup_in_module(JITDylib *lib, const std::string Name) {
    std::lock_guard<std::mutex> _(mut_);
#ifdef __APPLE__
    auto symbol = execution_session_.lookup({lib}, mangle_(Name));
#else
    auto symbol = execution_session_.lookup({lib}, execution_session_.intern(Name));
#endif
    if (!symbol) {
      auto error = llvm::toString(symbol.takeError());
      QD_ERROR("Failed to look up CPU function \"{}\": {}", Name, error);
    }
    return symbol->getAddress().toPtr<void *>();
  }
};

void *JITModuleCPU::lookup_function(const std::string &name) {
  return session_->lookup_in_module(dylib_, name);
}

std::unique_ptr<JITSession> create_llvm_jit_session_cpu(QuadrantsLLVMContext *tlctx,
                                                        const CompileConfig &config,
                                                        Arch arch) {
  QD_ASSERT(arch_is_cpu(arch));
  auto target_info = get_host_target_info();
  auto execution_process_control = SelfExecutorProcessControl::Create();
  QD_ASSERT(execution_process_control);
  return std::make_unique<JITSessionCPU>(tlctx, std::move(*execution_process_control), config, target_info.first,
                                         target_info.second);
}

}  // namespace quadrants::lang
