#include "quadrants/codegen/spirv/kernel_codegen.h"

#include <filesystem>
#include <fstream>
#include <string_view>

#include "quadrants/codegen/ir_dump.h"
#include "quadrants/codegen/spirv/task_codegen.h"
#include "quadrants/codegen/spirv/metal_task_codegen.h"
#include "quadrants/ir/statements.h"
#include "quadrants/ir/transforms.h"
#include "quadrants/program/kernel.h"
#include "quadrants/program/program.h"

namespace quadrants::lang {
namespace spirv {

using detail::MetalTaskCodegen;
using detail::TaskCodegen;

// Per-thread flag set when SPIRV-Tools reports an ID-space overflow during optimization. The optimizer does not always
// propagate this as `Pass::Status::Failure`, so we capture it here and abort the kernel compilation with a hard error
// (see QD_ERROR_IF in KernelCodegen::run).
static thread_local bool spirv_opt_id_overflow_seen = false;

// Deduplication state for the SPIRV-Tools message consumer. Exposed so that KernelCodegen::run()
// can flush and reset after each optimizer invocation.
static thread_local std::string spirv_msg_last;
static thread_local uint32_t spirv_msg_suppressed = 0;

static void spirv_msg_flush_dedup() {
  if (spirv_msg_suppressed > 0) {
    QD_WARN("(previous SPIRV-Tools message repeated {} more times)", spirv_msg_suppressed);
  }
  spirv_msg_last.clear();
  spirv_msg_suppressed = 0;
}

static void spriv_message_consumer(spv_message_level_t level,
                                   const char *source,
                                   const spv_position_t &position,
                                   const char *message) {
  if (message == nullptr)
    return;
  if (source == nullptr)
    source = "";
  // The raised max_id_bound and intermediate DCE passes are the primary defense. This substring match is fragile
  // (tied to SPIRV-Tools message text). If it stops matching and Run() still returns success with corrupt output
  // (id-0 references), the corrupted SPIR-V will reach the GPU driver. The Run()-failure path is checked
  // independently, but does NOT cover the Run()-succeeds-but-output-is-corrupt case.
  if (std::string_view(message).find("ID overflow") != std::string_view::npos) {
    spirv_opt_id_overflow_seen = true;
  }
  // Deduplicate consecutive identical messages so the log stays readable.
  if (message == spirv_msg_last) {
    ++spirv_msg_suppressed;
    return;
  }
  if (spirv_msg_suppressed > 0) {
    QD_WARN("(previous SPIRV-Tools message repeated {} more times)", spirv_msg_suppressed);
    spirv_msg_suppressed = 0;
  }
  spirv_msg_last = message;
  // TODO: Maybe we can add a macro, e.g. QD_LOG_AT_LEVEL(lv, ...)
  if (level <= SPV_MSG_ERROR) {
    // Log at WARN, not ERROR: QD_ERROR throws, which would propagate through SPIRV-Tools (not
    // exception-safe) and bypass spirv_msg_flush_dedup(). The hard error is raised by QD_ERROR_IF
    // after Run() returns.
    QD_WARN("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_WARNING) {
    QD_WARN("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_INFO) {
    QD_INFO("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  } else if (level <= SPV_MSG_DEBUG) {
    QD_TRACE("{}\n[{}:{}:{}] {}", source, position.index, position.line, position.column, message);
  }
}

KernelCodegen::KernelCodegen(const Params &params) : params_(params), ctx_attribs_(*params.kernel, &params.caps) {
  QD_ASSERT(params.kernel);
  QD_ASSERT(params.ir_root);

  uint32_t spirv_version = params.caps.get(DeviceCapability::spirv_version);
  QD_ASSERT_INFO(spirv_version >= 0x10500, "SPIR-V 1.5 or newer is required");

  spv_target_env target_env;
  if (spirv_version >= 0x10600) {
    target_env = SPV_ENV_VULKAN_1_3;
  } else {
    target_env = SPV_ENV_VULKAN_1_2;
  }

  spirv_opt_ = std::make_unique<spvtools::Optimizer>(target_env);
  spirv_opt_->SetMessageConsumer(spriv_message_consumer);
  if (params.enable_spv_opt) {
    // From: SPIRV-Tools/source/opt/optimizer.cpp
    // Intermediate AggressiveDCE passes (matching upstream RegisterPerformancePasses) are critical:
    // without them, dead instructions accumulate between expensive transformations and a single pass
    // (e.g. LocalMultiStoreElim doing SSA construction) can exhaust the SPIR-V ID space.
    spirv_opt_->RegisterPass(spvtools::CreateWrapOpKillPass())
        .RegisterPass(spvtools::CreateDeadBranchElimPass())
        .RegisterPass(spvtools::CreateMergeReturnPass())
        .RegisterPass(spvtools::CreateInlineExhaustivePass())
        .RegisterPass(spvtools::CreateEliminateDeadFunctionsPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreatePrivateToLocalPass())
        .RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass())
        .RegisterPass(spvtools::CreateLocalSingleStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateScalarReplacementPass())
        .RegisterPass(spvtools::CreateLocalAccessChainConvertPass())
        .RegisterPass(spvtools::CreateLocalSingleBlockLoadStoreElimPass())
        .RegisterPass(spvtools::CreateLocalSingleStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateLocalMultiStoreElimPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateCCPPass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateLoopUnrollPass(true))
        .RegisterPass(spvtools::CreateDeadBranchElimPass())
        .RegisterPass(spvtools::CreateRedundancyEliminationPass())
        .RegisterPass(spvtools::CreateCombineAccessChainsPass())
        .RegisterPass(spvtools::CreateSimplificationPass())
        .RegisterPass(spvtools::CreateSSARewritePass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateVectorDCEPass())
        .RegisterPass(spvtools::CreateDeadInsertElimPass())
        .RegisterPass(spvtools::CreateIfConversionPass())
        .RegisterPass(spvtools::CreateCopyPropagateArraysPass())
        .RegisterPass(spvtools::CreateReduceLoadSizePass())
        .RegisterPass(spvtools::CreateAggressiveDCEPass())
        .RegisterPass(spvtools::CreateBlockMergePass())
        .RegisterPass(spvtools::CreateCompactIdsPass());
  }
  spirv_opt_options_.set_run_validator(false);
  // The SPIRV-Tools default ID bound (0x3FFFFF = 4194303) is too low for large autodiff kernels
  // where SSA construction (LocalMultiStoreElim / SSARewrite) creates millions of phi nodes.
  // Raise the optimizer-internal limit; CompactIdsPass at the end of the pipeline renumbers the
  // output back to a dense range (the SPIR-V spec allows IDs up to 2^32-1; 4194303 is only the
  // SPIRV-Tools default, not a spec limit).
  spirv_opt_options_.set_max_id_bound(0x3FFFFFF);

  spirv_tools_ = std::make_unique<spvtools::SpirvTools>(target_env);
}

void KernelCodegen::run(QuadrantsKernelAttributes &kernel_attribs,
                        std::vector<std::vector<uint32_t>> &generated_spirv) {
  auto *root = params_.ir_root->as<Block>();

  const char *dump_ir_env = std::getenv(DUMP_IR_ENV.data());
  bool dump_ir = dump_ir_env != nullptr && std::string(dump_ir_env) == "1";
  std::filesystem::path ir_dump_dir = params_.compile_config->debug_dump_path;
  if (dump_ir) {
    std::filesystem::create_directories(ir_dump_dir);
  }
  if (dump_ir) {
    std::filesystem::path filename = ir_dump_dir / (params_.qd_kernel_name + "_before_final_spirv.ll");
    if (std::ofstream out_file(filename); out_file) {
      std::string outString;
      irpass::print(const_cast<IRNode *>(params_.ir_root), &outString);
      out_file << outString;
    }
  }

  auto &tasks = root->statements;
  for (int i = 0; i < tasks.size(); ++i) {
    TaskCodegen::Params tp;
    tp.task_ir = tasks[i]->as<OffloadedStmt>();
    tp.task_id_in_kernel = i;
    tp.compiled_structs = params_.compiled_structs;
    tp.ctx_attribs = &ctx_attribs_;
    tp.qd_kernel_name = fmt::format("{}_{}", params_.qd_kernel_name, i);
    tp.arch = params_.arch;
    tp.caps = &params_.caps;
    tp.compile_config = params_.compile_config;

    std::unique_ptr<TaskCodegen> cgen;
#ifdef __APPLE__
    if (tp.arch == Arch::metal || tp.arch == Arch::vulkan) {
      cgen = std::make_unique<MetalTaskCodegen>(tp);
    } else
#endif
    {
      cgen = std::make_unique<TaskCodegen>(tp);
    }
    TaskCodegen::Result task_res = cgen->run();
    const std::string &spirv_dump_basename = task_res.task_attribs.name;

    std::filesystem::path ir_dump_dir = params_.compile_config->debug_dump_path;
    if (dump_ir) {
      std::string spirv_asm;
      spirv_tools_->Disassemble(task_res.spirv_code, &spirv_asm);
      std::filesystem::path filename = ir_dump_dir / (spirv_dump_basename + "_before_opt.spirv");
      if (std::ofstream out_file(filename); out_file) {
        out_file.write(spirv_asm.c_str(), spirv_asm.size());
      }
    }

    for (auto &[id, access] : task_res.arr_access) {
      for (auto &arr_access_element : ctx_attribs_.arr_access) {
        if (arr_access_element.first == id) {
          arr_access_element.second = arr_access_element.second | access;
        }
      }
    }
    for (auto &[id, access] : task_res.grad_arr_access) {
      for (auto &grad_access_element : ctx_attribs_.grad_arr_access) {
        if (grad_access_element.first == id) {
          grad_access_element.second = grad_access_element.second | access;
        }
      }
    }

    std::vector<uint32_t> optimized_spv(task_res.spirv_code);

    bool success = true;
    {
      spirv_opt_id_overflow_seen = false;
      bool result = false;
      QD_WARN_IF(
          (result = !spirv_opt_->Run(optimized_spv.data(), optimized_spv.size(), &optimized_spv, spirv_opt_options_)),
          "SPIRV optimization failed");
      spirv_msg_flush_dedup();
      if (spirv_opt_id_overflow_seen) {
        QD_WARN("SPIR-V ID overflow detected during optimization of '{}'", tp.qd_kernel_name);
      }
      if (result || spirv_opt_id_overflow_seen) {
        success = false;
      }
    }

    QD_TRACE("SPIRV-Tools-opt: binary size, before={}, after={}", task_res.spirv_code.size(), optimized_spv.size());

    if (dump_ir && success) {
      std::string spirv_asm;
      spirv_tools_->Disassemble(optimized_spv, &spirv_asm);
      std::filesystem::path filename = ir_dump_dir / (spirv_dump_basename + "_after_opt.spirv");
      if (std::ofstream out_file(filename); out_file) {
        out_file.write(spirv_asm.c_str(), spirv_asm.size());
      }
    }

    // Enable to dump SPIR-V assembly of kernels
    if constexpr (false) {
      std::vector<uint32_t> &spirv = success ? optimized_spv : task_res.spirv_code;

      std::string spirv_asm;
      spirv_tools_->Disassemble(spirv, &spirv_asm);
      auto kernel_name = tp.qd_kernel_name;
      QD_WARN("SPIR-V Assembly dump for {} :\n{}\n\n", kernel_name, spirv_asm);

      std::ofstream fout(kernel_name + ".spv", std::ios::binary | std::ios::out);
      fout.write(reinterpret_cast<const char *>(spirv.data()), spirv.size() * sizeof(uint32_t));
      fout.close();
    }

    if (spirv_opt_id_overflow_seen) {
      QD_ERROR_IF(!success,
                  "SPIR-V optimization failed for '{}' due to ID-space overflow. "
                  "The kernel is too large for the SPIRV-Tools optimizer pipeline.",
                  tp.qd_kernel_name);
    } else {
      QD_ERROR_IF(!success, "SPIR-V optimization failed for '{}'.", tp.qd_kernel_name);
    }
    kernel_attribs.tasks_attribs.push_back(std::move(task_res.task_attribs));
    generated_spirv.push_back(std::move(optimized_spv));
  }
  kernel_attribs.ctx_attribs = std::move(ctx_attribs_);
  kernel_attribs.name = params_.qd_kernel_name;
}

}  // namespace spirv
}  // namespace quadrants::lang
