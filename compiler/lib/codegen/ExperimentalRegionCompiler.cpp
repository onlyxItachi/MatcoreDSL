#include "ExperimentalRegionCompiler.h"
#include "AuthenticatedHostThunk.h"
#include "FrozenHostCodegen.h"
#include "MlirNativeRegion.h"
#include "../frontend/ClosedRegionAdmissionInternal.h"

#include "clang/Frontend/FrontendActions.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Linker/Linker.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <fstream>
#include <algorithm>

namespace matcore::mdslc::codegen {
namespace {
#include "ExperimentalRegionRuntimeHeader.inc"
namespace fs = std::filesystem;
namespace host = frontend::closed_region_host;

bool ownedHeader(const fs::path &path, const char *expected, std::string &error) {
  auto contents = llvm::MemoryBuffer::getFile(path.string());
  if (!contents || (*contents)->getBuffer() != expected) {
    error = "compiler installation header differs from its compiled contract: " + path.string();
    return false;
  }
  return true;
}
} // namespace

SourcePatternCompilationBinding::SourcePatternCompilationBinding(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    std::string candidate_sha256, ClosedCpuPolicy policy,
    ClosedHostOptimization optimization, bool requires_worker_threads,
    bool address_undefined_sanitizers, std::shared_ptr<const MlirNativeRegion> native)
    : evidence_(evidence), candidate_sha256_(std::move(candidate_sha256)),
      policy_(policy), optimization_(optimization), requires_worker_threads_(requires_worker_threads),
      address_undefined_sanitizers_(address_undefined_sanitizers), native_(std::move(native)) {}

bool SourcePatternCompilationBinding::matches(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const ExperimentalCompilerInputs &inputs, ClosedCpuPolicy policy,
    ClosedHostOptimization optimization, std::string &error) const {
  if ((native_ ? ExperimentalCompilerPipeline::MlirNative : ExperimentalCompilerPipeline::Hybrid)
          != inputs.pipeline) {
    error = "source-issued private candidate does not match the selected compiler pipeline";
    return false;
  }
  if (!native_ && inputs.mapped_sum_order != MappedSumOrder::Default) {
    error = "mapped sum traversal requires an issued MLIR-native candidate";
    return false;
  }
  if (native_ && !native_->matches(evidence, optimization, inputs.address_undefined_sanitizers,
                                    error, policy, inputs.mapped_sum_order)) {
    return false;
  }
  if (inputs.tensor_lifetime != (native_ ? native_->tensorLifetime() : TensorLifetime::Standard)) {
    error = "source-pattern private tensor lifetimes differ from the requested controls";
    return false;
  }
  if (optimization == ClosedHostOptimization::CarryReductions &&
      (!native_ || native_->carriedReductions().empty() || policy != ClosedCpuPolicy::GeneratedStrict ||
       inputs.tensor_lifetime != TensorLifetime::Standard || inputs.optimize_native_shims || requires_worker_threads_)) {
    error = "carry-reductions requires a baseline CPU-only MLIR-native reduction binding";
    return false;
  }
  if ((isGeneralTensorOptimization(optimization) || inputs.tensor_lifetime != TensorLifetime::Standard) &&
      (!native_ || !native_->generalLeaf() || policy != ClosedCpuPolicy::GeneratedStrict ||
       inputs.optimize_native_shims || requires_worker_threads_)) {
    error = std::string(closedHostOptimizationName(optimization)) +
            " requires a baseline CPU-only MLIR-native general tensor binding";
    return false;
  }
  if (native_ && policy == ClosedCpuPolicy::GeneratedStrictAvx2 && inputs.optimize_native_shims) {
    error = "MLIR-native forced AVX2 requires baseline shims";
    return false;
  }
  auto expected = frontend::detail::ClosedRegionCompilationAccess::host(evidence_);
  auto actual = frontend::detail::ClosedRegionCompilationAccess::host(evidence);
  if (!expected || !actual || !expected->unchanged(error) || !actual->unchanged(error))
    return false;
  if (expected->identity() != actual->identity() ||
      &evidence_.program() != &evidence.program() ||
      evidence_.regionName() != evidence.regionName() ||
      !evidence_.entryBinding() || !evidence.entryBinding() ||
      !frontend::detail::sameClosedRegionEntryBinding(*evidence_.entryBinding(), *evidence.entryBinding()) ||
      policy_ != policy || optimization_ != optimization ||
      inputs.address_undefined_sanitizers != address_undefined_sanitizers_) {
    error = "source-pattern artifact differs from the authenticated source/entry/policy binding";
    return false;
  }
  const TrustedSymbolArtifact *candidate = nullptr;
  for (const auto &artifact : inputs.symbol_artifacts)
    if (artifact.owner == SymbolArtifactOwner::PrivateCandidates) {
      if (candidate) { error = "source-pattern binding has duplicate private candidates"; return false; }
      candidate = &artifact;
    }
  if (!candidate || candidate->requires_worker_threads != requires_worker_threads_ ||
      llvm::toHex(llvm::SHA256::hash(
          llvm::arrayRefFromStringRef(candidate->bytes.getBuffer())), true) != candidate_sha256_) {
    error = "source-pattern artifact bytes differ from the immutable issued candidate binding";
    return false;
  }
  return true;
}

SourcePatternCompiledBinding::SourcePatternCompiledBinding(
    std::shared_ptr<const SourcePatternCompilationBinding> source,
    const ExperimentalLLVMCompilation &compilation)
    : source_(std::move(source)), host_(compilation.host), helper_(compilation.helper),
      llvm_sha256_(llvm::toHex(llvm::SHA256::hash(
          llvm::arrayRefFromStringRef(compilation.llvm_ir)), true)) {}

bool SourcePatternCompiledBinding::matches(const ExperimentalLLVMCompilation &compilation,
    const std::shared_ptr<const SourcePatternCompilationBinding> &source,
    std::string &error) const {
  if (!source_ || source_.get() != source.get() ||
      !host_ || !helper_ || compilation.host.get() != host_.get() ||
      compilation.helper.get() != helper_.get() ||
      llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(compilation.llvm_ir)), true) != llvm_sha256_) {
    error = "source-pattern publication differs from its compiler-produced source/instance/LLVM pairing";
    return false;
  }
  return compilation.inputsUnchanged(error);
}

bool ExperimentalLLVMCompilation::inputsUnchanged(std::string &error) const {
  if (!host || !helper) {
    error = "compiled region is missing its immutable compiler-input closure";
    return false;
  }
  return host->unchanged(error) && helper->unchanged(error);
}

static ExperimentalLLVMCompilationResult compileRegion(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const ExperimentalCompilerInputs &inputs, ClosedCpuPolicy policy,
    const std::function<void()> &after_staging,
    ClosedHostOptimization optimization) {
  ExperimentalLLVMCompilationResult result;
  if (inputs.pipeline != ExperimentalCompilerPipeline::Hybrid &&
      (inputs.pipeline != ExperimentalCompilerPipeline::MlirNative || !inputs.source_pattern_binding)) {
    result.error = "MLIR-native compilation requires its source-issued control and isolated candidate binding";
    return result;
  }
  if (inputs.source_pattern_binding &&
      !inputs.source_pattern_binding->matches(evidence, inputs, policy, optimization, result.error))
    return result;
  if (std::count_if(inputs.symbol_artifacts.begin(), inputs.symbol_artifacts.end(),
          [](const auto &artifact) { return artifact.owner == SymbolArtifactOwner::PrivateCandidates; }) != 1) {
    result.error = "region execution compilation requires its isolated private candidate DSO";
    return result;
  }
  const auto *native = inputs.source_pattern_binding ? inputs.source_pattern_binding->nativeRegion().get() : nullptr;
  if (!validLifetime(inputs.tensor_lifetime)) {
    result.error = "unknown tensor lifetime";
    return result;
  }
  if (borrowsInputs(inputs.tensor_lifetime) && !native) {
    result.error = "borrow-inputs requires the source-issued MLIR-native pipeline";
    return result;
  }
  if (retiresTemporaries(inputs.tensor_lifetime) && !native) {
    result.error = "retire-temporaries requires the source-issued MLIR-native pipeline";
    return result;
  }
  if (inputs.optimize_native_shims && !native) {
    result.error = "native shim optimization requires the source-issued MLIR-native pipeline";
    return result;
  }
  if (native && inputs.optimize_native_shims &&
      (native->hasRankedMath() || evidence.hasMatrixViewParameter() ||
       std::count_if(evidence.program().regions.front().body.begin(), evidence.program().regions.front().body.end(),
          [](const auto &op) { return op.kind == closed_region::Operation::Kind::Gemm; }) != 2)) {
    result.error = "expanded native graph requires baseline private shims";
    return result;
  }
  auto emitted = emitExperimentalRegion(evidence, policy, optimization, native, inputs.mapped_sum_order);
  if (!emitted) { result.error = emitted.error; return result; }
  auto original = frontend::detail::ClosedRegionCompilationAccess::host(evidence);
  if (!original || !original->unchanged(result.error)) return result;
  std::error_code ec;
  if (!inputs.staging_directory.is_absolute() ||
      !fs::is_directory(inputs.staging_directory, ec) || ec ||
      !inputs.public_include_directory.is_absolute() ||
      !inputs.private_runtime_header.is_absolute() ||
      inputs.private_runtime_header.filename() != "closed_host_v1.h") {
    result.error = "region compilation requires owned absolute installation and staging paths";
    return result;
  }
  if (!ownedHeader(inputs.public_include_directory / "matcore/region.h",
                   frontend::detail::experimentalRegionHeaderSource(), result.error) ||
      !ownedHeader(inputs.public_include_directory / "matcore/detail/region_storage.h",
                   frontend::detail::experimentalRegionStorageHeaderSource(), result.error) ||
      !ownedHeader(inputs.private_runtime_header, expectedPrivateRuntimeHeader, result.error))
    return result;

  ExperimentalLLVMCompilation compilation;
  compilation.emission = std::move(*emitted.emission);
  compilation.host = std::move(original);
  std::string host_ir;
  if (!detail::compileFrozenHostToLLVM(*compilation.host, host_ir, result.error)) return result;

  const auto helper_path = inputs.staging_directory / "region-helper.cpp";
  if (fs::exists(helper_path, ec) || ec) {
    result.error = "compiler-owned helper output already exists";
    return result;
  }
  {
    std::ofstream output(helper_path, std::ios::binary);
    output << compilation.emission.helper_cpp;
    output.close();
    if (!output) { result.error = "cannot stage compiler-owned region implementation"; return result; }
  }
  if (after_staging) after_staging();

  // Separate translation unit: never copy the host's macros/include paths or
  // other compilation options into private runtime orchestration. The adapter
  // owns its private ABI and the final link enforces its revision dependency.
  frontend::Options helper_options;
  helper_options.region_library = compilation.host->regionLibrary();
  helper_options.input_path = helper_path.string();
  helper_options.clang_path = inputs.clang_path;
  helper_options.clang_resource_directory = inputs.clang_resource_directory;
  helper_options.compiler_arguments = {"-I/__mdsl_private__"};
  if (inputs.address_undefined_sanitizers)
    helper_options.compiler_arguments.push_back("-fsanitize=address,undefined");
  auto capture = host::prepareHostInputs(helper_options,
      inputs.staging_directory.string(),
      {{"/__mdsl_private__/fixture.h", "#pragma once\n"},
       {"/__mdsl_private__/closed_host_v1.h", expectedPrivateRuntimeHeader},
       {"/__mdsl_private__/matcore/region.h", frontend::detail::experimentalRegionHeaderSource()},
       {"/__mdsl_private__/matcore/detail/region_storage.h", frontend::detail::experimentalRegionStorageHeaderSource()}},
      result.error);
  if (!capture) return result;
  if (capture->sourceSnapshot() != compilation.emission.helper_cpp) {
    result.error = "staged region implementation differs from compiler-issued bytes";
    return result;
  }
  clang::FileSystemOptions file_options;
  file_options.WorkingDir = inputs.staging_directory.string();
  auto files = llvm::makeIntrusiveRefCnt<clang::FileManager>(
      file_options, capture->fileSystem());
  clang::tooling::ToolInvocation syntax(capture->arguments(),
      std::make_unique<clang::SyntaxOnlyAction>(), files.get());
  if (!syntax.run()) { result.error = "compiler-owned region implementation failed Clang Sema"; return result; }
  compilation.helper = capture->freeze(result.error);
  if (!compilation.helper) return result;
  std::string helper_ir;
  if (!detail::compileFrozenHostToLLVM(*compilation.helper, helper_ir, result.error)) return result;

  llvm::LLVMContext context;
  llvm::SMDiagnostic diagnostic;
  auto original_module = llvm::parseAssemblyString(host_ir, diagnostic, context);
  auto implementation = llvm::parseAssemblyString(helper_ir, diagnostic, context);
  if (!original_module || !implementation) {
    llvm::raw_string_ostream output(result.error);
    diagnostic.print("mdslc-region", output);
    return result;
  }
  if (compilation.host->regionLibrary()) {
    // The library combines the sealed host thunk with the exact relink kit.
    // Do not admit a second definition (even a weak one), hidden initializer,
    // alias or module assembler into the private link. Put ordinary C++ and
    // process startup in separate consumer TUs.
    const auto *entry = original_module->getFunction(evidence.entryBinding()->mangled_name);
    if (inputs.optimize_native_shims || !native || !entry || !entry->hasExternalLinkage() || entry->isDeclaration() ||
        !entry->hasDefaultVisibility() || entry->hasComdat() || entry->hasSection() ||
        !original_module->getModuleInlineAsm().empty() || !original_module->alias_empty() ||
        !original_module->ifunc_empty()) {
      result.error = "shared region requires one ordinary external source definition"; return result;
    }
    // Clang must emit the referenced static step in this frozen TU. Only
    // its authenticated identity may cross this *pre*-retirement check;
    // the entry is still the sole producer definition after replacement.
    llvm::SmallPtrSet<const llvm::Function *, 4> steps;
    auto *f32 = llvm::Type::getFloatTy(context);
    auto *scalarStep = llvm::FunctionType::get(f32,{f32,f32},false);
    // In the admitted Linux x64 ABI Clang elides the empty source-only
    // dense tokens, including the result. Never infer the kind from LLVM.
    auto *wholeStep = llvm::FunctionType::get(llvm::Type::getVoidTy(context),false);
    for (const auto &step : evidence.entryBinding()->iteration_steps) {
      using Kind = frontend::ClosedRegionHelperBinding::Kind;
      const auto *stepType = step.kind == Kind::ScalarStep ? scalarStep :
                             step.kind == Kind::WholeStateStep ? wholeStep : nullptr;
      const auto *fn = original_module->getFunction(step.mangled_name);
      if (!stepType || !fn || fn->isDeclaration() || !fn->hasInternalLinkage() ||
          fn->getFunctionType()!=stepType || fn->getCallingConv()!=llvm::CallingConv::C ||
          fn->hasSection() || fn->hasComdat() || implementation->getNamedValue(step.mangled_name) ||
          !steps.insert(fn).second) {
        result.error = "shared region requires distinct, ordinary internal iteration steps";
        return result;
      }
    }
    for (const auto &fn : *original_module)
      if (&fn!=entry && !fn.isDeclaration() && !steps.contains(&fn)) {
        result.error = "shared region producer cannot define other functions: "+fn.getName().str();
        return result;
      }
    for (const auto &g : original_module->globals()) {
      if ((g.hasPrivateLinkage() && g.isConstant()) ||
          (g.hasAppendingLinkage() && g.getName()=="llvm.global.annotations")) continue;
      result.error = "shared region producer cannot supply additional globals: "+g.getName().str();
      return result;
    }
  }
  if (native) {
    if (inputs.optimize_native_shims) {
      // Clang deliberately emitted both frozen translation units without
      // passes. Permit the ordinary final LLVM optimizer to optimize only
      // these compiler-issued bridge definitions in the isolated helper TU.
      // In particular, never strip attributes from user/host definitions or
      // change the frontend argv (which would change __OPTIMIZE__ semantics).
      for (const auto *name : {"__mdsl_native_read_v1", "__mdsl_native_gemm_v1",
           "__mdsl_native_publish_v1", "__mdsl_native_observe_v1",
           "__mdsl_native_complete_v1", "__mdsl_native_rows_v1", "__mdsl_native_columns_v1",
           "_ZNK7matcore5mdslc7runtime14closed_host_v16StatuscvbEv"}) {
        auto *function = implementation->getFunction(name);
        if (!function || function->isDeclaration()) {
          result.error = "compiler-owned native shim definition is missing: " + std::string(name);
          return result;
        }
        function->removeFnAttr(llvm::Attribute::OptimizeNone);
        function->removeFnAttr(llvm::Attribute::NoInline);
      }
      for (const auto *name : {"__mdsl_native_read_forwarded_v1", "__mdsl_native_fused_pair_v1"})
      if (auto *function = implementation->getFunction(name)) {
        if (function->isDeclaration()) {
          result.error = "compiler-owned optional native shim definition is missing";
          return result;
        }
        function->removeFnAttr(llvm::Attribute::OptimizeNone);
        function->removeFnAttr(llvm::Attribute::NoInline);
      }
      // Inspection provenance is covered by the existing final-LLVM pairing;
      // it is not an import certificate or part of the unchanged math DSO.
      implementation->getOrInsertNamedMetadata("mdsl.native_shims")->addOperand(
          llvm::MDNode::get(context, llvm::MDString::get(context, "optimized-v1")));
    }
    auto control = llvm::parseAssemblyString(native->controlLLVM(), diagnostic, context);
    if (!control || control->getTargetTriple() != implementation->getTargetTriple() ||
        !implementation->getTargetTriple().isX86() || !implementation->getTargetTriple().isArch64Bit() ||
        !implementation->getTargetTriple().isOSLinux() || llvm::verifyModule(*control)) {
      result.error = "MLIR-native control target/module differs from authenticated shell"; return result;
    }
    // The control graph has only default-address-space pointers, i32/i64 and f32.
    // Set the verified target shell layout before linking; no record layout,
    // byte offsets or aggregate ABI were manufactured by the MLIR lowering.
    if (!implementation->getDataLayout().isLittleEndian() ||
        implementation->getDataLayout().getPointerSizeInBits() != 64) {
      result.error = "MLIR-native v1 requires the native little-endian 64-bit host"; return result;
    }
    control->setDataLayout(implementation->getDataLayout());
    unsigned entry_count = 0;
    for (const auto &fn : *control) {
      auto *peer = implementation->getFunction(fn.getName());
      const bool entry = fn.getName() == "__mdsl_native_control_v1";
      if (!peer || fn.isDeclaration() == entry || peer->isDeclaration() != entry ||
          fn.getFunctionType() != peer->getFunctionType() || fn.getCallingConv() != peer->getCallingConv() ||
          fn.isVarArg() || !fn.getName().starts_with("__mdsl_native_")) {
        result.error = "MLIR-native control and compiler-owned bridge ABI/definitions differ"; return result;
      }
      entry_count += entry;
    }
    if (entry_count != 1 || llvm::Linker::linkModules(*implementation, std::move(control)) ||
        llvm::verifyModule(*implementation)) {
      result.error = "MLIR-native control did not link into its checked private shell"; return result;
    }
  }
  ArtifactSymbolOwnershipReport ownership;
  if (!verifyHostArtifactSymbolOwnership(*original_module, inputs.symbol_artifacts,
                                        ownership, result.error)) return result;
  auto linked = linkAuthenticatedHostThunk(*original_module, *implementation,
      {compilation.emission.host_symbol, compilation.emission.helper_symbol,
       compilation.emission.retired_value_helpers});
  if (!linked) { result.error = linked.error; return result; }
  if (compilation.host->regionLibrary())
    for (const auto &step : evidence.entryBinding()->iteration_steps)
      if (linked.module->getNamedValue(step.mangled_name)) {
        result.error = "iteration step unexpectedly survived shared thunk replacement";
        return result;
      }
  if (!compilation.inputsUnchanged(result.error)) return result;
  {
    llvm::raw_string_ostream output(compilation.llvm_ir);
    linked.module->print(output, nullptr);
  }
  result.compilation = std::move(compilation);
  return result;
}

ExperimentalLLVMCompilationResult compileExperimentalRegionToLLVM(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const ExperimentalCompilerInputs &inputs, ClosedCpuPolicy policy,
    ClosedHostOptimization optimization) {
  auto result = compileRegion(evidence, inputs, policy, {}, optimization);
  if (result && inputs.source_pattern_binding)
    result.compilation->source_pattern_compilation = std::shared_ptr<const SourcePatternCompiledBinding>(
        new SourcePatternCompiledBinding(inputs.source_pattern_binding, *result.compilation));
  return result;
}

ExperimentalLLVMCompilationResult compileExperimentalRegionToLLVMForTesting(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const ExperimentalCompilerInputs &inputs, ClosedCpuPolicy policy,
    const std::function<void()> &after_staging, ClosedHostOptimization optimization) {
  auto result = compileRegion(evidence, inputs, policy, after_staging, optimization);
  if (result && inputs.source_pattern_binding)
    result.compilation->source_pattern_compilation = std::shared_ptr<const SourcePatternCompiledBinding>(
        new SourcePatternCompiledBinding(inputs.source_pattern_binding, *result.compilation));
  return result;
}
} // namespace matcore::mdslc::codegen
