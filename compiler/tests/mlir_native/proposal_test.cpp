// Diagnostic-only mutations: verify first with upstream MLIR, then require
// refusal by MDSLC's source-bound verifier. No proposal is ever issued/linked.
#include "DriverSupport.h"
#include "SourcePattern.h"
#include "../../lib/frontend/frontend.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/mlir/MatcoreBufferizedGemmHandoff.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace cg = matcore::mdslc::codegen;
namespace cr = matcore::mdslc::closed_region;
namespace dr = matcore::mdslc::driver;
namespace fe = matcore::mdslc::frontend;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace {
constexpr auto controlName = "__mdsl_native_control_v1";
constexpr auto checkedName = "__mdsl_native_checked_apply_v1";
static_assert(!std::is_default_constructible_v<cg::MlirNativeRegion>);
static_assert(!std::is_copy_constructible_v<cg::MlirNativeRegion>);
void require(bool condition, const std::string &why) {
  if (!condition) throw std::runtime_error(why);
}
auto calls(mlir::ModuleOp module, llvm::StringRef name, unsigned expected) {
  std::vector<mlir::func::CallOp> found;
  auto control = module.lookupSymbol<mlir::func::FuncOp>(controlName);
  require(bool(control), "missing derived control function");
  control.walk([&](mlir::func::CallOp call) {
    if (call.getCallee() == name) found.push_back(call);
  });
  require(found.size() == expected, "wrong number of real calls to " + name.str());
  return found;
}

void shimIsolation(const dr::Installation &installation) {
  std::string error;
  auto dir = dr::support::create_temp_directory_v1("mdslc-shim-isolation", error);
  require(bool(dir), error);
  for (auto name : {"input", "base", "fast", "cross"})
    std::filesystem::create_directory(dir->path() / name);
  const auto source = dir->path() / "input/collision.mdsl";
  dr::write(source, R"cpp(#include <matcore/region.h>
#ifdef __OPTIMIZE__
#error frozen frontend optimization macros changed
#endif
namespace m = matcore::mdsl;
MATCORE_REGION m::Result pipeline(m::Storage A, m::Storage C) noexcept {
  auto a = m::read(A, 2, 2);
  auto b = m::gemm(a, a, m::Numerics::strict_f32);
  m::publish(b, C);
  m::observe(C);
  auto rows = m::rows(b);
  auto cols = m::cols(b);
  auto c = m::read(C, rows, cols);
  auto d = m::gemm(a, c, m::Numerics::strict_f32);
  m::publish(d, C);
  return m::complete();
}
// Ordinary host definitions with real uses. LLVM must localize the helper's
// copies before merging it with either of these symbol spellings.
extern "C" __attribute__((noinline)) int __mdsl_native_read_v1(int v) { return 73+v; }
extern "C" bool ordinary_host(matcore::mdslc::runtime::closed_host_v1::Status s) {
  return __mdsl_native_read_v1(2)==75 && static_cast<bool>(s);
}
)cpp");
  dr::SourcePatternBundle tiled(dir->path()/"tile"), peeled(dir->path()/"peel");
  auto admitted = fe::admitExperimentalRegionHost(installation.options(source, {}), source.parent_path().string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, "pipeline");
  require(bool(admitted), admitted.error);
  const auto &e = *admitted.evidence;
  constexpr auto policy = cg::ClosedCpuPolicy::GeneratedStrict;
  constexpr auto forward = cg::ClosedHostOptimization::PublicationReadForwarding;
  constexpr auto native = cg::ExperimentalCompilerPipeline::MlirNative;
  auto sourceA = dr::SourcePatternInstance::issue(installation, tiled, e, "pipeline", policy, forward,
      {5, 1, dr::SourcePatternRealizationV1::OutputTiledMKN, native});
  auto sourceB = dr::SourcePatternInstance::issue(installation, peeled, e, "pipeline", policy, forward,
      {5, 1, dr::SourcePatternRealizationV1::OutputTiledPeelNMKN, native});
  auto baseInput = sourceA.compilerInputs(dir->path()/"base", e);
  auto fastInput = sourceA.compilerInputs(dir->path()/"fast", e);
  fastInput.optimize_native_shims = true;
  auto base = cg::compileExperimentalRegionToLLVM(e, baseInput, policy, forward);
  auto fast = cg::compileExperimentalRegionToLLVM(e, fastInput, policy, forward);
  require(bool(base) && bool(fast), base.error + fast.error);
  sourceA.verifyCompilation(*base.compilation);
  sourceA.verifyCompilation(*fast.compilation);
  auto crossed = sourceB.compilerInputs(dir->path()/"cross", e);
  require(!fast.compilation->source_pattern_compilation->matches(*fast.compilation, crossed.source_pattern_binding, error),
          "same-arithmetic unit-N peel borrowed native tile compilation");
  crossed.symbol_artifacts = baseInput.symbol_artifacts;
  auto swapped = cg::compileExperimentalRegionToLLVM(e, crossed, policy, forward);
  require(!swapped && swapped.error.find("artifact bytes differ") != std::string::npos,
          "same-arithmetic unit-N tile DSO borrowed native peel request: " + swapped.error);
  auto hybrid = installation.compilerInputs(dir->path()/"cross");
  hybrid.optimize_native_shims = true;
  auto denied = cg::compileExperimentalRegionToLLVM(e, hybrid, policy, forward);
  require(!denied && denied.error.find("requires the source-issued MLIR-native") != std::string::npos,
          "unsupported hybrid optimization did not fail at compiler entry: " + denied.error);
  auto changed = *fast.compilation;
  changed.llvm_ir = base.compilation->llvm_ir;
  require(!changed.source_pattern_compilation->matches(changed, fastInput.source_pattern_binding, error),
          "optimized publication accepted substituted baseline LLVM");

  // Separate contexts keep textual identified types/attribute sets comparable.
  llvm::LLVMContext ctxA, ctxB;
  llvm::SMDiagnostic diag;
  auto a = llvm::parseAssemblyString(base.compilation->llvm_ir, diag, ctxA);
  auto b = llvm::parseAssemblyString(fast.compilation->llvm_ir, diag, ctxB);
  require(a && b && !a->getNamedMetadata("mdsl.native_shims") && b->getNamedMetadata("mdsl.native_shims"),
          "expected profile-marked, genuine pre-final linked LLVM");
  b->eraseNamedMetadata(b->getNamedMetadata("mdsl.native_shims"));
  std::set<std::string> allowed{"__mdsl_native_read_v1", "__mdsl_native_read_forwarded_v1", "__mdsl_native_gemm_v1",
      "__mdsl_native_observe_v1", "__mdsl_native_publish_v1", "__mdsl_native_complete_v1", "__mdsl_native_rows_v1",
      "__mdsl_native_columns_v1", "_ZNK7matcore5mdslc7runtime14closed_host_v16StatuscvbEv"};
  auto unchangedHost = [&](const char *name) {
    auto *f = b->getFunction(name);
    require(f && !f->isDeclaration() && !f->hasLocalLinkage() && f->hasFnAttribute(llvm::Attribute::OptimizeNone) &&
            f->hasFnAttribute(llvm::Attribute::NoInline), std::string("ordinary host attributes lost: ") + name);
  };
  unchangedHost("ordinary_host"); unchangedHost("__mdsl_native_read_v1");
  unchangedHost("_ZNK7matcore5mdslc7runtime14closed_host_v16StatuscvbEv");
  require(a->size() == b->size(), "profile changed LLVM function population");
  for (auto &f : *a) {
    auto *g = b->getFunction(f.getName());
    require(g != nullptr, "profile changed function identity: " + f.getName().str());
    if (!g->hasLocalLinkage() || g->isDeclaration()) continue;
    auto it = std::find_if(allowed.begin(), allowed.end(), [&](auto &name) {
      return g->getName() == name || g->getName().starts_with(name + ".");
    });
    if (it == allowed.end()) continue;
    for (auto attr : {llvm::Attribute::OptimizeNone, llvm::Attribute::NoInline}) {
      require(f.hasFnAttribute(attr) && !g->hasFnAttribute(attr), "unexpected shim attribute transition: " + *it);
      g->addFnAttr(attr);
    }
    allowed.erase(it);
  }
  require(allowed.empty(), "did not inspect all nine isolated helper definitions");
  auto print = [](const llvm::Function &f) { std::string s; llvm::raw_string_ostream os(s); f.print(os); return s; };
  // After restoring ONLY those attributes, all host and helper functions
  // (not just names, counts or metadata) must have their original definition.
  for (const auto &f : *a)
    require(print(f) == print(*b->getFunction(f.getName())), "profile changed LLVM definition: " + f.getName().str());
}
void graphCardinality(const dr::Installation &installation) {
  std::string error;
  auto dir = dr::support::create_temp_directory_v1("mdslc-graph-cardinality", error);
  require(bool(dir), error);
  for (unsigned products : {0U, 1U, 3U, 4U}) {
    const auto source = dir->path() / ("graph" + std::to_string(products) + ".mdsl");
    std::string cpp = "#include <matcore/region.h>\nnamespace m=matcore::mdsl;\n"
        "MATCORE_REGION m::Result pipeline(m::Storage A,m::Storage C) noexcept {\n"
        "auto a=m::read(A,2,2);\n";
    std::string last = "a";
    for (unsigned i=0;i<products;++i) {
      auto next = "v" + std::to_string(i);
      cpp += "auto " + next + "=m::gemm(" + last + ",a,m::Numerics::strict_f32);\n";
      last = next;
    }
    cpp += "m::publish(" + last + ",C); return m::complete();}\n";
    dr::write(source, cpp);
    auto admitted = fe::admitExperimentalRegionHost(installation.options(source, {}), source.parent_path().string(),
        {installation.public_header.path.string(), installation.storage_header.path.string()}, "pipeline");
    require(bool(admitted), admitted.error);
    constexpr auto none = cg::ClosedHostOptimization::None;
    auto issued = cg::MlirNativeRegion::issue(*admitted.evidence, none, false, error);
    if (!products) {
      require(!issued, "zero-product admission acquired unqualified execution authority");
      require(error == "MLIR-native v1 requires at least one supported strict mathematical operation",
              "zero-product admission returned the wrong refusal diagnostic: " + error);
      continue;
    }
    require(bool(issued), error);
    require(cg::verifyMlirNativeRegionProposal(*admitted.evidence, none, issued->structuredRegion(), error), error);
    mlir::MLIRContext ctx;
    matcore::mdslc::mlir_bridge::registerBufferizedGemmHandoffDialectsV1(ctx);
    ctx.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
    ctx.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
    auto graph = mlir::parseSourceString<mlir::ModuleOp>(issued->structuredRegion(), &ctx);
    require(bool(graph), "general source graph did not parse");
    auto sites = calls(*graph, "__mdsl_native_checked_apply_v1", products);
    if (products > 1) {
      // Same type, earlier dominating Value, wrong mathematical dependency.
      // Upstream validity must not substitute for the original source graph.
      sites.back().setOperand(3, sites.front().getOperand(3));
      require(mlir::succeeded(mlir::verify(*graph)), "dependency witness must remain valid upstream IR");
      require(!cg::verifyMlirNativeRegionProposal(*admitted.evidence, none, cr::printModule(*graph), error) &&
          error.starts_with("MLIR-native source frontier verification failed:"),
          "later mathematical dependency substitution passed: " + error);
    }
  }
}

void rankedProposals(const dr::Installation &installation) {
  std::string error;
  auto dir = dr::support::create_temp_directory_v1("mdslc-ranked-proposal", error);
  require(bool(dir),error);
  const auto source = dir->path()/"ranked.mdsl";
  const std::string header = "#include <matcore/region.h>\nnamespace m=matcore::mdsl;\n";
  dr::write(source, header + R"cpp(
MATCORE_REGION m::Result pipeline(m::Storage A, m::tensor_view<float,1> X,
                                  m::tensor_view<float,1> Y) noexcept {
  auto a=m::read(A,2,3);
  auto x=m::read(X,3);
  auto y=m::gemv(a,x,m::Orientation::normal,m::Numerics::strict_f32);
  auto z=m::gemv(a,y,m::Orientation::transpose,m::Numerics::strict_f32);
  m::publish(z,Y); m::observe(Y); return m::complete();
})cpp");
  auto admit = [&] {
    return fe::admitExperimentalRegionHost(installation.options(source,{}),source.parent_path().string(),
        {installation.public_header.path.string(),installation.storage_header.path.string()},"pipeline");
  };
  auto admitted = admit(); require(bool(admitted),admitted.error);
  constexpr auto none = cg::ClosedHostOptimization::None;
  auto native = cg::MlirNativeRegion::issue(*admitted.evidence,none,false,error);
  require(bool(native),error);
  require(native->hasRankedMath() && cg::verifyMlirNativeRegionProposal(*admitted.evidence,none,
      native->structuredRegion(),error),"source GEMV graph rejected: "+error);
  mlir::MLIRContext context;
  matcore::mdslc::mlir_bridge::registerBufferizedGemmHandoffDialectsV1(context);
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  for (unsigned mutation=0;mutation<4;++mutation) {
    auto module = mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(),&context);
    require(bool(module),"ranked graph parse failed");
    auto sites = calls(*module,"__mdsl_native_checked_gemv_v1",2);
    mlir::OpBuilder builder(&context);
    builder.setInsertionPoint(sites.back());
    if (mutation == 0) { // well-typed N/T function identity is not interchangeable
      auto reference = sites.back().getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      reference.setValueAttr(mlir::FlatSymbolRefAttr::get(&context,cpu::strictGemvSymbolV1(cr::MatrixOrientation::Normal)));
    } else if (mutation == 1) {
      auto zero = mlir::arith::ConstantOp::create(builder,sites.back().getLoc(),builder.getI64IntegerAttr(0));
      sites.back()->setOperand(5,zero);
    } else if (mutation == 2) {
      sites.back()->setOperand(4,sites.front().getOperand(4)); // stale but dominating vector handle
    } else {
      builder.clone(*sites.back().getOperand(0).getDefiningOp()); // unconsumed typed function reference
    }
    require(mlir::succeeded(mlir::verify(*module)),"ranked counterexample must be upstream-valid");
    require(!cg::verifyMlirNativeRegionProposal(*admitted.evidence,none,cr::printModule(*module),error) &&
        error.find("source frontier verification failed") != std::string::npos,
        "ranked counterexample escaped source-frontier checks: "+error);
  }
  for (bool used : {false,true}) {
    dr::write(source,header +
        "MATCORE_REGION m::Result pipeline(m::Storage A,m::tensor_view<float,1> X) noexcept {\n" +
        (used ? "auto x=m::read(X,2); m::observe(X);\n" : "") +
        "auto a=m::read(A,2,2); auto b=m::gemm(a,a,m::Numerics::strict_f32);\n"
        "auto c=m::gemm(b,a,m::Numerics::strict_f32); m::publish(c,A); return m::complete();}\n");
    auto vectorOnly = admit(); require(bool(vectorOnly),vectorOnly.error);
    require(!cg::MlirNativeRegion::issue(*vectorOnly.evidence,none,false,error) &&
        error.find("typed vector descriptors require a source GEMV graph") != std::string::npos,
        "unqualified vector descriptor borrowed legacy graph authority: "+error);
  }
}
int run(const std::filesystem::path &source, const std::filesystem::path &forwardSource) {
  const auto installation = dr::Installation::pinnedBuildTreeForTesting();
  graphCardinality(installation);
  rankedProposals(installation);
  shimIsolation(installation);
  auto options = installation.options(source, {});
  auto admission = fe::admitExperimentalRegionHost(options, source.parent_path().string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, "pipeline");
  require(bool(admission), "source admission: " + admission.error);
  const auto &evidence = *admission.evidence;
  mlir::MLIRContext context;
  auto witness = cr::buildModule(evidence.program(), context);
  require(bool(witness), witness.error);
  const auto original = cr::printModule(*witness.module);
  std::string error;
  require(fe::verifyClosedRegionMatchesEvidence(evidence, *witness.module, error), "original witness: " + error);
  constexpr auto none = cg::ClosedHostOptimization::None;
  auto issuance = cg::MlirNativeRegion::issue(evidence, none, false, error);
  require(bool(issuance), "B1 issuer did not return an artifact: " + error);
  require(issuance->matches(evidence, none, false, error) &&
      !issuance->matches(evidence, none, true, error), "sanitizer/source identity binding");
  require(issuance->leaf() && !issuance->controlLLVM().empty(), "missing executable projections");
  require(cr::printModule(*witness.module) == original &&
      original.find("inspection_only_no_execution") != std::string::npos,
      "execution issuance changed the source witness");
  require(cg::verifyMlirNativeRegionProposal(evidence, none, issuance->structuredRegion(), error),
          "authentic derived graph must pass diagnostic verifier: " + error);
  require(!cg::verifyMlirNativeRegionProposal(evidence, none, original, error),
          "original inspection witness must not be accepted as a derived graph");
  matcore::mdslc::mlir_bridge::registerBufferizedGemmHandoffDialectsV1(context);
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  auto originalGraph = mlir::parseSourceString<mlir::ModuleOp>(issuance->structuredRegion(), &context);
  require(bool(originalGraph), "issued derived graph did not parse independently");
  auto reject = [&](const char *why, bool typedFrontier, auto mutation) {
    mlir::OwningOpRef<mlir::ModuleOp> modified = originalGraph->clone();
    mutation(*modified);
    require(mlir::succeeded(mlir::verify(*modified)), std::string(why) + ": mutation is invalid MLIR");
    auto text = cr::printModule(*modified);
    require(text != cr::printModule(*originalGraph), std::string(why) + ": vacuous mutation");
    error.clear();
    require(!cg::verifyMlirNativeRegionProposal(evidence, none, text, error) && !error.empty(),
            std::string(why) + ": source-inconsistent valid MLIR was accepted");
    if (typedFrontier)
      require(error.starts_with("MLIR-native source frontier verification failed:"),
              std::string(why) + ": expected typed frontier refusal, got: " + error);
  };
  reject("strict payload no longer starts from positive zero", false, [](mlir::ModuleOp m) {
    auto body = m.lookupSymbol<mlir::func::FuncOp>(cpu::kStrictGemmSymbolV1);
    require(bool(body), "missing strict outlined body");
    unsigned seeds = 0;
    body.walk([&](mlir::arith::ConstantOp op) {
      if (op.getType().isF32()) {
        op.setValueAttr(mlir::Builder(op.getContext()).getF32FloatAttr(1.0));
        ++seeds;
      }
    });
    require(seeds == 1, "wrong strict fill seed count");
  });
  reject("second checked call consumes another function", true, [](mlir::ModuleOp m) {
    auto second = calls(m, checkedName, 2).back();
    auto original = second.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
    require(bool(original), "GEMM site does not reference a structured body");
    auto body = m.lookupSymbol<mlir::func::FuncOp>(original.getValue());
    require(bool(body), "GEMM function operand is not a resolved symbol");
    auto other = body.clone();
    other.setName("__different_strict_gemm");
    m.push_back(other);
    mlir::OpBuilder builder(second);
    auto ref = mlir::func::ConstantOp::create(builder, second.getLoc(), other.getFunctionType(), other.getName());
    second->setOperand(0, ref);
  });
  reject("swap second noncommuting mathematical inputs", true, [](mlir::ModuleOp m) {
    auto second = calls(m, checkedName, 2).back();
    auto lhs = second.getOperand(3), rhs = second.getOperand(4);
    require(lhs != rhs, "test needs distinguishable carry and other input");
    second->setOperand(3, rhs); second->setOperand(4, lhs);
  });
  reject("observe before publish with otherwise ordered frontiers", true, [](mlir::ModuleOp m) {
    auto publish = calls(m, "__mdsl_native_publish_v1", 2).front();
    auto observe = calls(m, "__mdsl_native_observe_v1", 2).front();
    require(publish.getOperand(3) == observe.getOperand(2), "test needs observation of first publication");
    // Keep status branches and their original numbered frontiers; change which
    // actual operations those frontiers perform, without violating dominance.
    mlir::OpBuilder b(publish);
    auto early = mlir::func::CallOp::create(b, publish.getLoc(), observe.getCallee(),
        observe.getResultTypes(), mlir::ValueRange{publish.getOperand(0), publish.getOperand(1), publish.getOperand(3)});
    b.setInsertionPoint(observe);
    auto late = mlir::func::CallOp::create(b, observe.getLoc(), publish.getCallee(),
        publish.getResultTypes(), mlir::ValueRange{observe.getOperand(0), observe.getOperand(1),
            publish.getOperand(2), observe.getOperand(2)});
    publish->replaceAllUsesWith(early.getResults()); observe->replaceAllUsesWith(late.getResults());
    publish.erase(); observe.erase();
  });
  reject("later execution on failure edge", true, [](mlir::ModuleOp m) {
    auto second = calls(m, checkedName, 2).back();
    auto terminator = mlir::cast<mlir::cf::CondBranchOp>(second->getBlock()->getTerminator());
    auto test = terminator.getCondition().getDefiningOp<mlir::LLVM::ICmpOp>();
    require(bool(test) && test.getPredicate() == mlir::LLVM::ICmpPredicate::ne, "expected successful non-null edge");
    test.setPredicate(mlir::LLVM::ICmpPredicate::eq);
  });
  // The build's stock DSO is genuinely valid, with the same baseline math and
  // adapter ABI. Neither it nor a caller-selected pipeline may borrow B1's
  // source/instance seal. Exercise the actual compiler gate, not a manifest parser.
  auto tmp = dr::support::create_temp_directory_v1("mdslc-b1-binding", error);
  require(bool(tmp), error);
  dr::SourcePatternBundle bundle(tmp->path() / "product");
  constexpr auto strict = cg::ClosedCpuPolicy::GeneratedStrict;
  auto instance = dr::SourcePatternInstance::issue(installation, bundle, evidence, "pipeline", strict,
      none, {0, 0, dr::SourcePatternRealizationV1::ScalarMNK, cg::ExperimentalCompilerPipeline::MlirNative});
  auto inputs = instance.compilerInputs(tmp->path(), evidence);
  auto refused = [&](const fe::AuthenticatedClosedRegionEvidence &e, auto changed, const char *diagnostic) {
    auto result = cg::compileExperimentalRegionToLLVM(e, changed, strict, none);
    require(!result && result.error.find(diagnostic) != std::string::npos,
            std::string("wrong source binding refusal: ") + result.error);
  };
  auto altered = inputs;
  altered.pipeline = cg::ExperimentalCompilerPipeline::Hybrid;
  refused(evidence, altered, "does not match the selected compiler pipeline");
  altered = inputs;
  altered.source_pattern_binding.reset();
  refused(evidence, altered, "requires its source-issued control");
  altered = inputs;
  altered.symbol_artifacts = installation.symbolArtifacts();
  refused(evidence, altered, "artifact bytes differ from the immutable issued candidate");
  auto reissued = fe::admitExperimentalRegionHost(options, source.parent_path().string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, "pipeline");
  require(bool(reissued), reissued.error);
  refused(*reissued.evidence, inputs, "differs from authenticated source");
  std::cout << "Source witness preserved; five upstream-valid graph mutations and four B1 binding substitutions refused\n";
  auto selected = fe::admitExperimentalRegionHost(installation.options(forwardSource, {}),
      forwardSource.parent_path().string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, "pipeline");
  require(bool(selected), selected.error);
  constexpr auto optimize = cg::ClosedHostOptimization::PublicationReadForwarding;
  auto forward = cg::MlirNativeRegion::issue(*selected.evidence, optimize, false, error);
  require(bool(forward), "forwarding source issuance: " + error);
  require(cg::verifyMlirNativeRegionProposal(*selected.evidence, optimize, forward->structuredRegion(), error),
          "original optimized graph rejected: " + error);
  auto graph = mlir::parseSourceString<mlir::ModuleOp>(forward->structuredRegion(), &context);
  require(bool(graph), "optimized graph did not parse independently");
  auto read = calls(*graph, "__mdsl_native_read_forwarded_v1", 1).front();
  auto publish = calls(*graph, "__mdsl_native_publish_v1", 2).front();
  auto wrong = calls(*graph, checkedName, 2).front().getOperand(3);
  require(read.getNumOperands()==7 && read.getOperand(5)==publish.getOperand(2) &&
          wrong!=read.getOperand(5) && wrong.getType()==read.getOperand(5).getType(),
          "test requires f4's actual published C owner and a distinct dominating A handle");
  read->setOperand(5,wrong); // both runtime values are 2x2; extents cannot distinguish them
  require(mlir::succeeded(mlir::verify(*graph)), "stale-value mutation must be upstream-valid");
  error.clear();
  require(!cg::verifyMlirNativeRegionProposal(*selected.evidence, optimize, cr::printModule(*graph), error) &&
          error == "MLIR-native source frontier verification failed: forwarded read uses a stale or unissued immutable value",
          "typed verifier failed to reject wrong publication SSA value: " + error);
  std::cout << "Upstream-valid same-type stale published-value substitution rejected by typed verifier\n";
  return 0;
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected paths to two_gemm.mdsl and forward.mdsl");
    return run(std::filesystem::absolute(argv[1]),std::filesystem::absolute(argv[2]));
  } catch (const std::exception &e) {
    std::cerr << "MLIR-native proposal test: " << e.what() << '\n';
    return 1;
  }
}
