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
#include <filesystem>
#include <iostream>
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
int run(const std::filesystem::path &source) {
  const auto installation = dr::Installation::pinnedBuildTreeForTesting();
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
      none, {0, 0, dr::SourcePatternRealizationV1::MlirNativeScalar});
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
  return 0;
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 2, "expected path to two_gemm.mdsl");
    return run(std::filesystem::absolute(argv[1]));
  } catch (const std::exception &e) {
    std::cerr << "MLIR-native proposal test: " << e.what() << '\n';
    return 1;
  }
}
