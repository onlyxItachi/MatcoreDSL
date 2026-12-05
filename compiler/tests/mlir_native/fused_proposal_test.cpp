// Source-derived native pair and typed, upstream-valid proposal falsifiers.
#include "DriverSupport.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace cg = matcore::mdslc::codegen;
namespace dr = matcore::mdslc::driver;
namespace cr = matcore::mdslc::closed_region;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace fe = matcore::mdslc::frontend;
namespace {
constexpr auto pair = cg::ClosedHostOptimization::StrictFusedPair;
constexpr auto checked = "__mdsl_native_checked_fused_pair_v1";
void require(bool ok, const std::string &why) { if (!ok) throw std::runtime_error(why); }
mlir::func::CallOp pairCall(mlir::ModuleOp module) {
  mlir::func::CallOp result;
  module.walk([&](mlir::func::CallOp op) {
    if (op.getCallee() != checked) return;
    require(!result, "duplicate checked pair"); result = op;
  });
  require(bool(result) && result.getNumOperands() == 8, "missing compound checked pair"); return result;
}
void run(const std::filesystem::path &eligible, const std::filesystem::path &ineligible) {
  auto sdk = dr::Installation::pinnedBuildTreeForTesting();
  auto admit = [&](const std::filesystem::path &source, const char *region) {
    return fe::admitExperimentalRegionHost(sdk.options(source, {}), source.parent_path().string(),
        {sdk.public_header.path.string(), sdk.storage_header.path.string()}, region);
  };
  auto input = admit(eligible, "strict_fused_pipeline"); require(bool(input), input.error);
  const auto &e = *input.evidence;
  std::string error;
  mlir::MLIRContext context;
  auto witness = cr::buildModule(e.program(), context); require(bool(witness), witness.error);
  const auto original = cr::printModule(*witness.module);
  auto plan = cg::deriveClosedHostPlan(e,pair); require(bool(plan), plan.error);
  require(plan.plan->strictFusedPairs().size() == 1, "expected one source pair");
  auto spec = plan.plan->strictFusedPairs().front();
  auto fused = cg::MlirNativeRegion::issue(e, pair, false, error); require(bool(fused), error);
  require(fused->isFusedPair() && !fused->leaf() && fused->fusedPairLeaf(), "wrong arithmetic artifact selected");
  require(original == cr::printModule(*witness.module) && fe::verifyClosedRegionMatchesEvidence(e,*witness.module,error),
          "original admission witness changed: " + error);
  require(fused->shellInvocation().find("mch::Value slot_" + std::to_string(spec.intermediate) + ";") == std::string::npos &&
          fused->shellInvocation().find("mch::Value slot_" + std::to_string(spec.result) + ";") != std::string::npos,
          "shell must retain E's checked output slot but no C slot");
  require(cg::verifyMlirNativeRegionProposal(e,pair,fused->structuredRegion(),error), error);
  auto seed = cpu::RegionStrictOutlineV1::seed(context); require(bool(seed.structured), seed.error);
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>(); context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  auto graph = mlir::parseSourceString<mlir::ModuleOp>(fused->structuredRegion(), &context);
  auto isolated = mlir::parseSourceString<mlir::ModuleOp>(fused->fusedPairLeaf().structured_ir, &context);
  require(graph && isolated, "did not parse the actual region and arithmetic projections");
  auto call = pairCall(*graph);
  auto ref = call.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
  require(ref && ref->hasOneUse() && ref.getValue() == cpu::kStrictFusedGemmSymbolV1 &&
      !graph->lookupSymbol<mlir::func::FuncOp>(cpu::kStrictGemmSymbolV1), "incorrect checked body binding");
  auto math = graph->lookupSymbol<mlir::func::FuncOp>(ref.getValue());
  auto leaf = isolated->lookupSymbol<mlir::func::FuncOp>(ref.getValue());
  require(math && leaf && mlir::OperationEquivalence::isEquivalentTo(math,leaf,mlir::OperationEquivalence::IgnoreLocations),
          "reachable pair does not equal transported structured function");
  auto mutate = [&](const char *name, bool frontierFailure, auto mutation) {
    mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone(); mutation(*clone);
    require(mlir::succeeded(mlir::verify(*clone)), std::string(name) + " is not a valid-MLIR falsifier");
    require(!cg::verifyMlirNativeRegionProposal(e,pair,cr::printModule(*clone),error), std::string("accepted ") + name);
    require(frontierFailure == error.starts_with("MLIR-native source frontier verification failed:"),
            std::string(name) + ": wrong diagnostic gate: " + error);
  };
  mutate("counterfeit second frontier", true, [](mlir::ModuleOp m) {
    auto op = pairCall(m); op.setOperand(3, op.getOperand(2));
  });
  mutate("noncommuting input swap", true, [](mlir::ModuleOp m) {
    auto op = pairCall(m); auto a = op.getOperand(4); op.setOperand(4,op.getOperand(5)); op.setOperand(5,a);
  });
  mutate("wrong E owner", true, [](mlir::ModuleOp m) {
    auto op = pairCall(m); auto owner = mlir::cast<mlir::BlockArgument>(op.getOperand(7));
    op.setOperand(7,owner.getOwner()->getArgument(owner.getArgNumber()-1));
  });
  mutate("wrong successful E edge", true, [](mlir::ModuleOp m) {
    auto op = pairCall(m); auto branch = mlir::cast<mlir::cf::CondBranchOp>(op->getBlock()->getTerminator());
    branch.getTrueDestOperandsMutable().assign(op.getOperand(4));
  });
  mutate("sever C tensor SSA", false, [](mlir::ModuleOp m) {
    auto fn = m.lookupSymbol<mlir::func::FuncOp>(cpu::kStrictFusedGemmSymbolV1);
    auto products = llvm::to_vector(fn.front().getOps<mlir::linalg::MatmulOp>());
    require(products.size() == 2 && products[1].getOperand(0) == products[0].getResult(0), "no real C tensor edge");
    products[1].setOperand(0,fn.getArgument(0));
  });
  auto other = admit(ineligible,"pipeline"); require(bool(other), other.error);
  require(!cg::MlirNativeRegion::issue(*other.evidence,pair,false,error) && error.find("eligible") != std::string::npos,
          "intermediate publication/observation was fused: " + error);
  require(!cg::MlirNativeRegion::issue(e,pair,false,error,cpu::StrictGemmScheduleV1::OutputTiledMKN,{5,3}),
          "pair incorrectly accepted single-output tiling");
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "expected strict_fused_pair.mdsl and two_gemm.mdsl");
    run(std::filesystem::absolute(argv[1]), std::filesystem::absolute(argv[2]));
    std::cout << "Native pair: transported strict body, five valid-MLIR substitutions and source refusals checked\n";
  } catch (const std::exception &ex) { std::cerr << ex.what() << '\n'; return 1; }
}
