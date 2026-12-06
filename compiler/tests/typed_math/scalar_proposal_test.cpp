// Falsifiers are valid MLIR. This is inspection of sealed derivation, not execution.
#include "DriverSupport.h"
#include "SourcePattern.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace cg = matcore::mdslc::codegen;
namespace cr = matcore::mdslc::closed_region;
namespace dr = matcore::mdslc::driver;
namespace fe = matcore::mdslc::frontend;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace {
void require(bool ok, const std::string &why) { if (!ok) throw std::runtime_error(why); }
void run(const std::filesystem::path &source) {
  const auto sdk = dr::Installation::pinnedBuildTreeForTesting();
  auto input = fe::admitExperimentalRegionHost(sdk.options(source, {}), source.parent_path().string(),
      {sdk.public_header.path.string(), sdk.storage_header.path.string()}, "pipeline");
  require(bool(input), input.error);
  const auto &e = *input.evidence;
  std::string error;
  constexpr auto opt = cg::ClosedHostOptimization::None;
  auto native = cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(native),error);
  require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
  mlir::MLIRContext context;
  auto seed = cpu::RegionStrictOutlineV1::seed(context); require(bool(seed.structured),seed.error);
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  auto graph = mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(),&context);
  require(bool(graph),"could not parse actual scalar region");
  auto mutate = [&](const char *label, auto action) {
    mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone();
    llvm::SmallVector<mlir::LLVM::LoadOp> loads;
    llvm::SmallVector<mlir::func::CallOp> math;
    clone->walk([&](mlir::func::CallOp op) {
      if (op.getCallee().starts_with("__mdsl_native_checked_scalar_")) math.push_back(op);
    });
    require(math.size()==3,"expected checked multiply, add and terminal dead multiply");
    auto control = math.front()->getParentOfType<mlir::func::FuncOp>();
    control.walk([&](mlir::LLVM::LoadOp op) { loads.push_back(op); });
    require(loads.size()==3,"expected exactly one successful f32 issue per scalar operation");
    action(loads,math);
    require(mlir::succeeded(mlir::verify(*clone)),std::string(label)+": not a valid MLIR falsifier");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            std::string(label)+": failed to refuse at the source-frontier gate: "+error);
  };
  mutate("premature scalar load",[](auto &loads, auto &math) {
    loads[0]->moveBefore(math[0].getOperation());
  });
  mutate("wrong private output slot",[](auto &loads, auto &math) {
    loads[0]->setOperand(0,math.back().getOperands().back());
  });
  mutate("substitute parameter for prior arithmetic result",[](auto &, auto &math) {
    math[1]->setOperand(3,math[0].getOperand(3));
  });
  mutate("invented align-64 stack guarantee",[](auto &loads, auto &) {
    mlir::Builder b(loads.front().getContext());
    loads.front()->setAttr("alignment",b.getI64IntegerAttr(64));
  });
  mutate("lost terminal dead scalar",[](auto &loads, auto &) { loads.back().erase(); });
}
}
int main(int argc, char **argv) {
  try {
    if (argc!=2) return 2;
    run(std::filesystem::absolute(argv[1]));
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
