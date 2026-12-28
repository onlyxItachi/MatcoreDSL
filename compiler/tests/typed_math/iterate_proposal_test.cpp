// Falsify actual issued SSA and SCF bodies. Mutated modules are never executed.
#include "DriverSupport.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/codegen/GeneralTensor.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace dr = matcore::mdslc::driver;
namespace cg = matcore::mdslc::codegen;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace cr = matcore::mdslc::closed_region;
namespace fe = matcore::mdslc::frontend;

namespace {
void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

void challenge(const std::filesystem::path &fixture) {
  dr::Staging stage(std::filesystem::temp_directory_path());
  const auto source=stage.path/"recurrences.mdsl";
  std::ifstream input(fixture);
  const std::string contents((std::istreambuf_iterator<char>(input)),{});
  const auto mark=contents.find("// APPEND_ORACLE");
  require(mark!=std::string::npos,"expected complete source fixture");
  dr::write(source,contents.substr(0,mark));
  const auto sdk=dr::Installation::pinnedBuildTreeForTesting();
  auto admission=fe::admitExperimentalRegionHost(sdk.options(source,{}),source.parent_path().string(),
      {sdk.public_header.path.string(),sdk.storage_header.path.string()},"pipeline");
  require(bool(admission),admission.error);
  const auto &e=*admission.evidence;
  std::string error;
  const auto opt=cg::ClosedHostOptimization::None;
  auto native=cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(native),error);
  require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
  require(e.entryBinding() && e.entryBinding()->iteration_steps.size()==2 &&
          e.entryBinding()->value_helpers.empty(),"expected two distinct step definitions");
  mlir::MLIRContext context;
  auto dialects=cpu::RegionStrictOutlineV1::seed(context);
  require(bool(dialects.structured),dialects.error);
  context.loadDialect<mlir::cf::ControlFlowDialect,mlir::LLVM::LLVMDialect,mlir::scf::SCFDialect>();
  auto module=mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(), &context);
  require(bool(module),"parse issued recurrence graph");

  for (unsigned change=0;change!=7;++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=module->clone();
    llvm::SmallVector<mlir::func::CallOp> calls;
    llvm::SmallVector<mlir::scf::ForOp> loops;
    copy->walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_28_")) calls.push_back(call);
    });
    copy->walk([&](mlir::scf::ForOp loop){ loops.push_back(loop); });
    require(calls.size()==5 && loops.size()==2,"expected five checked sites, two typed bodies");
    auto call=calls[1];
    auto loop=loops.front();
    auto params=loop->getBlock()->getArguments();
    require(call.getNumOperands()==7 && params.size()==3 && loop.getNumRegionIterArgs()==1,
            "expected explicit count, seed and invariant");
    switch (change) {
    case 0: call->setOperand(5,call.getOperand(2)); break; // frontier as count
    case 1: call->setOperand(3,call.getOperand(4)); break; // replace seed
    case 2: call->setOperand(4,call.getOperand(3)); break; // replace invariant
    case 3: loop.getInitArgsMutable().assign(mlir::ValueRange{params[1]}); break;
    case 4: loop.getUpperBoundMutable().set(loop.getStep()); break;
    case 5: loop.getBody()->getTerminator()->setOperand(0,loop.getRegionIterArgs().front()); break;
    case 6: {
      auto mul=mlir::dyn_cast<mlir::arith::MulFOp>(loop.getBody()->front());
      require(bool(mul),"expected leading strict product");
      mul->setOperand(0,params[1]);
      break;
    }
    }
    require(mlir::succeeded(mlir::verify(*copy)),"invalid test mutation");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
            !error.empty() && error!="invalid MLIR-native proposal",
            "source-unrelated recurrence accepted: "+std::to_string(change));
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc==2,"expected iterate fixture");
    challenge(argv[1]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
