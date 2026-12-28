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
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>

namespace dr = matcore::mdslc::driver;
namespace cg = matcore::mdslc::codegen;
namespace ten = cg::tensor;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace cr = matcore::mdslc::closed_region;
namespace fe = matcore::mdslc::frontend;

namespace {
void require(bool ok, const std::string &message) {
  if (!ok) throw std::runtime_error(message);
}

// Independent of the issuer's recipe keys. Each fixture has two same-ABI
// bodies; even a dead result must select the right one at its own frontier.
using Dispatch = std::map<std::uint64_t,llvm::StringRef>;
constexpr auto square="__mdsl_tensor_body_28_mul1_1_add3_2";
constexpr auto affine="__mdsl_tensor_body_28_mul1_2_add3_2";
constexpr auto settle="__mdsl_tensor_body_28_div2_1_sub1_3";
constexpr auto rescale="__mdsl_tensor_body_28_div1_2_sub3_2";
const Dispatch products={{3,square},{7,square},{10,affine},{13,square},{16,affine}};
const Dispatch divisions={{3,settle},{6,rescale},{9,settle}};

void checkDispatch(const std::string &ir,const Dispatch &expected) {
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic diag;
  auto module=llvm::parseAssemblyString(ir,diag,ctx);
  require(module && !llvm::verifyModule(*module),"invalid emitted LLVM");
  auto *fn=module->getFunction("__matcore_strict_tensor_v2");
  require(fn && !fn->isDeclaration() && fn->arg_size()==9,"missing dispatcher");
  auto *sites=llvm::dyn_cast<llvm::SwitchInst>(fn->getEntryBlock().getTerminator());
  require(sites && sites->getCondition()==fn->getArg(0) && sites->getNumCases()==expected.size(),
          "missing site key");
  for (const auto &i:fn->getEntryBlock())
    require(!i.mayReadOrWriteMemory(),"memory access before site selection");
  auto returns=[](llvm::BasicBlock *block,unsigned status) {
    auto *ret=llvm::dyn_cast<llvm::ReturnInst>(block->getTerminator());
    auto *value=ret ? llvm::dyn_cast_or_null<llvm::ConstantInt>(ret->getReturnValue()) : nullptr;
    return value && value->equalsInt(status);
  };
  auto *invalid=sites->getDefaultDest();
  require(invalid->size()==1 && returns(invalid,0),"invalid dispatch must return failure without a write");
  for (auto site:sites->cases()) {
    auto f=site.getCaseValue()->getZExtValue();
    auto step=expected.find(f);
    require(step!=expected.end(),"unknown iteration frontier "+std::to_string(f));
    auto *check=site.getCaseSuccessor();
    for (const auto &i:*check)
      require(!i.mayReadOrWriteMemory(),"memory access before the signature guard");
    auto *branch=llvm::dyn_cast<llvm::BranchInst>(check->getTerminator());
    require(branch && branch->isConditional() && branch->getSuccessor(1)==invalid,
            "signature failure does not reject");
    // Follow the condition actually guarding the loads. A dead comparison
    // or an OR with some unrelated predicate does not guard the call.
    auto guards=[&](auto &&self, llvm::Value *v, unsigned slot, bool equal) -> bool {
      if (auto *op=llvm::dyn_cast<llvm::BinaryOperator>(v);
          op && op->getOpcode()==llvm::Instruction::And)
        return self(self,op->getOperand(0),slot,equal) ||
               self(self,op->getOperand(1),slot,equal);
      auto *cmp=llvm::dyn_cast<llvm::ICmpInst>(v);
      if (!cmp || cmp->getPredicate()!=(equal ? llvm::CmpInst::ICMP_EQ : llvm::CmpInst::ICMP_NE) ||
          cmp->getOperand(0)!=fn->getArg(slot)) return false;
      auto *other=cmp->getOperand(1);
      if (slot!=1) return llvm::isa<llvm::ConstantPointerNull>(other);
      auto *tag=llvm::dyn_cast<llvm::ConstantInt>(other);
      return tag && tag->equalsInt(28);
    };
    for (unsigned slot : {1u,2u,3u,4u,5u,6u,8u})
      require(guards(guards,branch->getCondition(),slot,slot==1 || slot==3 || slot==6 || slot==8),
              "missing required iteration guard for slot "+std::to_string(slot));
    auto *apply=branch->getSuccessor(0);
    require(returns(apply,1),"successful dispatch must return success");
    llvm::CallInst *body=nullptr;
    llvm::StoreInst *output=nullptr;
    for (auto &i:*apply) {
      if (auto *call=llvm::dyn_cast<llvm::CallInst>(&i)) {
        require(!body,"multiple issued bodies"); body=call;
      }
      if (auto *store=llvm::dyn_cast<llvm::StoreInst>(&i)) {
        require(!output,"multiple writes"); output=store;
      }
    }
    auto *callee=body ? body->getCalledFunction() : nullptr;
    require(callee && callee->hasInternalLinkage() && !callee->isDeclaration() &&
            body->arg_size()==3 && callee->getName()==step->second,
            "wrong step at frontier "+std::to_string(f));
    auto loadFrom=[&](unsigned arg,unsigned slot) {
      auto *value=llvm::dyn_cast<llvm::LoadInst>(body->getArgOperand(arg));
      return value && value->getParent()==apply && value->getPointerOperand()==fn->getArg(slot);
    };
    require(loadFrom(0,2) && body->getArgOperand(1)==fn->getArg(7) && loadFrom(2,5) &&
            output && output->getValueOperand()==body && output->getPointerOperand()==fn->getArg(4),
            "swapped state, invariant, count or output slot");
  }
}

enum class Arithmetic { Product, Division };
void challenge(const std::filesystem::path &fixture, Arithmetic arithmetic) {
  const bool division=arithmetic==Arithmetic::Division;
  const auto &expected=division ? divisions : products;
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
  checkDispatch(native->generalLeaf().llvm_ir,expected);
  ten::Recipe step{ten::abi::tensorSpec(ten::abi::TensorOp::ScalarIterate,0)};
  using K=ten::ScalarStep::Kind;
  if (division) step.steps={{K::Div,2,1},{K::Sub,1,3}};
  else step.steps={{K::Mul,1,1},{K::Add,3,2}};
  require(!ten::shim(step).empty() && ten::shim(step,1).empty() && ten::shim(step,2).empty(),
          "nonzero tensor loan mask accepted for a scalar recurrence");
  require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
  require(e.entryBinding() && e.entryBinding()->iteration_steps.size()==2 &&
          e.entryBinding()->value_helpers.empty(),"expected two distinct step definitions");
  mlir::MLIRContext context;
  auto dialects=cpu::RegionStrictOutlineV1::seed(context);
  require(bool(dialects.structured),dialects.error);
  context.loadDialect<mlir::cf::ControlFlowDialect,mlir::LLVM::LLVMDialect,mlir::scf::SCFDialect>();
  auto module=mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(), &context);
  require(bool(module),"parse issued recurrence graph");

  for (unsigned change=0;change!=(division ? 8u : 7u);++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=module->clone();
    llvm::SmallVector<mlir::func::CallOp> calls;
    llvm::SmallVector<mlir::scf::ForOp> loops;
    copy->walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_28_")) calls.push_back(call);
    });
    copy->walk([&](mlir::scf::ForOp loop){ loops.push_back(loop); });
    require(calls.size()==expected.size() && loops.size()==2,"wrong checked site or typed body count");
    // The division fixture's last result is unused. Its count, seed and
    // invariant must still be checked against the admitted outer graph.
    auto call=division ? calls.back() : calls[1];
    auto loop=loops.front();
    auto params=loop->getBlock()->getArguments();
    require(call.getNumOperands()==7 && params.size()==3 && loop.getNumRegionIterArgs()==1,
            "expected explicit count, seed and invariant");
    auto frontier=call.getOperand(2).getDefiningOp<mlir::arith::ConstantIntOp>();
    require(frontier && frontier.value()==(division ? 9 : 7),"wrong source frontier for mutation");
    switch (change) {
    case 0: call->setOperand(5,call.getOperand(2)); break; // frontier as count
    case 1: call->setOperand(3,call.getOperand(4)); break; // replace seed
    case 2: call->setOperand(4,call.getOperand(3)); break; // replace invariant
    case 3: loop.getInitArgsMutable().assign(mlir::ValueRange{params[1]}); break;
    case 4: loop.getUpperBoundMutable().set(loop.getStep()); break;
    case 5: loop.getBody()->getTerminator()->setOperand(0,loop.getRegionIterArgs().front()); break;
    case 6:
    case 7: {
      if (division) {
        auto *op=change==6 ? &loop.getBody()->front() : loop.getBody()->getTerminator()->getPrevNode();
        require(op && (change==6 ? mlir::isa<mlir::arith::DivFOp>(op) : mlir::isa<mlir::arith::SubFOp>(op)),
                "expected division followed by subtraction");
        auto lhs=op->getOperand(0);
        op->setOperand(0,op->getOperand(1));
        op->setOperand(1,lhs);
        break;
      }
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
    if (change<3)
      require(error.starts_with("MLIR-native source frontier verification failed:"),
              "recurrence operand reached structural comparison: "+error);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc==3,"expected product and division iterate fixtures");
    challenge(argv[1],Arithmetic::Product);
    challenge(argv[2],Arithmetic::Division);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
