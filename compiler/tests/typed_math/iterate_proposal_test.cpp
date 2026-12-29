// Falsify actual issued SSA and SCF bodies. Mutated modules are never executed.
#include "DriverSupport.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/codegen/GeneralTensor.h"
#include "../../lib/mlir/StrictReductionCarry.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/FMF.h"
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

// Independent of issuer keys. Even an unused result must select the right
// step at its own frontier.
using Dispatch = std::map<std::uint64_t,llvm::StringRef>;
constexpr auto square="__mdsl_tensor_body_28_mul1_1_add3_2";
constexpr auto affine="__mdsl_tensor_body_28_mul1_2_add3_2";
constexpr auto settle="__mdsl_tensor_body_28_div2_1_sub1_3";
constexpr auto rescale="__mdsl_tensor_body_28_div1_2_sub3_2";
const Dispatch products={{3,square},{7,square},{10,affine},{13,square},{16,affine}};
const Dispatch divisions={{3,settle},{6,rescale},{9,settle}};
constexpr auto newton="__mdsl_tensor_body_797_mul1_1_sub3_2_add1_1_div4_5_sub1_6";
const Dispatch grids={{3,newton},{7,newton},{10,newton}};
constexpr auto fieldNewton="__mdsl_tensor_body_197405_mul1_1_sub3_2_add1_1_div4_5_sub1_6";
const Dispatch fields={{3,fieldNewton},{7,fieldNewton},{10,fieldNewton}};

void checkDispatch(const std::string &ir,const Dispatch &expected, bool dense,
                   const std::map<std::uint64_t,unsigned> &literals={}) {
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
    const bool field=step->second==fieldNewton;
    auto *check=site.getCaseSuccessor();
    for (const auto &i:*check)
      require(!i.mayReadOrWriteMemory(),"memory access before the signature guard");
    auto *branch=llvm::dyn_cast<llvm::BranchInst>(check->getTerminator());
    require(branch && branch->isConditional() && branch->getSuccessor(1)==invalid,
            "signature failure does not reject");
    // Follow the condition actually guarding the loads. A dead comparison
    // or an OR with some unrelated predicate does not guard the call.
    auto guards=[&](auto &&self, llvm::Value *v, unsigned slot, bool equal, unsigned input=2) -> bool {
      if (auto *op=llvm::dyn_cast<llvm::BinaryOperator>(v);
          op && op->getOpcode()==llvm::Instruction::And)
        return self(self,op->getOperand(0),slot,equal,input) ||
               self(self,op->getOperand(1),slot,equal,input);
      // Slot 0 is the frontier, not a pointer. Here it requests the
      // distinct-input/output comparison rather than a null check.
      if (slot==0) {
        auto *neg=llvm::dyn_cast<llvm::BinaryOperator>(v);
        if (!neg || neg->getOpcode()!=llvm::Instruction::Xor ||
            !llvm::isa<llvm::ConstantInt>(neg->getOperand(1)) ||
            !llvm::cast<llvm::ConstantInt>(neg->getOperand(1))->isOne()) return false;
        auto *eq=llvm::dyn_cast<llvm::ICmpInst>(neg->getOperand(0));
        return eq && eq->getPredicate()==llvm::CmpInst::ICMP_EQ &&
               eq->getOperand(0)==fn->getArg(input) && eq->getOperand(1)==fn->getArg(4);
      }
      auto *cmp=llvm::dyn_cast<llvm::ICmpInst>(v);
      if (!cmp || cmp->getPredicate()!=(equal ? llvm::CmpInst::ICMP_EQ : llvm::CmpInst::ICMP_NE) ||
          cmp->getOperand(0)!=fn->getArg(slot)) return false;
      auto *other=cmp->getOperand(1);
      if (slot!=1) return llvm::isa<llvm::ConstantPointerNull>(other);
      auto *tag=llvm::dyn_cast<llvm::ConstantInt>(other);
      return tag && tag->equalsInt(field ? 197405 : dense ? 797 : 28);
    };
    for (unsigned slot : {1u,2u,3u,4u,5u,6u,8u})
      require(guards(guards,branch->getCondition(),slot,
                     slot==1 || (!field && slot==3) || (!dense && slot==6) || slot==8),
              "missing required iteration guard for slot "+std::to_string(slot));
    if (dense) require(guards(guards,branch->getCondition(),0,false), "unguarded state mutation");
    if (field) {
      // Seven signature checks and two output exclusions exhaust the
      // condition: no third relation may prohibit coincident read inputs.
      auto leaves=[](auto &&self, llvm::Value *v) -> unsigned {
        auto *op=llvm::dyn_cast<llvm::BinaryOperator>(v);
        if (!op || op->getOpcode()!=llvm::Instruction::And) return 1;
        return self(self,op->getOperand(0))+self(self,op->getOperand(1));
      };
      require(guards(guards,branch->getCondition(),0,false,3) && leaves(leaves,branch->getCondition())==9,
              "field must differ from the output but may coincide with the seed");
    }
    auto *apply=branch->getSuccessor(0);
    auto symbol=step->second.str();
    const unsigned countSlot=dense ? 6 : 5;
    llvm::LoadInst *checkedCount=nullptr;
    if (auto selected=literals.find(f); selected!=literals.end()) {
      // Only the signature-success edge may read the count. The mismatch
      // edge must reach the same write-free rejection as a bad pointer.
      auto *guard=apply;
      auto *test=llvm::dyn_cast<llvm::BranchInst>(guard->getTerminator());
      require(test && test->isConditional() && test->getSuccessor(1)==invalid,
              "literal mismatch does not reject");
      auto *eq=llvm::dyn_cast<llvm::ICmpInst>(test->getCondition());
      require(eq && eq->getParent()==guard && eq->getPredicate()==llvm::CmpInst::ICMP_EQ,
              "literal comparison does not guard the call");
      checkedCount=llvm::dyn_cast<llvm::LoadInst>(eq->getOperand(0));
      auto *bound=llvm::dyn_cast<llvm::ConstantInt>(eq->getOperand(1));
      require(guard->size()==3 && checkedCount && checkedCount->getParent()==guard &&
              checkedCount->isSimple() && checkedCount->getType()->isIntegerTy(64) &&
              checkedCount->getPointerOperand()==fn->getArg(countSlot) &&
              bound && bound->equalsInt(selected->second),
              "wrong literal guard at frontier "+std::to_string(f));
      apply=test->getSuccessor(0);
      symbol+="_u"+std::to_string(selected->second);
    }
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
            !callee->isVarArg() && callee->arg_size()==body->arg_size() &&
            body->arg_size()==(field ? 28u : dense ? 20u : 3u) && callee->getName()==symbol,
            "wrong step at frontier "+std::to_string(f));
    auto loadFrom=[&](unsigned arg,unsigned slot) {
      auto *value=llvm::dyn_cast<llvm::LoadInst>(body->getArgOperand(arg));
      return value && value->getParent()==apply && value->getPointerOperand()==fn->getArg(slot);
    };
    const unsigned countArg=field ? 27 : dense ? 19 : 2;
    if (checkedCount) {
      // Equal recipes share one guarded call, even at nonadjacent sites.
      require(callee->hasOneUse() && checkedCount->hasNUses(2) &&
              body->getArgOperand(countArg)==checkedCount,
              "selected body must consume the exact checked count");
      if (step->second==newton) {
        unsigned divides=0;
        for (auto &block:*callee) for (auto &op:block) {
          if (op.getOpcode()!=llvm::Instruction::FDiv) continue;
          require(op.getType()->isFloatTy() && !op.getFastMathFlags().any(),
                  "relaxed Newton division");
          ++divides;
        }
        require(divides==literals.at(f),"expected a division per unrolled Newton step");
      }
    } else {
      require(loadFrom(countArg,countSlot),"generic loop lost its dynamic count");
    }
    if (dense) {
      // Rank-three memrefs (9 arguments each), scalar only if needed, count.
      auto descriptor=[&](unsigned arg,unsigned slot) {
        return body->getArgOperand(arg)==fn->getArg(slot) && body->getArgOperand(arg+1)==fn->getArg(slot);
      };
      require(!output && descriptor(0,2) && descriptor(field ? 18 : 9,4) &&
              (field ? descriptor(9,3) : body->getArgOperand(18)==fn->getArg(7)),
              "wrong tensor recurrence ABI slots");
      if (field) {
        // All three sites share one dispatch case. The null comparison and
        // this direct load exhaust y_dims, excluding even dead shape GEPs.
        auto *count=llvm::cast<llvm::LoadInst>(body->getArgOperand(countArg));
        require(callee->hasOneUse() && fn->getArg(6)->hasNUses(2) && count->hasOneUse() &&
                count->isSimple() && count->getType()->isIntegerTy(64) && fn->getArg(7)->use_empty(),
                "field count reused as a shape, reloaded, or mixed with a scalar");
        for (unsigned arg : {0u,1u,9u,10u})
          require(!fn->getArg(arg<9 ? 2 : 3)->hasNoAliasAttr() && !callee->getArg(arg)->hasNoAliasAttr() &&
                  !body->paramHasAttr(arg,llvm::Attribute::NoAlias),"assumed disjoint field inputs");
      }
      for (unsigned axis=0;axis<3;++axis) {
        auto *dim=llvm::dyn_cast<llvm::LoadInst>(body->getArgOperand(3+axis));
        require(dim && dim->getParent()==apply && dim->isSimple() && dim->getType()->isIntegerTy(64) &&
                dim==body->getArgOperand(12+axis) &&
                (!field || dim==body->getArgOperand(21+axis)),
                "unpaired recurrence extents");
        auto *from=dim->getPointerOperand();
        if (axis==0 && from==fn->getArg(5)) continue;
        auto *gep=llvm::dyn_cast<llvm::GetElementPtrInst>(from);
        auto *index=gep && gep->getNumIndices()==1 ?
            llvm::dyn_cast<llvm::ConstantInt>(gep->getOperand(1)) : nullptr;
        require(index && index->equalsInt(axis) && gep->getSourceElementType()->isIntegerTy(64) &&
                gep->getPointerOperand()==fn->getArg(5),
                "wrong recurrence dimension source");
      }
      continue;
    }
    require(loadFrom(0,2) && body->getArgOperand(1)==fn->getArg(7) &&
            output && output->getValueOperand()==body && output->getPointerOperand()==fn->getArg(4),
            "swapped state, invariant or output slot");
  }
}

void challengeCoordinates(const fe::AuthenticatedClosedRegionEvidence &e,
                          const cg::MlirNativeRegion &standard) {
  using Opt=cg::ClosedHostOptimization;
  const auto opt=Opt::VectorizeIterate;
  std::string error;
  auto packed=cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(packed),error);
  // The schedule belongs below the identical graph and count checks.
  require(packed->structuredRegion()==standard.structuredRegion() &&
          packed->generalLeaf().structured_ir==standard.generalLeaf().structured_ir &&
          packed->generalLeaf().scheduled_ir!=standard.generalLeaf().scheduled_ir &&
          packed->identity()!=standard.identity(),"spatial schedule contaminated source or lost its binding");
  checkDispatch(packed->generalLeaf().llvm_ir,grids,true);
  require(cg::verifyMlirNativeRegionProposal(e,opt,packed->structuredRegion(),error),error);
  require(!packed->matches(e,Opt::None,error) && !standard.matches(e,opt,error) &&
          !packed->matches(e,Opt::UnrollIterate,error),"schedule identity substitution");
  require(!cg::verifyMlirNativeRegionProposal(e,opt,packed->generalLeaf().scheduled_ir,error),
          "accepted a packed private leaf as the authenticated control graph");
  require(!cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
          {},cg::ClosedCpuPolicy::GeneratedStrict,cg::TensorLifetime::Retire) &&
          error=="vectorize-iterate cannot retire temporaries",
          "coordinate vectorization admitted retirement: "+error);
}

void challengeRetirement(const fe::AuthenticatedClosedRegionEvidence &e,
                         const cg::MlirNativeRegion &standard, mlir::MLIRContext &context) {
  using Life=cg::TensorLifetime;
  const auto opt=cg::ClosedHostOptimization::None;
  auto witness=cr::buildModule(e.program(),context);
  require(bool(witness),witness.error);
  std::string error;
  auto issue=[&](Life lifetime,cg::MappedSumOrder order=cg::MappedSumOrder::Default) {
    return cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
                                      {},cg::ClosedCpuPolicy::GeneratedStrict,lifetime,order);
  };
  auto retired=issue(Life::Retire);
  require(bool(retired),error);
  // The f7 result is still the seed at f10, even though f10's result is dead.
  require(standard.tensorLifetime()==Life::Standard && retired->tensorLifetime()==Life::Retire &&
          retired->retiredHandles()=="3:1,4:3,7:6" && standard.identity()!=retired->identity() &&
          standard.mathLLVM()==retired->mathLLVM(),"wrong Newton lifetime plan or changed math");
  require(cg::verifyMlirNativeRegionProposal(e,opt,retired->structuredRegion(),error,Life::Retire),error);
  require(!cg::verifyMlirNativeRegionProposal(e,opt,retired->structuredRegion(),error) &&
          !cg::verifyMlirNativeRegionProposal(e,opt,standard.structuredRegion(),error,Life::Retire),
          "scope cleanup and retirement proposals were interchangeable");
  auto borrowed=issue(Life::Borrow);
  require(bool(borrowed),error);
  require(borrowed->borrowedReads()=="1:3,6:7" && borrowed->retiredHandles().empty() &&
          borrowed->tensorLifetime()==Life::Borrow && borrowed->mathLLVM()==standard.mathLLVM() &&
          borrowed->identity()!=standard.identity(),"wrong Newton seed loan or changed math");
  require(cg::verifyMlirNativeRegionProposal(e,opt,borrowed->structuredRegion(),error,Life::Borrow),error);
  require(!cg::verifyMlirNativeRegionProposal(e,opt,standard.structuredRegion(),error,Life::Borrow) &&
          !cg::verifyMlirNativeRegionProposal(e,opt,borrowed->structuredRegion(),error),
          "loan and owned seed proposals were interchangeable");
  for (unsigned change=0;change!=4;++change) {
    auto copy=mlir::parseSourceString<mlir::ModuleOp>(borrowed->structuredRegion(),&context);
    require(bool(copy),"parse borrowed Newton graph");
    auto control=copy->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
    llvm::SmallVector<mlir::func::CallOp> steps;
    control.walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_797_")) steps.push_back(call);
    });
    require(steps.size()==3 && steps[0].getCallee()==steps[1].getCallee() &&
            steps[0].getCallee().ends_with("_borrow_1") && !steps[2].getCallee().ends_with("_borrow_1"),
            "expected shared Newton payload with two seed adapters");
    switch (change) {
    case 0: steps[1]->setOperand(3,steps[0].getOperand(3)); break; // stale epoch
    case 1: steps[0].setCallee(steps[2].getCallee()); break; // reinterpret loan as owner
    case 2: steps[2].setCallee(steps[0].getCallee()); break; // reinterpret owner as loan
    case 3: steps[1]->setOperand(5,steps[0].getOperand(5)); break; // reuse wrong count
    }
    require(mlir::succeeded(mlir::verify(*copy)),"ill-typed loan change");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,Life::Borrow) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "frontier check missed changed seed, lifetime adapter or count: "+error);
  }
  require(!issue(Life::BorrowAndRetire) && error.find("iterate")!=std::string::npos,
          "accepted combined seed borrowing and retirement");
  require(!issue(Life::Retire,cg::MappedSumOrder::Input),"accepted alternate traversal with retirement");

  auto module=mlir::parseSourceString<mlir::ModuleOp>(retired->structuredRegion(),&context);
  require(bool(module),"parse retired Newton graph");
  require(!fe::verifyClosedRegionMatchesEvidence(e,*module,error),"retired graph replaced source witness");
  for (unsigned change=0;change!=7;++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=module->clone();
    auto control=copy->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
    require(control && control.getNumArguments()>10,"missing Newton entry parameters");
    llvm::SmallVector<mlir::func::CallOp> steps, resets, publishes;
    control.walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_797_")) steps.push_back(call);
      if (call.getCallee()=="__mdsl_native_retire_v1") resets.push_back(call);
      if (call.getCallee()=="__mdsl_native_publish_vector_v1") publishes.push_back(call);
    });
    require(steps.size()==3 && resets.size()==3 && publishes.size()==2,"wrong Newton frontier count");
    // The direct source parameters n, k and last follow session, X, Target,
    // A, B and three dimensions. Sharing a step must not share its count.
    for (unsigned i=0;i<3;++i)
      require(steps[i].getNumOperands()==7 && steps[i].getOperand(5)==control.getArgument(8+i),
              "wrong Newton count binding");
    auto follows=[](mlir::func::CallOp reset,mlir::func::CallOp checked,mlir::Value owner) {
      auto branch=mlir::dyn_cast<mlir::cf::CondBranchOp>(checked->getBlock()->getTerminator());
      return branch && &branch.getTrueDest()->front()==reset.getOperation() &&
             reset.getNumOperands()==1 && reset.getOperand(0)==owner;
    };
    auto first=resets.front();
    require(follows(first,steps[0],steps[0].getOperand(3)) &&
            follows(resets[1],publishes[0],publishes[0].getOperand(2)) &&
            follows(resets[2],steps[1],steps[1].getOperand(3)) &&
            steps[2].getOperand(3)==publishes[1].getOperand(2),
            "wrong Newton owner or retirement success edge");
    switch (change) {
    case 0: first.erase(); break;
    case 1: {
      mlir::OpBuilder b(first.getOperation());
      b.clone(*first.getOperation());
      break;
    }
    case 2: // After the f3 call but before the success/failure split.
      first->moveBefore(steps[0]->getBlock()->getTerminator()); break;
    case 3: first->moveBefore(resets[1].getOperation()); break; // delayed past publication
    case 4: first->setOperand(0,resets[1].getOperand(0)); break; // still needed by f4
    case 5: steps[2]->setOperand(3,steps[1].getOperand(3)); break; // late read used after retirement
    case 6: steps[2]->setOperand(5,steps[1].getOperand(5)); break; // k instead of last
    }
    const auto probe="Newton lifetime mutation "+std::to_string(change);
    require(mlir::succeeded(mlir::verify(*copy)),"ill-typed "+probe);
    const bool accepted=cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,Life::Retire);
    require(!accepted && error.starts_with("MLIR-native source frontier verification failed:"),
            "frontier check missed "+probe+": "+error);
    if (change==5)
      require(error.find("private tensor retirement")!=std::string::npos,
              "liveness missed the stale seed until its consumer: "+error);
  }
  require(fe::verifyClosedRegionMatchesEvidence(e,*witness.module,error),error);
}

auto admit(const std::filesystem::path &source,const std::string &producer) {
  dr::write(source,producer);
  const auto sdk=dr::Installation::pinnedBuildTreeForTesting();
  return fe::admitExperimentalRegionHost(sdk.options(source,{}),source.parent_path().string(),
      {sdk.public_header.path.string(),sdk.storage_header.path.string()},"pipeline");
}

void rejectSibling(mlir::MLIRContext &context,const ten::Recipe &step) {
  // A sibling can request time expansion under an otherwise default traversal.
  ten::Recipe sibling{ten::abi::tensorSpec(ten::abi::TensorOp::TensorIterate,
                                          ten::abi::TensorSignature(step.spec).rank)};
  sibling.steps=step.steps;
  if (sibling.steps.empty()) sibling.steps={{ten::ScalarStep::Kind::Mul,1,2}};
  sibling.unrolled=2;
  ten::Recipes mixed{{step,{3}},{sibling,{7}}};
  mlir::OwningOpRef<mlir::ModuleOp> body=mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
  std::string error;
  require(ten::seed(*body,mixed,error),error);
  auto denied=ten::lower(*body,mixed,false);
  require(!denied && denied.error.starts_with("tensor iteration with a field requires"),
          "mixed tensor invariant/unrolled recipe accepted or rejected elsewhere: "+denied.error);
  auto combined=ten::lower(*body,mixed,false,ten::OutlineSchedule::Carry);
  require(!combined && combined.error.starts_with("tensor iteration with a field requires"),
          "time expansion hidden by carry schedule: "+combined.error);
}

// Inspect the final scheduled SSA, not the issuer's recipe matcher. Each
// list maps physical operand axes to output IVs, with K numbered last.
void checkTransition(mlir::ModuleOp module,const ten::Recipe &recipe,bool stateFirst,
                     llvm::ArrayRef<unsigned> lhs,llvm::ArrayRef<unsigned> rhs) {
  using namespace mlir;
  auto fn=module.lookupSymbol<func::FuncOp>(ten::name(recipe));
  require(fn && fn.getNumArguments()==5 && llvm::hasSingleElement(fn.getBody()),
          "missing scheduled transition");
  const auto rank=lhs.size()+rhs.size()-2;
  llvm::SmallVector<scf::ForOp> loops;
  llvm::SmallVector<memref::LoadOp> loads;
  llvm::SmallVector<memref::StoreOp> stores;
  fn.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto loop=dyn_cast<scf::ForOp>(op)) loops.push_back(loop);
    else if (auto load=dyn_cast<memref::LoadOp>(op)) loads.push_back(load);
    else if (auto store=dyn_cast<memref::StoreOp>(op)) stores.push_back(store);
    else require(isa<func::FuncOp,func::ReturnOp,scf::YieldOp,memref::DimOp,arith::ConstantOp,
                     arith::SelectOp,arith::AndIOp,arith::CmpIOp,arith::MulFOp,arith::AddFOp>(op),
                 "unexpected helper, fill or other operation in transition");
  });
  require(loops.size()==rank+2 && loads.size()==2 && stores.size()==1,
          "expected only time, output and K loops with two reads and one final write");
  auto time=loops.front(), fold=loops.back();
  auto init=time.getInitArgs();
  require(init.size()==3 && init[0]==fn.getArgument(0) && time.getUpperBound()==fn.getArgument(4) &&
          time->getBlock()==&fn.front() && time.getInductionVar().use_empty(),
          "wrong time loop or seed");
  auto first=init[1].getDefiningOp<arith::SelectOp>(), second=init[2].getDefiningOp<arith::SelectOp>();
  require(first && second && first.getCondition()==second.getCondition() &&
          first.getTrueValue()==fn.getArgument(2) && first.getFalseValue()==fn.getArgument(3) &&
          second.getTrueValue()==fn.getArgument(3) && second.getFalseValue()==fn.getArgument(2),
          "wrong output/scratch selection");
  auto odd=first.getCondition().getDefiningOp<arith::CmpIOp>();
  require(odd && odd.getPredicate()==arith::CmpIPredicate::ne && matchPattern(odd.getRhs(),m_Zero()),
          "wrong parity test");
  auto bit=odd.getLhs().getDefiningOp<arith::AndIOp>();
  require(bit && bit.getLhs()==fn.getArgument(4) && matchPattern(bit.getRhs(),m_One()),
          "expected count & 1");
  auto args=time.getRegionIterArgs();
  auto *rotate=time.getBody()->getTerminator();
  require(rotate->getOperand(0)==args[1] && rotate->getOperand(1)==args[2] &&
          rotate->getOperand(2)==args[1],"wrong whole-state rotation");

  Value matrix=fn.getArgument(1), state=args[0];
  Value left=stateFirst ? state : matrix, right=stateFirst ? matrix : state;
  llvm::SmallVector<Value> coords;
  for (auto [i,loop]:llvm::enumerate(loops)) {
    require(matchPattern(loop.getLowerBound(),m_Zero()) && matchPattern(loop.getStep(),m_One()),
            "expected ascending unit traversal from zero");
    if (!i) continue;
    auto dim=loop.getUpperBound().getDefiningOp<memref::DimOp>();
    // K is shared: its actual loop bound comes from the left operand.
    const bool fromLeft=llvm::is_contained(lhs,i-1);
    auto axes=fromLeft ? lhs : rhs;
    require(loop->getBlock()==loops[i-1].getBody() && loop.getNumRegionIterArgs()==unsigned(loop==fold) &&
            dim && dim.getSource()==(fromLeft ? left : right) &&
            dim.getConstantIndex()==llvm::find(axes,i-1)-axes.begin(),"wrong transition bound or carry");
    coords.push_back(loop.getInductionVar());
  }
  auto loadAt=[&](memref::LoadOp load,Value source,llvm::ArrayRef<unsigned> axes) {
    require(load->getBlock()==fold.getBody() && load.getMemRef()==source &&
            load.getIndices().size()==axes.size(),"wrong transition input");
    for (auto [index,axis]:llvm::zip(load.getIndices(),axes))
      require(index==coords[axis],"wrong transition input axis");
  };
  loadAt(loads[0],left,lhs);
  loadAt(loads[1],right,rhs);
  auto seed=fold.getInitArgs()[0].getDefiningOp<arith::ConstantFloatOp>();
  auto sum=fold.getBody()->getTerminator()->getOperand(0).getDefiningOp<arith::AddFOp>();
  require(seed && seed.getResult().getType().isF32() && seed.value().isPosZero() &&
          sum && sum.getFastmath()==arith::FastMathFlags::none && sum.getLhs()==fold.getRegionIterArgs()[0],
          "expected a strict f32 sum from positive zero");
  auto mul=sum.getRhs().getDefiningOp<arith::MulFOp>();
  require(mul && llvm::range_size(fold.getBody()->without_terminator())==4 &&
          mul.getFastmath()==arith::FastMathFlags::none &&
          mul.getLhs()==loads[0].getResult() && mul.getRhs()==loads[1].getResult(),
          "wrong strict product or operand order");
  coords.pop_back();
  auto store=stores.front();
  require(fold->getNextNode()==store.getOperation() && store.getValue()==fold.getResult(0) &&
          store.getMemRef()==args[1] && llvm::equal(store.getIndices(),coords),
          "expected a single store of the K result to the current destination");
}

void challengeComposition(mlir::MLIRContext &context) {
  using T=ten::abi::TensorOp;
  using Opt=cg::ClosedHostOptimization;
  dr::Staging stage(std::filesystem::temp_directory_path());
  // Two nonadjacent uses of one transition span publication and an
  // independent ordinary contraction of exactly the same shape.
  auto admission=admit(stage.path/"composition.mdsl",R"cpp(
#include <matcore/region.h>
namespace m = matcore::mdsl;
using Cube = m::tensor_value<float,3>;
using Line = m::tensor_value<float,1>;
static Cube project(Cube s, m::Value a) noexcept {
  return m::contract<2,1>(s,a,m::Numerics::strict_f32);
}
static Line apply(Line s, m::Value a) noexcept {
  return m::contract<1,0>(a,s,m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(m::tensor_view<float,3> X, m::tensor_view<float,2> A,
                                  m::Shape n) noexcept {
  auto x = m::read(X,3,4,2);
  auto a = m::read(A,2,2);
  auto y = m::iterate(n,x,project,a);
  m::publish(y,X);
  m::observe(X);
  auto z = m::contract<2,1>(y,a,m::Numerics::strict_f32);
  auto rows = m::sum_axis<1>(z,m::Numerics::strict_f32);
  auto v = m::sum_axis<0>(rows,m::Numerics::strict_f32);
  auto line = m::iterate(1,v,apply,a);
  auto unused = m::iterate(0,z,project,a);
  return m::complete();
}
)cpp");
  require(bool(admission),admission.error);
  std::string error;
  auto carry=cg::MlirNativeRegion::issue(*admission.evidence,Opt::CarryReductions,false,error);
  require(bool(carry),error);
  require(carry->carriedReductions()=="3,6,7,8,9,10","wrong shared or ordinary reduction frontiers");
  auto body=mlir::parseSourceString<mlir::ModuleOp>(carry->generalLeaf().scheduled_ir,&context);
  require(body && llvm::range_size(body->getOps<mlir::func::FuncOp>())==5,
          "lost or extra transition or ordinary reduction body");
  checkTransition(*body,{ten::abi::tensorSpec(T::ContractIterate,3,2,1,1)},true,{0,1,3},{2,3});
  checkTransition(*body,{ten::abi::tensorSpec(T::ContractIterate,1,2,0,1)},false,{0,1},{1});
  auto ordinary=[&](std::uint64_t spec,llvm::ArrayRef<unsigned> lhs,llvm::ArrayRef<unsigned> rhs) {
    auto fn=body->lookupSymbol<mlir::func::FuncOp>(ten::name({spec}));
    require(bool(fn),"missing ordinary sibling");
    require(cpu::verifyCarriedReduction(fn,lhs,rhs,error),error);
  };
  ordinary(ten::abi::tensorSpec(T::Contract,3,2,2,1),{0,1,3},{2,3});
  ordinary(ten::abi::tensorSpec(T::SumAxis,3,0,1),{0,2,1},{});
  ordinary(ten::abi::tensorSpec(T::SumAxis,2,0,0),{1,0},{});
}

void rejectMixedIterations() {
  using Opt=cg::ClosedHostOptimization;
  // A valid transition before AND after the incompatible step rules out
  // checking only the first/last iteration or only the eligible subset.
  for (const char *operands : {"y,point,x","y,point,c","c,point,c"}) {
    dr::Staging stage(std::filesystem::temp_directory_path());
    std::string producer=R"cpp(
#include <matcore/region.h>
namespace m = matcore::mdsl;
static m::Value advance(m::Value s, m::Value a) noexcept {
  return m::contract<1,0>(s,a,m::Numerics::strict_f32);
}
static float point(float s, float x) noexcept {
  return m::sub(s,x,m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(m::tensor_view<float,2> X, float c) noexcept {
  auto x = m::read(X,2,2);
  auto y = m::iterate(1,x,advance,x);
  auto other = m::iterate(0,)cpp";
    producer+=operands;
    producer+=R"cpp();
  auto z = m::iterate(2,y,advance,x);
  return m::complete();
}
)cpp";
    auto admission=admit(stage.path/"mixed.mdsl",producer);
    require(bool(admission),admission.error);
    const auto &e=*admission.evidence;
    std::string error;
    auto base=cg::MlirNativeRegion::issue(e,Opt::None,false,error);
    require(bool(base),error);
    require(!cg::verifyMlirNativeRegionProposal(e,Opt::CarryReductions,base->structuredRegion(),error) &&
            error.starts_with("iterate currently requires"),
            "carry admitted a mixed iteration or rejected outside the schedule gate: "+error);
    require(!cg::verifyMlirNativeRegionProposal(e,Opt::StreamColumns,base->structuredRegion(),error) &&
            error.starts_with("stream-columns requires whole-state"),
            "streamed a pointwise sibling or rejected outside the schedule gate: "+error);
  }
}

void challengeSlices(mlir::MLIRContext &context) {
  using Opt=cg::ClosedHostOptimization;
  using Schedule=ten::OutlineSchedule;
  using T=ten::abi::TensorOp;
  using Life=cg::TensorLifetime;
  constexpr auto opt=Opt::SliceIterate;
  static_assert(static_cast<unsigned>(T::SlicedContractIterate)==31);
  dr::Staging stage(std::filesystem::temp_directory_path());
  auto admission=admit(stage.path/"slices.mdsl",R"cpp(
#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Value;
static Value post(Value s, Value a) noexcept {
  return m::contract<1,0>(s,a,m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(m::Storage X, m::Shape n) noexcept {
  auto x = m::read(X,2,2);
  auto y = m::iterate(n,x,post,x);
  auto unused = m::iterate(0,y,post,x);
  m::publish(y,X);
  return m::complete();
}
)cpp");
  require(bool(admission),admission.error);
  const auto &e=*admission.evidence;
  std::string error;
  auto issued=cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(issued),error);
  auto control=cg::MlirNativeRegion::issue(e,Opt::CarryReductions,false,error);
  require(bool(control),error);
  const auto &proposal=issued->structuredRegion();
  require(cg::verifyMlirNativeRegionProposal(e,opt,proposal,error),error);
  require(issued->identity()!=control->identity() && issued->mathLLVM()!=control->mathLLVM() &&
          issued->controlLLVM()!=control->controlLLVM() && issued->carriedReductions().empty() &&
          !issued->matches(e,Opt::CarryReductions,error) && !control->matches(e,opt,error) &&
          !cg::verifyMlirNativeRegionProposal(e,opt,control->structuredRegion(),error) &&
          !cg::verifyMlirNativeRegionProposal(e,Opt::CarryReductions,proposal,error),
          "full-state vs row scratch binding collision");
  for (auto mode:{Life::Borrow,Life::Retire,Life::BorrowAndRetire})
    require(!cg::verifyMlirNativeRegionProposal(e,opt,proposal,error,mode) && !error.empty(),
            "row-local traversal accepted a lifetime override");
  require(!cg::verifyMlirNativeRegionProposal(e,opt,proposal,error,Life::Standard,
                                              cg::MappedSumOrder::Input),
          "row-local traversal accepted an alternate schedule");

  const ten::Recipe shortRow{ten::abi::tensorSpec(T::SlicedContractIterate,2,2,1,0)};
  const ten::Recipe full{ten::abi::tensorSpec(T::ContractIterate,2,2,1,0)};
  require(!ten::loanableInputs(shortRow) && ten::shim(shortRow,1).empty(),
          "sliced private shim accepted a loan");
  auto sealed=mlir::parseSourceString<mlir::ModuleOp>(issued->generalLeaf().structured_ir,&context);
  require(bool(sealed),"cannot parse right contraction");
  for (auto schedule:{Schedule::Default,Schedule::Carry,Schedule::StreamColumns,
                      Schedule::VectorizeIterate,Schedule::Input}) {
    auto denied=ten::lower(*sealed,{{shortRow,{2,3}}},false,schedule);
    require(!denied && denied.error.starts_with(schedule==Schedule::VectorizeIterate || schedule==Schedule::Input ?
            "tensor iteration with a field" : "whole-state iteration schedule"),
            "short spare used by full-state schedule or wrong rejection: "+denied.error);
  }
  for (bool mixed:{false,true}) {
    ten::Recipes recipes{{full,{2}}};
    if (mixed) recipes[shortRow]={3};
    mlir::OwningOpRef<mlir::ModuleOp> body=mlir::ModuleOp::create(sealed->getLoc());
    require(ten::seed(*body,recipes,error),error);
    auto denied=ten::lower(*body,recipes,false,Schedule::SliceIterate);
    require(!denied && denied.error.starts_with("whole-state iteration schedule"),
            "partial slice or spare mismatch: "+denied.error);
  }
  auto paired=ten::lower(*sealed,{{shortRow,{2,3}}},false,Schedule::SliceIterate);
  require(paired && paired.scheduled_ir==issued->generalLeaf().scheduled_ir,
          "could not reproduce the issued row-local traversal: "+paired.error);
}

void challengeStream(mlir::MLIRContext &context) {
  using Opt=cg::ClosedHostOptimization;
  using Life=cg::TensorLifetime;
  using T=ten::abi::TensorOp;
  constexpr auto opt=Opt::StreamColumns;
  dr::Staging stage(std::filesystem::temp_directory_path());
  // A vector * matrix update has no free lhs axis. Reversing it
  // contracts away the entire RHS, even though the ABI still passes
  // the matrix second. The ordinary contraction keeps two RHS axes.
  const std::string source=R"cpp(
#include <matcore/region.h>
namespace m = matcore::mdsl;
using Line = m::tensor_value<float,1>;
static Line advance(Line s, m::Value a) noexcept {
  return m::contract<0,0>(s,a,m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(m::tensor_view<float,1> X, m::tensor_view<float,2> A,
                                  m::tensor_view<float,3> B, m::Shape n) noexcept {
  auto x = m::read(X,2);
  auto a = m::read(A,2,2);
  auto b = m::read(B,3,2,2);
  auto y = m::iterate(n,x,advance,a);
  m::publish(y,X);
  m::observe(X);
  auto z = m::contract<0,1>(y,b,m::Numerics::strict_f32);
  auto v = m::sum_axis<0>(z,m::Numerics::strict_f32);
  auto unused = m::iterate(0,v,advance,a);
  return m::complete();
}
)cpp";
  auto admission=admit(stage.path/"stream.mdsl",source);
  require(bool(admission),admission.error);
  const auto &e=*admission.evidence;
  std::string error;
  auto plan=cg::deriveClosedHostPlan(e,opt);
  require(bool(plan),plan.error);
  cg::TensorFrontiers expected;
  expected.streamed={4,7,9};
  require(plan.plan->tensorFrontiers()==expected && cg::verifyClosedHostPlan(e,*plan.plan,error),
          "wrong streamed contraction sites: "+error);
  auto base=cg::MlirNativeRegion::issue(e,Opt::None,false,error);
  require(bool(base),error);
  auto issued=cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(issued),error);
  const auto &proposal=issued->structuredRegion();
  const auto &leaf=issued->generalLeaf();
  require(proposal==base->structuredRegion() && issued->controlLLVM()==base->controlLLVM() &&
          leaf.semantic_ir==base->generalLeaf().semantic_ir && leaf.structured_ir==base->generalLeaf().structured_ir &&
          leaf.scheduled_ir!=base->generalLeaf().scheduled_ir && issued->mathLLVM()!=base->mathLLVM() &&
          issued->identity()!=base->identity() && issued->carriedReductions().empty(),
          "streaming changed the signature or control graph, or failed to change the math schedule");
  require(cg::verifyMlirNativeRegionProposal(e,opt,proposal,error) && issued->matches(e,opt,error),error);
  require(!issued->matches(e,Opt::None,error) && !base->matches(e,opt,error) &&
          !issued->matches(e,Opt::CarryReductions,error) &&
          !cg::verifyMlirNativeRegionProposal(e,opt,leaf.scheduled_ir,error),
          "accepted a stale schedule or the streamed outline as source authority");
  for (auto mode : {Life::Borrow,Life::Retire,Life::BorrowAndRetire})
    require(!cg::verifyMlirNativeRegionProposal(e,opt,proposal,error,mode) && !error.empty(),
            "streaming admitted a lifetime override");
  require(!cg::verifyMlirNativeRegionProposal(e,opt,proposal,error,Life::Standard,cg::MappedSumOrder::Input),
          "streaming admitted a second traversal");

  const ten::Recipe step{ten::abi::tensorSpec(T::ContractIterate,1,2,1,0)};
  const ten::Recipe dot{ten::abi::tensorSpec(T::Contract,1,3,0,1)};
  const ten::Recipe sum{ten::abi::tensorSpec(T::SumAxis,2,0,0)};
  const ten::Recipes recipes{{step,{4,9}},{dot,{7}},{sum,{8}}};
  auto graph=mlir::parseSourceString<mlir::ModuleOp>(proposal,&context);
  auto outline=mlir::parseSourceString<mlir::ModuleOp>(leaf.structured_ir,&context);
  require(graph && outline,"parse streamed graph and transported outline");
  auto direct=ten::lower(*outline,recipes,false,ten::OutlineSchedule::StreamColumns);
  require(direct && direct.scheduled_ir==leaf.scheduled_ir && direct.semantic_ir==leaf.semantic_ir,
          "streamed replay lost the ordinary, shared or unselected sibling: "+direct.error);
  for (bool stale : {false,true}) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
    llvm::SmallVector<mlir::func::CallOp> calls;
    copy->walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) calls.push_back(call);
    });
    require(calls.size()==4 && calls[0].getCallee()==ten::checked(step) &&
            calls[1].getCallee()==ten::checked(dot) && calls[2].getCallee()==ten::checked(sum) &&
            calls[3].getCallee()==ten::checked(step),"wrong streamed source calls");
    // Use the old seed at the contraction or the dynamic count at the dead step.
    if (stale) calls[1]->setOperand(3,calls[0].getOperand(3));
    else calls[3]->setOperand(5,calls[0].getOperand(5));
    require(mlir::succeeded(mlir::verify(*copy)),"ill-typed streamed call change");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "streaming missed a changed operand or dead-site count: "+error);
  }

  // Keep the same valid result shapes while moving K onto the last
  // physical RHS axis. Neither layer may stream just the eligible sites.
  auto rejectPartial=[&](const std::string &before,const std::string &after,
                         const ten::Recipe &original,std::uint64_t replacement) {
    auto modified=source;
    modified.replace(modified.find(before),before.size(),after);
    auto sibling=admit(stage.path/"partial.mdsl",modified);
    require(bool(sibling),sibling.error);
    auto denied=cg::deriveClosedHostPlan(*sibling.evidence,opt);
    require(!denied && denied.error.starts_with("stream-columns requires a free final RHS axis"),
            "accepted a partial plan or failed before the axis gate: "+denied.error);
    auto mixed=recipes;
    mixed[{replacement}]=mixed.at(original);
    mixed.erase(original);
    mlir::OwningOpRef<mlir::ModuleOp> body=mlir::ModuleOp::create(graph->getLoc());
    require(ten::seed(*body,mixed,error),error);
    auto result=ten::lower(*body,mixed,false,ten::OutlineSchedule::StreamColumns);
    require(!result && result.error.find("free final RHS axis")!=std::string::npos,
            "accepted a partial outline or failed before the axis gate: "+result.error);
  };
  rejectPartial("<0,1>(y,b","<0,2>(y,b",dot,ten::abi::tensorSpec(T::Contract,1,3,0,2));
  rejectPartial("<0,0>(s,a","<0,1>(s,a",step,ten::abi::tensorSpec(T::ContractIterate,1,2,1,1));
  rejectPartial("<0,0>(s,a","<1,0>(a,s",step,ten::abi::tensorSpec(T::ContractIterate,1,2,0,1));

  // A reduction with a free last dimension alone is not a contraction.
  const ten::Recipes noProduct{{sum,{8}}};
  mlir::OwningOpRef<mlir::ModuleOp> body=mlir::ModuleOp::create(graph->getLoc());
  require(ten::seed(*body,noProduct,error),error);
  auto denied=ten::lower(*body,noProduct,false,ten::OutlineSchedule::StreamColumns);
  require(!denied && denied.error.find("streamed contraction")!=std::string::npos,
          "accepted a vacuous stream schedule or failed before the schedule gate: "+denied.error);
}

void challengeContract() {
  // All operands have the same shape and all three bodies have the same ABI.
  dr::Staging stage(std::filesystem::temp_directory_path());
  auto admission=admit(stage.path/"coupled.mdsl",R"cpp(
#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Value;
static Value preT(Value s, Value a) noexcept {
  return m::contract<0,0>(a,s,m::Numerics::strict_f32);
}
static Value pre(Value s, Value a) noexcept {
  return m::contract<1,0>(a,s,m::Numerics::strict_f32);
}
static Value post(Value s, Value a) noexcept {
  return m::contract<1,0>(s,a,m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(m::Storage X, m::Storage A, m::Shape n) noexcept {
  auto x = m::read(X,2,2);
  auto a = m::read(A,2,2);
  auto y = m::iterate(n,x,preT,a);
  auto z = m::iterate(2,y,pre,a);
  auto unused = m::iterate(0,z,post,a);
  return m::complete();
}
)cpp");
  require(bool(admission),admission.error);
  const auto &e=*admission.evidence;
  using Opt=cg::ClosedHostOptimization;
  std::string error;
  auto native=cg::MlirNativeRegion::issue(e,Opt::None,false,error);
  require(bool(native),error);
  const auto &proposal=native->structuredRegion();
  require(cg::verifyMlirNativeRegionProposal(e,Opt::None,proposal,error),error);
  const auto optCarry=Opt::CarryReductions;
  auto carry=cg::MlirNativeRegion::issue(e,optCarry,false,error);
  require(bool(carry),error);
  const auto &scheduled=carry->generalLeaf();
  require(carry->structuredRegion()==proposal && carry->controlLLVM()==native->controlLLVM() &&
          scheduled.structured_ir==native->generalLeaf().structured_ir &&
          scheduled.bufferized_ir==native->generalLeaf().bufferized_ir &&
          scheduled.scheduled_ir!=native->generalLeaf().scheduled_ir &&
          carry->mathLLVM()!=native->mathLLVM() && carry->identity()!=native->identity() &&
          carry->tensorLifetime()==cg::TensorLifetime::Standard && carry->mappedInputSites().empty() &&
          native->carriedReductions().empty() && carry->carriedReductions()=="3,4,5",
          "carry changed control, lost a frontier or failed to change the issued math");
  require(cg::verifyMlirNativeRegionProposal(e,optCarry,proposal,error),error);
  require(!native->matches(e,optCarry,error) && !carry->matches(e,Opt::None,error) &&
          !cg::verifyMlirNativeRegionProposal(e,optCarry,scheduled.scheduled_ir,error),
          "accepted stale schedule or private loops as the source graph");
  using Life=cg::TensorLifetime;
  for (auto mode : {Life::Borrow,Life::Retire,Life::BorrowAndRetire})
    require(!cg::verifyMlirNativeRegionProposal(e,optCarry,proposal,error,mode) && !error.empty(),
            "whole-state carry admitted a non-default lifetime");
  require(!cg::verifyMlirNativeRegionProposal(e,optCarry,proposal,error,Life::Standard,
                                             cg::MappedSumOrder::Input) && !error.empty(),
          "whole-state carry admitted alternate traversal");
  for (auto opt : {Opt::UnrollIterate,Opt::VectorizeIterate})
    require(!cg::verifyMlirNativeRegionProposal(e,opt,proposal,error) &&
            error.starts_with("iterate with a tensor invariant requires"),
            "wrong schedule gate for whole-state iteration: "+error);
  require(!cg::verifyMlirNativeRegionProposal(e,Opt::ProjectBroadcast,proposal,error) &&
          error.starts_with("iterate currently requires"),"whole-state projection gate: "+error);
  for (auto mode : {cg::TensorLifetime::Borrow,cg::TensorLifetime::Retire})
    require(!cg::verifyMlirNativeRegionProposal(e,Opt::None,proposal,error,mode) &&
            error.starts_with("iterate with a tensor invariant requires"),
            "wrong lifetime gate for whole-state iteration: "+error);

  mlir::MLIRContext context;
  auto dialects=cpu::RegionStrictOutlineV1::seed(context);
  require(bool(dialects.structured),dialects.error);
  context.loadDialect<mlir::cf::ControlFlowDialect,mlir::LLVM::LLVMDialect,mlir::scf::SCFDialect,
                      mlir::memref::MemRefDialect>();
  auto graph=mlir::parseSourceString<mlir::ModuleOp>(proposal,&context);
  auto leaf=mlir::parseSourceString<mlir::ModuleOp>(native->generalLeaf().structured_ir,&context);
  require(graph && leaf,"parse issued whole-state recurrence");
  using T=ten::abi::TensorOp;
  static_assert(static_cast<unsigned>(T::ContractIterate)==30);
  const ten::Recipe preT{ten::abi::tensorSpec(T::ContractIterate,2,2,0,0)};
  const ten::Recipe pre{ten::abi::tensorSpec(T::ContractIterate,2,2,0,1)};
  const ten::Recipe post{ten::abi::tensorSpec(T::ContractIterate,2,2,1,0)};
  const ten::Recipes recipes{{preT,{3}},{pre,{4}},{post,{5}}};
  auto body=mlir::parseSourceString<mlir::ModuleOp>(scheduled.scheduled_ir,&context);
  require(body && llvm::range_size(body->getOps<mlir::func::FuncOp>())==recipes.size(),
          "missing whole-state function or surviving helper");
  checkTransition(*body,preT,false,{2,0},{2,1});
  checkTransition(*body,pre,false,{0,2},{2,1});
  checkTransition(*body,post,true,{0,2},{2,1});
  challengeComposition(context);
  challengeSlices(context);
  challengeStream(context);
  require(cg::verifyMlirNativeRegionProposal(e,Opt::StreamColumns,proposal,error),error);
  require(!cg::verifyMlirNativeRegionProposal(e,Opt::SliceIterate,proposal,error) &&
          error.starts_with("slice-iterate requires every step"),
          "partial row schedule accepted an opposite-direction sibling: "+error);
  for (unsigned change=0; change<4; ++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
    llvm::SmallVector<mlir::func::CallOp> calls;
    copy->walk([&](mlir::func::CallOp c) {
      if (c.getCallee().starts_with("__mdsl_native_checked_tensor_")) calls.push_back(c);
    });
    require(calls.size()==3 && calls[0].getCallee()==ten::checked(preT) &&
            calls[1].getCallee()==ten::checked(pre) && calls[2].getCallee()==ten::checked(post),
            "wrong contraction axis or matrix side at source");
    auto call=calls[2];
    if (change<2) {
      // Replace both references coherently, changing only axis or side.
      auto other=calls[change+1];
      auto ref=calls[0].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      auto alt=other.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      require(ref && alt && ref.getValue()!=alt.getValue(),"missing distinct contraction references");
      ref.setValueAttr(alt.getValueAttr());
      calls[0].setCalleeAttr(other.getCalleeAttr());
    } else if (change==2) {
      auto state=call.getOperand(3);
      call->setOperand(3,call.getOperand(4));
      call->setOperand(4,state);
    } else call->setOperand(5,calls[0].getOperand(5));
    require(mlir::succeeded(mlir::verify(*copy)),"ill-typed whole-state call change");
    for (auto opt : {Opt::None,optCarry,Opt::StreamColumns})
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "whole-state substitution missed at source frontier: "+error);
  }

  // Mutate the same body in both the proposal and the transported outline.
  auto mutate=[&](mlir::ModuleOp module,unsigned change) {
    auto fn=module.lookupSymbol<mlir::func::FuncOp>(ten::name(preT));
    require(fn && fn.getNumArguments()==5,"missing two-destination body");
    mlir::scf::ForOp loop;
    mlir::linalg::GenericOp product;
    fn.walk([&](mlir::scf::ForOp op){ loop=op; });
    fn.walk([&](mlir::linalg::GenericOp op){ product=op; });
    require(loop && product && loop.getNumRegionIterArgs()==3 &&
            loop.getInitArgs()[0]==fn.getArgument(0) && loop.getUpperBound()==fn.getArgument(4),
            "wrong whole-state initial value or trip count");
    auto args=loop.getRegionIterArgs();
    auto *yield=loop.getBody()->getTerminator();
    require(yield->getOperand(0)==args[1] && yield->getOperand(1)==args[2] &&
            yield->getOperand(2)==args[1] && product->getOperand(0)==fn.getArgument(1) &&
            product->getOperand(1)==args[0] && product->getOperand(2)==args[1],
            "wrong matrix, previous state or destination rotation");
    mlir::OpBuilder b(&context);
    auto i=b.getAffineDimExpr(0), j=b.getAffineDimExpr(1), k=b.getAffineDimExpr(2);
    auto maps=product.getIndexingMapsArray();
    require(maps.size()==3 && maps[0]==mlir::AffineMap::get(3,0,{k,i},&context) &&
            maps[1]==mlir::AffineMap::get(3,0,{k,j},&context) &&
            maps[2]==mlir::AffineMap::get(3,0,{i,j},&context),"expected A[k,i] * state[k,j]");
    switch (change) {
    case 0: loop.getUpperBoundMutable().set(loop.getStep()); break;
    case 1: yield->setOperand(0,args[0]); break; // keep the old state
    case 2: yield->setOperand(1,args[1]); break; // overwrite the next input
    case 3: product->setOperand(1,fn.getArgument(0)); break; // always use the seed
    case 4:
      maps[0]=mlir::AffineMap::get(3,0,{i,k},&context);
      product.setIndexingMapsAttr(b.getAffineMapArrayAttr(maps));
      break;
    case 5: { // Recycle an old destination without reinitializing the sum.
      auto *fill=product->getPrevNode();
      require(fill && mlir::isa<mlir::linalg::FillOp>(fill),"missing per-step fill");
      fill->erase();
      break;
    }
    case 6: { // Swap the destinations without changing the rotation.
      auto init=loop.getInitArgs();
      loop.getInitArgsMutable().assign(mlir::ValueRange{init[0],init[2],init[1]});
      break;
    }
    case 7: {
      auto fill=mlir::dyn_cast<mlir::linalg::FillOp>(product->getPrevNode());
      require(bool(fill),"missing transition initialization");
      auto seed=fill->getOperand(0).getDefiningOp<mlir::arith::ConstantFloatOp>();
      require(seed && seed.value().isPosZero(),"wrong transition sum seed");
      seed->setAttr("value",b.getF32FloatAttr(-0.0f));
      break;
    }
    case 8: {
      mlir::arith::MulFOp mul;
      product.walk([&](mlir::arith::MulFOp op){mul=op;});
      require(bool(mul),"missing transition multiply");
      mul.setFastmath(mlir::arith::FastMathFlags::contract);
      break;
    }
    }
    require(mlir::succeeded(mlir::verify(module)),"ill-typed whole-state loop change");
  };
  using Schedule=ten::OutlineSchedule;
  mlir::OwningOpRef<mlir::ModuleOp> replay=leaf->clone();
  auto direct=ten::lower(*replay,recipes,false,Schedule::Carry);
  require(direct && direct.scheduled_ir==scheduled.scheduled_ir,
          "transported transition replay did not reproduce the issued schedule: "+direct.error);
  for (unsigned change=0; change<9; ++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone(), outline=leaf->clone();
    mutate(*copy,change);
    mutate(*outline,change);
    for (auto opt : {Opt::None,optCarry,Opt::StreamColumns})
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("proposal differs from source-bound"),"changed loop in proposal: "+error);
    for (auto schedule : {Schedule::Default,Schedule::Carry,Schedule::StreamColumns}) {
      auto denied=ten::lower(*outline,recipes,false,schedule);
      require(!denied && denied.error=="source tensor body differs from the strict indexing contract",
              "changed loop reached lowering: "+denied.error);
    }
  }

  for (auto schedule : {Schedule::VectorizeIterate,Schedule::Input}) {
    auto denied=ten::lower(*leaf,recipes,false,schedule);
    require(!denied && denied.error.starts_with("tensor iteration with a field requires"),
            "whole-state schedule accepted or rejected elsewhere: "+denied.error);
  }
  rejectSibling(context,preT);
  // These individual recipes seed correctly. They must not ride along
  // with a qualified body across the independent outline boundary.
  for (auto spec : {ten::abi::tensorSpec(T::TensorIterate,2,2),ten::abi::tensorSpec(T::TensorIterate,2),
                    ten::abi::tensorSpec(T::ScalarIterate,0),ten::abi::tensorSpec(T::Add,2,1,0,128)}) {
    ten::Recipe other{spec};
    if (!ten::abi::TensorSignature(spec).projected())
      other.steps={{ten::ScalarStep::Kind::Mul,1,2}};
    ten::Recipes mixed{{preT,{3}},{other,{4}}};
    mlir::OwningOpRef<mlir::ModuleOp> outline=mlir::ModuleOp::create(graph->getLoc());
    require(ten::seed(*outline,mixed,error),error);
    for (auto schedule : {Schedule::Carry,Schedule::StreamColumns}) {
      auto denied=ten::lower(*outline,mixed,false,schedule);
      require(!denied && !denied.error.empty() &&
              denied.error!="source tensor body differs from the strict indexing contract",
              "invalid private mixture admitted or failed before schedule check: "+denied.error);
    }
  }
  require(!ten::loanableInputs(preT) && ten::shim(preT,1).empty() && ten::shim(preT,2).empty(),
          "whole-state step admitted a borrowed seed or matrix");
  for (unsigned change=0; change<6; ++change) {
    auto forged=preT;
    if (change==0) forged.spec|=std::uint64_t{1}<<40;
    if (change==1) forged.dst=ten::Destination::LastLhs;
    if (change==2) forged.steps={{ten::ScalarStep::Kind::Mul,1,2}};
    if (change==3) forged.unrolled=2;
    if (change==4) forged.projectedLhs=true;
    if (change==5) forged.prefix={T::Add};
    mlir::OwningOpRef<mlir::ModuleOp> invalid=mlir::ModuleOp::create(graph->getLoc());
    require(!ten::seed(*invalid,{{forged,{3}}},error),"accepted forged whole-state signature or role");
    auto denied=ten::lower(*leaf,{{forged,{3}},{pre,{4}},{post,{5}}},false,Schedule::Carry);
    require(!denied && denied.error=="source tensor body differs from the strict indexing contract",
            "carry accepted a malformed transition recipe");
  }
}

enum class Arithmetic { Product, Division, Dense, LiteralDense, Field };
void challenge(const std::filesystem::path &fixture, Arithmetic arithmetic) {
  const bool division=arithmetic==Arithmetic::Division;
  const bool literalDense=arithmetic==Arithmetic::LiteralDense;
  const bool field=arithmetic==Arithmetic::Field;
  const bool dense=arithmetic==Arithmetic::Dense || literalDense || field;
  const auto &expected=field ? fields : dense ? grids : division ? divisions : products;
  dr::Staging stage(std::filesystem::temp_directory_path());
  const auto source=stage.path/"recurrences.mdsl";
  std::ifstream input(fixture);
  const std::string contents((std::istreambuf_iterator<char>(input)),{});
  const auto mark=contents.find("// APPEND_ORACLE");
  require(mark!=std::string::npos,"expected complete source fixture");
  auto producer=contents.substr(0,mark);
  if (field) {
    // Preserve all three Newton sites, including the unused final result.
    const std::string param="Cell Target", read="m::read(Target)";
    auto p=producer.find(param), r=producer.find(read);
    require(p<r && r!=std::string::npos,"missing Newton target");
    producer.replace(r,read.size(),"m::read(Target, d0, d1, d2)");
    producer.replace(p,param.size(),"Grid Target");
  }
  if (literalDense) {
    // The published first and unused last Newton results share a recipe.
    // The middle site still takes k from the caller.
    for (std::string needle : {"m::iterate(n,", "m::iterate(last,"}) {
      auto pos=producer.find(needle);
      require(pos!=std::string::npos,"missing Newton count in fixture");
      producer.replace(pos,needle.size(),"m::iterate(3,");
    }
  }
  auto admission=admit(source,producer);
  require(bool(admission),admission.error);
  const auto &e=*admission.evidence;
  std::string error;
  const auto opt=literalDense ? cg::ClosedHostOptimization::UnrollIterate :
                                cg::ClosedHostOptimization::None;
  auto native=cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(native),error);
  if (literalDense) {
    require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
    checkDispatch(native->generalLeaf().llvm_ir,grids,true,{{3,3},{10,3}});
    require(!cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
            {},cg::ClosedCpuPolicy::GeneratedStrict,cg::TensorLifetime::Retire) &&
            error=="unroll-iterate cannot retire temporaries",
            "literal specialization did not veto retirement: "+error);
    return;
  }
  checkDispatch(native->generalLeaf().llvm_ir,expected,dense);
  ten::Recipe step{dense ? ten::abi::tensorSpec(ten::abi::TensorOp::TensorIterate,3,field ? 3 : 0)
                         : ten::abi::tensorSpec(ten::abi::TensorOp::ScalarIterate,0)};
  using K=ten::ScalarStep::Kind;
  if (division) step.steps={{K::Div,2,1},{K::Sub,1,3}};
  else step.steps={{K::Mul,1,1},{K::Add,3,2}};
  const bool loan=dense && !field;
  require(!ten::shim(step).empty() && ten::loanableInputs(step)==unsigned(loan) &&
          ten::shim(step,1).empty()!=loan && ten::shim(step,2).empty() && ten::shim(step,3).empty(),
          "only a dense seed with scalar invariant may borrow");
  auto forged=step;
  forged.steps.front().lhs=3;
  require(!ten::loanableInputs(forged) && ten::shim(forged,1).empty(),
          "malformed step was eligible for borrowing");
  require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
  require(e.entryBinding() && e.entryBinding()->iteration_steps.size()==(dense ? 1u : 2u) &&
          e.entryBinding()->value_helpers.empty(),"wrong distinct step definitions");
  mlir::MLIRContext context;
  auto dialects=cpu::RegionStrictOutlineV1::seed(context);
  require(bool(dialects.structured),dialects.error);
  context.loadDialect<mlir::cf::ControlFlowDialect,mlir::LLVM::LLVMDialect,mlir::scf::SCFDialect>();
  if (field) {
    rejectSibling(context,step);
  } else if (dense) {
    challengeRetirement(e,*native,context);
    challengeCoordinates(e,*native);
  }
  // This very same step is also used at zero and a dynamic count. Only
  // f13 may use the literal copy. Reject a different yet well-typed caller.
  if (arithmetic==Arithmetic::Product) {
    const auto unroll=cg::ClosedHostOptimization::UnrollIterate;
    auto issued=cg::MlirNativeRegion::issue(e,unroll,false,error);
    require(bool(issued),error);
    checkDispatch(issued->generalLeaf().llvm_ir,products,false,{{13,2}});
    require(cg::verifyMlirNativeRegionProposal(e,unroll,issued->structuredRegion(),error),error);
    require(!cg::verifyMlirNativeRegionProposal(e,unroll,native->structuredRegion(),error),
            "accepted generic source graph as specialized");
    for (unsigned change : {0u,1u,2u}) {
      auto proposal=mlir::parseSourceString<mlir::ModuleOp>(issued->structuredRegion(), &context);
      require(bool(proposal),"parse selected iteration graph");
      mlir::func::CallOp dynamic, selected;
      proposal->walk([&](mlir::func::CallOp op) {
        if (!op.getCallee().starts_with("__mdsl_native_checked_tensor_28_")) return;
        auto f=op.getOperand(2).getDefiningOp<mlir::arith::ConstantIntOp>();
        if (f && f.value()==7) dynamic=op;
        if (f && f.value()==13) selected=op;
      });
      require(dynamic && selected && selected.getCallee().ends_with("_u2") &&
              dynamic.getCallee().str()+"_u2"==selected.getCallee(),"unbound specialization");
      if (change==0) selected->setOperand(5,dynamic.getOperand(5));
      if (change==1) selected.setCallee(dynamic.getCallee());
      if (change==2) dynamic.setCallee(selected.getCallee());
      require(mlir::succeeded(mlir::verify(*proposal)),"ill-typed specialization counterexample");
      require(!cg::verifyMlirNativeRegionProposal(e,unroll,cr::printModule(*proposal),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "literal mismatch was not caught at the site: " + error);
    }
  }

  auto module=mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(), &context);
  require(bool(module),"parse issued recurrence graph");

  for (unsigned change=0;change!=(field ? 9u : dense ? 6u : division ? 8u : 7u);++change) {
    mlir::OwningOpRef<mlir::ModuleOp> copy=module->clone();
    llvm::SmallVector<mlir::func::CallOp> calls;
    llvm::SmallVector<mlir::scf::ForOp> loops;
    copy->walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with(field ? "__mdsl_native_checked_tensor_197405_" :
                                        dense ? "__mdsl_native_checked_tensor_797_" :
                                                "__mdsl_native_checked_tensor_28_")) calls.push_back(call);
    });
    copy->walk([&](mlir::scf::ForOp loop){ loops.push_back(loop); });
    if (dense) {
      require(calls.size()==3 && loops.size()==1 && calls.back().getNumOperands()==7,
              "wrong dense checked site or typed body count");
      auto call=calls.back();
      auto loop=loops.front();
      auto frontier=call.getOperand(2).getDefiningOp<mlir::arith::ConstantIntOp>();
      require(frontier && frontier.value()==10 && loop.getNumRegionIterArgs()==1,
              "expected a checked unused final tensor state");
      switch (change) {
      case 0: call->setOperand(5,call.getOperand(2)); break;
      case 1: call->setOperand(3,calls.front().getOperand(3)); break; // stale original seed
      case 2: call->setOperand(5,calls.front().getOperand(5)); break; // earlier trip count
      case 3: loop.getUpperBoundMutable().set(loop.getStep()); break;
      case 4: loop.getBody()->getTerminator()->setOperand(0,loop.getRegionIterArgs().front()); break;
      case 5: {
        auto *op=loop.getBody()->getTerminator()->getPrevNode();
        require(op && mlir::isa<mlir::arith::SubFOp>(op),"expected final Newton subtraction");
        auto lhs=op->getOperand(0);
        op->setOperand(0,op->getOperand(1));
        op->setOperand(1,lhs);
        break;
      }
      case 6: { // Swap two valid owners at the same frontier.
        auto seed=call.getOperand(3);
        call->setOperand(3,call.getOperand(4));
        call->setOperand(4,seed);
        break;
      }
      case 7: call->setOperand(4,calls[1].getOperand(3)); break; // late X instead of original Target
      case 8: {
        auto args=loop->getBlock()->getArguments();
        auto *residual=loop.getBody()->front().getNextNode();
        require(args.size()==3 && loop.getInitArgs().front()==args[0] &&
                residual && mlir::isa<mlir::arith::SubFOp>(residual) && residual->getOperand(1)==args[1],
                "Newton must bind the seed and field from the same coordinate in order");
        residual->setOperand(1,loop.getRegionIterArgs().front()); // carried state instead of fixed field
        break;
      }
      }
    } else {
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
    }
    require(mlir::succeeded(mlir::verify(*copy)),"invalid test mutation");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
            !error.empty() && error!="invalid MLIR-native proposal",
            "source-unrelated recurrence accepted: "+std::to_string(change));
    if (change<3 || (field && (change==6 || change==7)))
      require(error.starts_with("MLIR-native source frontier verification failed:"),
              "recurrence operand reached structural comparison: "+error);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc==4,"expected product, division and dense iterate fixtures");
    challenge(argv[1],Arithmetic::Product);
    challenge(argv[2],Arithmetic::Division);
    challenge(argv[3],Arithmetic::Dense);
    challenge(argv[3],Arithmetic::LiteralDense);
    challenge(argv[3],Arithmetic::Field);
    challengeContract();
    rejectMixedIterations();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
