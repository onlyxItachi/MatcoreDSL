// Falsifiers are valid MLIR. This is inspection of sealed derivation, not execution.
#include "DriverSupport.h"
#include "SourcePattern.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/codegen/GeneralTensor.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SourceMgr.h"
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
// These are mutations of *issued* stages, never inputs to execution.
// They are well-formed under the corresponding upstream verifier.
void checkChainStages(const cpu::GemmArtifactV1 &leaf,mlir::MLIRContext &context) {
  namespace ten = cg::tensor;
  using Op = ten::abi::TensorOp;
  const ten::Recipe recipe{ten::abi::tensorSpec(Op::MapPair,8,8,1,2),ten::Destination::Fresh,{Op::Sub}};
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  auto loops=mlir::parseSourceString<mlir::ModuleOp>(leaf.scheduled_ir,&context);
  require(bool(loops),"missing scheduled module");
  auto chain=loops->lookupSymbol<mlir::func::FuncOp>(ten::name(recipe));
  require(chain && ten::detail::orderedMappedLoops(chain,recipe),"expected scheduled pointwise chain");
  mlir::OpBuilder at(chain.getBody().front().getTerminator());
  mlir::memref::DeallocOp::create(at,chain.getLoc(),chain.getArgument(0));
  require(mlir::succeeded(mlir::verify(*loops)) && !ten::detail::orderedMappedLoops(chain,recipe),
          "unexpected input deallocation must be valid MLIR but fail the scheduled check");

  for (unsigned trial=0;trial<9;++trial) {
    llvm::LLVMContext lc;
    llvm::SMDiagnostic diag;
    auto module=llvm::parseAssemblyString(leaf.llvm_ir,diag,lc);
    require(bool(module),"missing tensor LLVM module");
    auto *fn=module->getFunction(ten::name(recipe));
    require(fn && ten::detail::mappedArithmetic(*fn,recipe),"expected translated pointwise chain");
    llvm::SmallVector<llvm::LoadInst *> reads;
    for (auto &bb : *fn) for (auto &op : bb) {
      if (auto *load=llvm::dyn_cast<llvm::LoadInst>(&op);load && load->getType()->isFloatTy())
        reads.push_back(load);
    }
    require(reads.size()==2,"expected two dense operands");
    llvm::IRBuilder<> b(reads.front());
    auto *x=reads.front()->getPointerOperand();
    if (!trial) b.CreateStore(b.getInt32(0),x);
    if (trial==1) b.CreateAtomicRMW(llvm::AtomicRMWInst::FAdd,x,
        llvm::ConstantFP::get(b.getFloatTy(),1.0),llvm::Align(4),llvm::AtomicOrdering::Monotonic);
    if (trial==2) {
      auto *y=llvm::dyn_cast<llvm::GetElementPtrInst>(reads.back()->getPointerOperand());
      require(y && y->getNumIndices()==1,"expected indexed RHS");
      y->setOperand(1,b.getInt64(0));
    }
    if (trial==3) {
      llvm::StoreInst *spill=nullptr;
      for (auto &bb : *fn) for (auto &op : bb)
        if (auto *s=llvm::dyn_cast<llvm::StoreInst>(&op);s && s->getValueOperand()->getType()->isArrayTy())
          spill=s;
      require(spill,"expected extent spill for dynamic rank-eight input");
      b.SetInsertPoint(spill->getNextNode());
      b.CreateStore(llvm::Constant::getNullValue(spill->getValueOperand()->getType()),spill->getPointerOperand());
    }
    if (trial==6) reads.front()->setAlignment(llvm::Align(64));
    if (trial==7) {
      for (auto &bb : *fn) for (auto &op : bb)
        if (auto *s=llvm::dyn_cast<llvm::StoreInst>(&op);s && s->getValueOperand()->getType()->isFloatTy())
          s->setAlignment(llvm::Align(64));
    }
    if (trial==8) fn->addParamAttr(1,llvm::Attribute::getWithAlignment(lc,llvm::Align(64)));
    if (trial==4 || trial==5) {
      llvm::GetElementPtrInst *dst=nullptr;
      for (auto &bb : *fn) for (auto &op : bb)
        if (auto *s=llvm::dyn_cast<llvm::StoreInst>(&op);s && s->getValueOperand()->getType()->isFloatTy())
          dst=llvm::dyn_cast<llvm::GetElementPtrInst>(s->getPointerOperand());
      auto *src=llvm::dyn_cast<llvm::GetElementPtrInst>(x);
      require(dst && src && dst->getNumIndices()==1,"expected ranked source and destination");
      // A valid LLVM address expression is not necessarily dst's offset.
      dst->setOperand(1,trial==4 ? b.getInt64(0) : src->getOperand(1));
    }
    require(!llvm::verifyModule(*module,&llvm::errs()) && !ten::detail::mappedArithmetic(*fn,recipe),
            "unexpected effect, alignment or index must fail after LLVM verification: "+std::to_string(trial));
  }
}
void checkRootStages(const cpu::GemmArtifactV1 &leaf, mlir::MLIRContext &context) {
  namespace ten=cg::tensor;
  using Op=ten::abi::TensorOp;
  using I=ten::MapInputs;
  // (x / (x+y)) * y. Independent sites use the other operand order
  // with identical ABI, prefix opcodes, ranks and terminal math.
  const ten::Recipe recipe{ten::abi::tensorSpec(Op::MapPair,3,3,2,4),
                           ten::Destination::Fresh,{Op::Add},{I::XP,I::PY}};
  auto flipped=recipe;
  flipped.tail.front()=I::YP;
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  auto loops=mlir::parseSourceString<mlir::ModuleOp>(leaf.scheduled_ir,&context);
  require(bool(loops),"missing scheduled root maps");
  auto fn=loops->lookupSymbol<mlir::func::FuncOp>(ten::name(recipe));
  require(fn && ten::detail::orderedMappedLoops(fn,recipe) &&
          !ten::detail::orderedMappedLoops(fn,flipped),"schedule must bind both operand roles");
  fn.walk([](mlir::arith::DivFOp div) {
    auto left=div.getLhs();
    div->setOperand(0,div.getRhs());
    div->setOperand(1,left);
  });
  require(mlir::succeeded(mlir::verify(*loops)) && !ten::detail::orderedMappedLoops(fn,recipe),
          "schedule allowed reversal of the root division");

  llvm::LLVMContext lc;
  llvm::SMDiagnostic diag;
  auto ir=llvm::parseAssemblyString(leaf.llvm_ir,diag,lc);
  require(bool(ir),"missing LLVM root maps");
  auto *kernel=ir->getFunction(ten::name(recipe));
  require(kernel && ten::detail::mappedArithmetic(*kernel,recipe) &&
          !ten::detail::mappedArithmetic(*kernel,flipped),"LLVM allowed a different root");
  for (auto &bb:*kernel) for (auto &op:bb)
    if (op.getOpcode()==llvm::Instruction::FMul) op.setOperand(1,op.getOperand(0));
  require(!llvm::verifyModule(*ir,&llvm::errs()) && !ten::detail::mappedArithmetic(*kernel,recipe),
          "LLVM allowed a terminal self-map instead of Y");
}

void checkProjectedStages(const cpu::GemmArtifactV1 &leaf,mlir::MLIRContext &context,bool inputOrder,
                          bool bridge=false) {
  namespace ten = cg::tensor;
  using Op = ten::abi::TensorOp;
  auto dense=ten::abi::tensorSpec(Op::MappedSumAxis,3,3,bridge ? 1 : 0,2);
  using Pair = ten::MapInputs;
  const ten::Recipe recipe=bridge
      ? ten::Recipe{ten::abi::bridgedFusionSpec(dense,2,1),ten::Destination::Fresh,
                    {Op::Div,Op::Add,Op::Sub},{Pair::PP,Pair::PW,Pair::PS}}
      : ten::Recipe{ten::abi::projectedFusionSpec(dense,2,0),ten::Destination::Fresh,{Op::Sub}};
  auto left=recipe;
  left.projectedLhs=true;
  require(ten::name(left)!=ten::name(recipe) && left.spec==recipe.spec &&
          (left<recipe || recipe<left),"physical ABI collapsed logical operand order");
  context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  context.getOrLoadDialect<mlir::scf::SCFDialect>();
  auto loops=mlir::parseSourceString<mlir::ModuleOp>(leaf.scheduled_ir,&context);
  require(bool(loops),"missing projected loops");
  auto fn=loops->lookupSymbol<mlir::func::FuncOp>(ten::name(recipe));
  require(fn && ten::detail::orderedMappedLoops(fn,recipe,inputOrder),"missing projected axis fold");
  require(!ten::detail::orderedMappedLoops(fn,recipe,!inputOrder),"wrong SCF traversal accepted");
  require(!ten::detail::orderedMappedLoops(fn,left,inputOrder),"wrong projected operand accepted");
  // Flipping a projected root changes its orientation. A bridge's later
  // subtraction has no such alternative; both recipes must reject it.
  auto reverseRoot=[&] {
    fn.walk([](mlir::arith::SubFOp sub) {
      auto lhs=sub.getLhs();
      sub->setOperand(0,sub.getRhs());
      sub->setOperand(1,lhs);
    });
  };
  reverseRoot();
  require(mlir::succeeded(mlir::verify(*loops)) &&
          !ten::detail::orderedMappedLoops(fn,recipe,inputOrder) &&
          (ten::detail::orderedMappedLoops(fn,left,inputOrder)==!bridge),"projected subtraction order in SCF");
  reverseRoot();
  mlir::memref::LoadOp rhs;
  fn.walk([&](mlir::memref::LoadOp load) {
    if (load.getMemRef()==fn.getArgument(bridge ? 2 : 1)) rhs=load;
  });
  require(rhs && rhs.getIndices().size()==2,"missing projected matrix");
  rhs->setOperand(1,rhs.getIndices()[1]);
  require(mlir::succeeded(mlir::verify(*loops)) && !ten::detail::orderedMappedLoops(fn,recipe,inputOrder),
          "wrong projected IV must fail after MLIR verification");

  llvm::LLVMContext lc;
  llvm::SMDiagnostic diag;
  auto module=llvm::parseAssemblyString(leaf.llvm_ir,diag,lc);
  require(bool(module),"missing projected LLVM");
  auto *body=module->getFunction(ten::name(recipe));
  require(body && ten::detail::mappedArithmetic(*body,recipe,inputOrder),"missing projected arithmetic");
  require(!ten::detail::mappedArithmetic(*body,recipe,!inputOrder),"wrong LLVM traversal accepted");
  require(!ten::detail::mappedArithmetic(*body,left,inputOrder),"wrong projected LLVM orientation accepted");
  auto reverseSub=[&] {
    for (auto &bb:*body) for (auto &op:bb)
      if (op.getOpcode()==llvm::Instruction::FSub) {
        auto *lhs=op.getOperand(0);
        op.setOperand(0,op.getOperand(1));
        op.setOperand(1,lhs);
      }
  };
  reverseSub();
  require(!llvm::verifyModule(*module,&llvm::errs()) &&
          !ten::detail::mappedArithmetic(*body,recipe,inputOrder) &&
          (ten::detail::mappedArithmetic(*body,left,inputOrder)==!bridge),"projected subtraction order in LLVM");
  reverseSub();
  llvm::SmallVector<llvm::LoadInst *> loads;
  for (auto &bb : *body) for (auto &op : bb)
    if (auto *load=llvm::dyn_cast<llvm::LoadInst>(&op);load && load->getType()->isFloatTy())
      loads.push_back(load);
  require(loads.size()==(bridge ? 4u : 3u),"expected projection and reduction");
  // Misindex each access separately, even if the accumulator load and
  // update share a GEP. The pinned translation must reject every one.
  unsigned probed=0;
  for (auto &bb : *body) for (auto &op : bb) {
    unsigned index;
    if (llvm::isa<llvm::LoadInst>(op) && op.getType()->isFloatTy()) index=0;
    else if (auto *store=llvm::dyn_cast<llvm::StoreInst>(&op);
             store && store->getValueOperand()->getType()->isFloatTy()) index=1;
    else continue;
    auto *original=llvm::dyn_cast<llvm::GetElementPtrInst>(op.getOperand(index));
    require(original && original->getNumIndices()==1,"expected indexed access");
    auto *wrong=original->clone();
    wrong->setOperand(1,llvm::ConstantInt::get(original->getOperand(1)->getType(),0));
    wrong->insertBefore(op.getIterator());
    op.setOperand(index,wrong);
    require(!llvm::verifyModule(*module,&llvm::errs()) && !ten::detail::mappedArithmetic(*body,recipe,inputOrder),
            "constant offset accepted in projected reduction");
    op.setOperand(index,original);
    wrong->eraseFromParent();
    ++probed;
  }
  require(probed==(bridge ? 6u : 5u) && ten::detail::mappedArithmetic(*body,recipe,inputOrder),
          "expected every input, fill, accumulator and update");

  auto *gep=llvm::dyn_cast<llvm::GetElementPtrInst>(loads[bridge ? 2 : 1]->getPointerOperand());
  require(gep && gep->getNumIndices()==1,"expected RHS GEP");
  auto *offset=llvm::dyn_cast<llvm::BinaryOperator>(gep->getOperand(1));
  require(offset && offset->getOpcode()==llvm::Instruction::Add,"expected rank-two offset");
  auto *scaled=llvm::dyn_cast<llvm::BinaryOperator>(offset->getOperand(0));
  require(scaled && scaled->getOpcode()==llvm::Instruction::Mul,"expected scaled leading index");
  scaled->setOperand(1,llvm::ConstantInt::get(scaled->getType(),0));
  require(!llvm::verifyModule(*module,&llvm::errs()) && !ten::detail::mappedArithmetic(*body,recipe,inputOrder),
          "wrong projected stride must fail after LLVM verification");
}
void run(const std::filesystem::path &source, const std::string &mode) {
  const auto sdk = dr::Installation::pinnedBuildTreeForTesting();
  auto input = fe::admitExperimentalRegionHost(sdk.options(source, {}), source.parent_path().string(),
      {sdk.public_header.path.string(), sdk.storage_header.path.string()}, "pipeline");
  require(bool(input), input.error);
  const auto &e = *input.evidence;
  std::string error;
  const auto opt = (mode=="--map-chain" || mode=="--root-maps" || mode=="--scalar-chain" ||
                    mode=="--map-pair" || mode=="--project-chain" || mode=="--loan-chain") ? cg::ClosedHostOptimization::FuseMapChain :
                   mode=="--bridge" ? cg::ClosedHostOptimization::FuseBroadcastReduction :
                   mode=="--reuse" ? cg::ClosedHostOptimization::ReuseLastUse :
                   (mode=="--map-sum" || mode=="--retire" || mode=="--borrow") ? cg::ClosedHostOptimization::FuseMapSum :
                   mode=="--project" ? cg::ClosedHostOptimization::ProjectBroadcast :
                                       cg::ClosedHostOptimization::None;
  auto native = cg::MlirNativeRegion::issue(e,opt,false,error);
  require(bool(native),error);
  require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error),error);
  mlir::MLIRContext context;
  auto seed = cpu::RegionStrictOutlineV1::seed(context); require(bool(seed.structured),seed.error);
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  if (mode=="--general" || mode=="--reuse" || mode=="--closure") context.getOrLoadDialect<mlir::math::MathDialect>();
  if (mode=="--reindex") context.getOrLoadDialect<mlir::memref::MemRefDialect>();
  auto graph = mlir::parseSourceString<mlir::ModuleOp>(native->structuredRegion(),&context);
  require(bool(graph),"could not parse actual scalar region");
  if (mode=="--bridge") {
    using Order=cg::MappedSumOrder;
    using Life=cg::TensorLifetime;
    constexpr auto policy=cg::ClosedCpuPolicy::GeneratedStrict;
    auto issue=[&](Order order,Life life) {
      return cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
                                        {},policy,life,order);
    };
    auto ordered=issue(Order::Input,Life::Standard);
    require(bool(ordered),error);
    require(ordered->mappedInputSites()=="9" && native->mappedInputSites().empty() &&
            ordered->controlLLVM()==native->controlLLVM() &&
            ordered->generalLeaf().bufferized_ir==native->generalLeaf().bufferized_ir &&
            ordered->mathLLVM()!=native->mathLLVM(),"bridge schedule changed source checks or did nothing");
    checkProjectedStages(native->generalLeaf(),context,false,true);
    checkProjectedStages(ordered->generalLeaf(),context,true,true);
    auto loan=issue(Order::Input,Life::Borrow);
    require(bool(loan),error);
    require(loan->borrowedReads()=="1:9,2:9" && loan->mathLLVM()==ordered->mathLLVM(),
            "unexpected bridge lifetime or changed math");
    require(cg::verifyMlirNativeRegionProposal(e,opt,loan->structuredRegion(),error,Life::Borrow,Order::Input),error);
    for (unsigned variant=0; variant<6; ++variant) {
      auto copy=mlir::parseSourceString<mlir::ModuleOp>(loan->structuredRegion(),&context);
      require(bool(copy),"could not parse borrowed bridge");
      llvm::SmallVector<mlir::func::CallOp> calls;
      copy->walk([&](mlir::func::CallOp call) { calls.push_back(call); });
      require(calls.size()==15 && calls[5].getCallee().ends_with("_borrow_2") &&
              calls[7].getCallee().ends_with("_borrow_1") &&
              calls[8].getCallee().ends_with("_borrow_3"),"unexpected bridge masks");
      auto x=calls[8].getOperand(3), y=calls[8].getOperand(4), w=calls[8].getOperand(5);
      require(x!=y && y!=w && x!=w,"bridge lost input identities");
      // X, Y and W are opaque pointers and dominate the chosen site. Only
      // source roles distinguish shape, arithmetic and owned storage.
      switch (variant) {
      case 0: calls[5]->setOperand(4,y); break;
      case 1: calls[5]->setOperand(3,x); break;
      case 2: calls[7]->setOperand(3,y); break;
      case 3: calls[8]->setOperand(3,y); break;
      case 4: calls[8]->setOperand(5,x); break;
      case 5: {
        // The projected weight precedes a separate scalar parameter.
        // Change only that parameter while keeping the guards and ABI.
        auto fold=calls[8];
        require(fold.getNumOperands()==8 && fold.getOperand(6).getType().isF32(),
                "missing scalar after projected weight");
        mlir::OpBuilder b(fold.getOperation());
        auto zero=mlir::arith::ConstantOp::create(b,fold.getLoc(),b.getF32FloatAttr(0.0f));
        fold->setOperand(6,zero);
        break;
      }
      }
      require(mlir::succeeded(mlir::verify(*copy)),"invalid bridge mutation");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,Life::Borrow,Order::Input) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "bridge binding not rejected at its source frontier: "+error);
      if (variant==5)
        require(error.ends_with("general tensor signature, axes or operand identity"),
                "gain substitution not caught by operand identity: "+error);
    }
    return;
  }
  if (mode=="--borrow" || mode=="--loan-chain") {
    const bool chain=mode=="--loan-chain";
    using Life = cg::TensorLifetime;
    const auto policy=cg::ClosedCpuPolicy::GeneratedStrict;
    auto issued=cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
                                          {},policy,Life::Borrow);
    require(bool(issued),error);
    require(issued->borrowedReads()==(chain ? "1:6,2:8,15:19,20:23" : "1:6") && native->borrowedReads().empty() &&
            issued->retiredHandles().empty() && issued->identity()!=native->identity(),
            "mapped operand must live through the actual reduction");
    require(cg::verifyMlirNativeRegionProposal(e,opt,issued->structuredRegion(),error,Life::Borrow),error);
    require(!cg::verifyMlirNativeRegionProposal(e,opt,issued->structuredRegion(),error) &&
            !cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error,Life::Borrow) &&
            !cg::verifyMlirNativeRegionProposal(e,opt,issued->structuredRegion(),error,Life::Retire),
            "borrowing is not a snapshot or a slot retirement");
    if (chain) {
      for (unsigned variant=0; variant<2; ++variant) {
        auto copy=mlir::parseSourceString<mlir::ModuleOp>(issued->structuredRegion(),&context);
        require(bool(copy),"cannot parse borrowed map chain");
        llvm::SmallVector<mlir::func::CallOp> calls;
        copy->walk([&](mlir::func::CallOp call) { calls.push_back(call); });
        require(calls.size()==28 && calls[5].getCallee().ends_with("_borrow_1") &&
                calls[7].getCallee().ends_with("_borrow_2") &&
                calls[15].getCallee().ends_with("_borrow_2") &&
                calls[16].getOperand(3)==calls[16].getOperand(4),"unexpected map-chain realization");
        if (!variant) {
          // Same pair recipe and pointer ABI, opposite physical owners.
          auto mask=calls[5].getCalleeAttr();
          calls[5].setCalleeAttr(calls[7].getCalleeAttr());
          calls[7].setCalleeAttr(mask);
        } else {
          // The f15 loan is live but not the f17 shape witness.
          calls[16]->setOperand(3,calls[15].getOperand(4));
        }
        require(mlir::succeeded(mlir::verify(*copy)),"invalid chain mutation");
        require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,Life::Borrow) &&
                error.find("source frontier")!=std::string::npos,"accepted wrong map loan: "+error);
      }
      return;
    }
    // All three subtractions use one function and opaque pointer arguments.
    // Only source-derived bindings distinguish their permitted adapters.
    for (unsigned variant=0;variant!=6;++variant) {
      auto copy=mlir::parseSourceString<mlir::ModuleOp>(issued->structuredRegion(),&context);
      require(bool(copy),"cannot parse borrowed graph");
      llvm::SmallVector<mlir::func::CallOp> apps;
      copy->walk([&](mlir::func::CallOp call) { apps.push_back(call); });
      require(apps.size()==8 && apps[1].getCallee().ends_with("_borrow_3") &&
              apps[2].getCallee().ends_with("_borrow_2") && !apps[3].getCallee().contains("borrow") &&
              apps[4].getCallee().ends_with("_borrow_2") && apps[5].getCallee().ends_with("_borrow_2"),
              "lost per-call realization");
      switch (variant) {
      case 0: apps[1].setCallee(apps[3].getCallee()); break;
      case 1: apps[3].setCallee(apps[2].getCallee()); break;
      case 2: apps[4]->setOperand(4,apps[4].getOperand(3)); break;
      case 3: apps[5]->setOperand(4,apps[5].getOperand(3)); break;
      case 4: apps[2]->setOperand(3,apps[2].getOperand(4)); break;
      case 5: {
        // A type-correct pointer use outside the proven adapters invalidates
        // the loan even if its result is otherwise dead.
        mlir::OpBuilder b(apps[1].getOperation());
        auto loan=apps[1].getOperand(3);
        mlir::LLVM::ICmpOp::create(b,apps[1].getLoc(),mlir::LLVM::ICmpPredicate::ne,loan,loan);
        break;
      }
      }
      require(mlir::succeeded(mlir::verify(*copy)),"invalid mutation");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,Life::Borrow) &&
              error.find("source frontier")!=std::string::npos,"borrowed binding accepted: "+error);
    }
    // f1 is still needed by the reduction at f6. It is never an owner,
    // even once dead. Retire only the three private subtraction results.
    const auto both = Life::BorrowAndRetire;
    auto mixed = cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
                                             {},policy,both);
    require(bool(mixed),error);
    require(mixed->tensorLifetime()==both && mixed->borrowedReads()=="1:6" &&
            mixed->retiredHandles()=="4:2,4:3,6:4" &&
            mixed->identity()!=issued->identity() && mixed->mathLLVM()==issued->mathLLVM(),
            "combined controls changed an input lifetime, math, or ownership");
    require(cg::verifyMlirNativeRegionProposal(e,opt,mixed->structuredRegion(),error,both),error);
    for (auto single : {Life::Standard,Life::Borrow,Life::Retire})
      require(!cg::verifyMlirNativeRegionProposal(e,opt,mixed->structuredRegion(),error,single),
              "a partial request accepted a combined plan");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,issued->structuredRegion(),error,both),
            "accepted an absent retirement action");
    auto swapped=mlir::parseSourceString<mlir::ModuleOp>(mixed->structuredRegion(),&context);
    require(bool(swapped),"cannot parse mixed graph");
    llvm::SmallVector<mlir::func::CallOp> mixedCalls;
    swapped->walk([&](mlir::func::CallOp call) { mixedCalls.push_back(call); });
    require(mixedCalls.size()==11 && mixedCalls[1].getCallee().ends_with("_borrow_3") &&
            mixedCalls[8].getCallee()=="__mdsl_native_retire_v1","missing final reset");
    // Both are opaque, dead pointers here. Liveness alone cannot tell
    // whether the callee is permitted to destroy the handle.
    const auto owner=mixedCalls[8].getOperand(0);
    mixedCalls[8]->setOperand(0,mixedCalls[1].getOperand(3));
    require(mlir::succeeded(mlir::verify(*swapped)),"invalid mixed mutation");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*swapped),error,both) &&
            error.find("source frontier")!=std::string::npos,"accepted retirement of a loan: "+error);
    mixedCalls[8]->setOperand(0,owner);
    auto *load=mixedCalls[8]->getPrevNode();
    require(load && mlir::isa<mlir::LLVM::LoadOp>(load),"missing combined scalar success load");
    mixedCalls[8]->moveBefore(load);
    require(mlir::succeeded(mlir::verify(*swapped)),"invalid combined scalar mutation");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*swapped),error,both) &&
            error.find("source frontier")!=std::string::npos,"accepted premature reset: "+error);
    if (!sdk.accelerators.empty()) return;
    for (auto requested : {Life::Borrow,both}) {
      dr::Staging fixture(std::filesystem::temp_directory_path());
      dr::SourcePatternBundle bundle(fixture.path/"program");
      const auto stage=fixture.path/"helper";
      std::filesystem::create_directory(stage);
      auto instance=dr::SourcePatternInstance::issue(sdk,bundle,e,"pipeline",policy,opt,
          {0,0,dr::SourcePatternRealizationV1::ScalarMNK,cg::ExperimentalCompilerPipeline::MlirNative},requested);
      auto inputs=instance.compilerInputs(stage,e);
      require(inputs.tensor_lifetime==requested,"issuer lost lifetime actions");
      for (auto other : {Life::Retire,Life::Standard,Life::Borrow,both}) {
        if (other==requested) continue;
        inputs.tensor_lifetime=other;
        auto rejected=cg::compileExperimentalRegionToLLVM(e,inputs,policy,opt);
        require(!rejected && rejected.error=="source-pattern private tensor lifetimes differ from the requested controls" &&
                !std::filesystem::exists(stage/"region-helper.cpp"),
                "mismatched loan binding was not refused before emission");
      }
    }
    return;
  }
  if (mode=="--retire") {
    auto retired=cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
        {},cg::ClosedCpuPolicy::GeneratedStrict,cg::TensorLifetime::Retire);
    require(bool(retired),error);
    require(native->retiredHandles().empty() && retired->retiredHandles()=="6:5,10:9,13:12,18:1,18:2" &&
            native->mathLLVM()==retired->mathLLVM(),"retirement changed the leaf or its operand lifetimes");
    require(cg::verifyMlirNativeRegionProposal(e,opt,retired->structuredRegion(),error,cg::TensorLifetime::Retire),error);
    require(!cg::verifyMlirNativeRegionProposal(e,opt,retired->structuredRegion(),error) &&
            !cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error,cg::TensorLifetime::Retire),
            "retirement and scope-cleanup proposals are not interchangeable");
    // A real issuer with lifetime shortening cannot be re-presented to
    // compileRegion as an ordinary lexical-scope instance.
    if (sdk.accelerators.empty()) {
      dr::Staging fixture(std::filesystem::temp_directory_path());
      dr::SourcePatternBundle bundle(fixture.path/"program");
      const auto stage=fixture.path/"helper";
      std::filesystem::create_directory(stage);
      const auto policy=cg::ClosedCpuPolicy::GeneratedStrict;
      auto instance=dr::SourcePatternInstance::issue(sdk,bundle,e,"pipeline",policy,opt,
          {0,0,dr::SourcePatternRealizationV1::ScalarMNK,cg::ExperimentalCompilerPipeline::MlirNative},cg::TensorLifetime::Retire);
      auto inputs=instance.compilerInputs(stage,e);
      require(inputs.tensor_lifetime == cg::TensorLifetime::Retire,"issuer lost the lifetime request");
      inputs.tensor_lifetime=cg::TensorLifetime::Standard;
      auto rejected=cg::compileExperimentalRegionToLLVM(e,inputs,policy,opt);
      require(!rejected && rejected.error=="source-pattern private tensor lifetimes differ from the requested controls" &&
              !std::filesystem::exists(stage/"region-helper.cpp"),
              "missing pre-emission lifetime refusal: "+rejected.error);
    }
    for (unsigned trial=0;trial<6;++trial) {
      auto copy=mlir::parseSourceString<mlir::ModuleOp>(retired->structuredRegion(),&context);
      require(bool(copy),"cannot parse retired graph");
      llvm::SmallVector<mlir::func::CallOp> resets;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_retire_v1") resets.push_back(call);
      });
      require(resets.size()==5,"missing retirement edges");
      auto first=resets.front();
      auto x=resets[3];
      switch (trial) {
      case 0: first.erase(); break;
      case 1: {
        mlir::OpBuilder b(first.getOperation());
        b.clone(*first.getOperation());
        break;
      }
      case 2: first->setOperand(0, x.getOperand(0)); break; // history still live
      case 3: x->setOperand(0, resets.back().getOperand(0)); break;
      case 4: x->moveBefore(first.getOperation()); break; // before final use
      case 5: {
        auto *load=x->getPrevNode();
        require(load && mlir::isa<mlir::LLVM::LoadOp>(load),"missing scalar success load");
        x->moveBefore(load);
        break;
      }
      }
      require(mlir::succeeded(mlir::verify(*copy)),"malformed retirement probe");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error,cg::TensorLifetime::Retire) &&
              error.find("source frontier")!=std::string::npos,
              "a valid but unsafe lifetime graph passed source verification: "+error);
    }
    return;
  }
  if (mode=="--scalar-chain") {
    // Earlier gain is still live and dominates the read. Substituting it
    // for the late snapshot is type-correct on the guard and the body.
    for (unsigned trial=1; trial<=3; ++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      llvm::SmallVector<mlir::func::CallOp> guards, terminals;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_check_scalar_rhs_map_v1") guards.push_back(call);
        if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) terminals.push_back(call);
      });
      require(guards.size()==4 && terminals.size()==3,"unexpected scalar graph");
      auto gain=guards[0].getOperand(4);
      auto late=guards[1].getOperand(4);
      require(gain!=late && late.getDefiningOp<mlir::LLVM::LoadOp>() &&
              terminals[0].getOperand(5)==gain && terminals[1].getOperand(5)==late &&
              terminals[2].getOperand(5)==late,"snapshot identity or dominance");
      if (trial&1) guards[1]->setOperand(4,gain);
      if (trial&2) terminals[1]->setOperand(5,gain);
      require(mlir::succeeded(mlir::verify(*copy)) &&
              !cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "valid scalar substitution must fail at its source frontier: "+error);
    }
    return;
  }
  if (mode=="--root-maps") {
    checkRootStages(native->generalLeaf(),context);
    llvm::SmallVector<mlir::func::CallOp> calls;
    graph->walk([&](mlir::func::CallOp call) {
      if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) calls.push_back(call);
    });
    require(calls.size()==4,"wrong number of materialized root-map endpoints");
    auto x=calls[0].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
    auto y=calls[1].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
    require(x && y && x.getValue()!=y.getValue(),"recipe collision across operand orders");
    auto ref=x.getValueAttr(), callee=calls[0].getCalleeAttr();
    x.setValueAttr(y.getValueAttr()); y.setValueAttr(ref);
    calls[0].setCalleeAttr(calls[1].getCalleeAttr()); calls[1].setCalleeAttr(callee);
    require(mlir::succeeded(mlir::verify(*graph)) &&
            !cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*graph),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "valid mixed-root callee exchange must fail at its source site: "+error);
    return;
  }
  if (mode=="--project-chain") {
    using Order=cg::MappedSumOrder;
    constexpr auto policy=cg::ClosedCpuPolicy::GeneratedStrict;
    auto issue=[&](Order order) {
      return cg::MlirNativeRegion::issue(e,opt,false,error,cpu::StrictGemmScheduleV1::ScalarMNK,
          {},policy,cg::TensorLifetime::Standard,order);
    };
    require(!issue(static_cast<Order>(7)),"unknown traversal accepted");
    auto ordered=issue(Order::Input);
    require(bool(ordered),error);
    // The pre-schedule control graph intentionally does not distinguish
    // traversal. Only the separately issued math and its binding do.
    require(native->mappedInputSites().empty() && ordered->mappedInputSites()=="9,15" &&
            ordered->structuredRegion()==native->structuredRegion() &&
            ordered->controlLLVM()==native->controlLLVM() &&
            ordered->generalLeaf().bufferized_ir==native->generalLeaf().bufferized_ir &&
            ordered->mathLLVM()!=native->mathLLVM() && ordered->identity()!=native->identity(),
            "mapped input order did not isolate the eligible folds");
    require(cg::verifyMlirNativeRegionProposal(e,opt,native->structuredRegion(),error,cg::TensorLifetime::Standard,Order::Input),error);
    checkProjectedStages(native->generalLeaf(),context,false);
    checkProjectedStages(ordered->generalLeaf(),context,true);
    require(!cg::emitExperimentalRegion(e,policy,opt,ordered.get()) &&
            !cg::emitExperimentalRegion(e,policy,opt,native.get(),Order::Input) &&
            !cg::emitExperimentalRegion(e,policy,opt,nullptr,Order::Input),
            "cross-schedule request accepted by shell emitter");
    if (sdk.accelerators.empty()) {
      for (auto expected : {Order::Default,Order::Input}) {
        dr::Staging fixture(std::filesystem::temp_directory_path());
        dr::SourcePatternBundle bundle(fixture.path/"program");
        const auto stage=fixture.path/"helper";
        std::filesystem::create_directory(stage);
        auto instance=dr::SourcePatternInstance::issue(sdk,bundle,e,"pipeline",policy,opt,
            {0,0,dr::SourcePatternRealizationV1::ScalarMNK,cg::ExperimentalCompilerPipeline::MlirNative},
            cg::TensorLifetime::Standard,expected);
        auto inputs=instance.compilerInputs(stage,e);
        require(inputs.mapped_sum_order==expected,"issuer lost mapped traversal");
        inputs.mapped_sum_order=expected==Order::Default ? Order::Input : Order::Default;
        auto denied=cg::compileExperimentalRegionToLLVM(e,inputs,policy,opt);
        require(!denied && denied.error=="MLIR-native issuance differs from authenticated source/plan/controls" &&
                !std::filesystem::exists(stage/"region-helper.cpp"),
                "missing schedule binding before helper construction: "+denied.error);
      }
    }
    const auto dense=cg::ClosedHostOptimization::None;
    auto expanded=cg::MlirNativeRegion::issue(e,dense,false,error);
    require(bool(expanded),error);
    require(!cg::verifyMlirNativeRegionProposal(e,opt,expanded->structuredRegion(),error) &&
            !cg::verifyMlirNativeRegionProposal(e,dense,native->structuredRegion(),error),
            "projected and materialized chains were interchangeable");
    for (unsigned trial=0;trial<4;++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      llvm::SmallVector<mlir::func::CallOp> projections, guards, terminals;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_check_broadcast_v1") projections.push_back(call);
        if (call.getCallee()=="__mdsl_native_check_map_v1") guards.push_back(call);
        if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) terminals.push_back(call);
      });
      require(projections.size()==4 && guards.size()==6 && terminals.size()==4 &&
              guards[0].getOperand(3)==guards[0].getOperand(4),"missing projected stages");
      auto smaller=projections[0].getOperand(3);
      if (!trial) guards[0]->setOperand(4,smaller);
      if (trial==1) projections[1]->setOperand(3,projections[1].getOperand(4));
      if (trial==2) terminals[2]->setOperand(4,smaller);
      if (trial==3) {
        // Same ranks and arithmetic. Even exchanging both the checked
        // callee and the body is not allowed to change the projected axes.
        auto a=terminals[0].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        auto b=terminals[1].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        require(a && b && a.getValue()!=b.getValue(),"aliased projection recipes");
        auto ref=a.getValueAttr(),callee=terminals[0].getCalleeAttr();
        a.setValueAttr(b.getValueAttr()); b.setValueAttr(ref);
        terminals[0].setCalleeAttr(terminals[1].getCalleeAttr()); terminals[1].setCalleeAttr(callee);
      }
      require(mlir::succeeded(mlir::verify(*copy)),"projection probe must be valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "projected chain substitution accepted or wrong gate: "+error);
    }
    return;
  }
  if (mode=="--map-chain") {
    checkChainStages(native->generalLeaf(),context);
    for (unsigned trial=0;trial<6;++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      llvm::SmallVector<mlir::func::CallOp> guards, terminals;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_check_map_v1") guards.push_back(call);
        if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) terminals.push_back(call);
      });
      require(guards.size()==14 && terminals.size()==4 && guards[0].getOperand(3)!=guards[0].getOperand(4) &&
              guards[1].getOperand(3)==guards[1].getOperand(4),"incorrect map-chain frontier structure");
      if (trial==0) {
        // Same rank and last two opcodes. Exchanging both the symbols and
        // checked callees still assigns the wrong prefix to each source.
        auto a=terminals[0].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        auto b=terminals[1].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        require(a && b && a.getValue()!=b.getValue(),"aliased arithmetic recipes");
        auto ref=a.getValueAttr(),callee=terminals[0].getCalleeAttr();
        a.setValueAttr(b.getValueAttr()); b.setValueAttr(ref);
        terminals[0].setCalleeAttr(terminals[1].getCalleeAttr()); terminals[1].setCalleeAttr(callee);
      }
      if (trial==1) guards[1]->setOperand(4,guards[0].getOperand(4));
      if (trial==2) terminals[3]->setOperand(4,terminals[3].getOperand(3));
      if (trial==3) guards[12]->setOperand(2,guards[12].getOperand(1));
      if (trial==4) {
        unsigned changed=0;
        copy->walk([&](mlir::arith::MulFOp mul) {
          if (changed || mul.getLhs()!=mul.getRhs()) return;
          auto *bb=mul->getBlock();
          require(bb->getNumArguments()==2,"missing single tensor edge");
          mul->setOperand(1,bb->getArgument(1));
          ++changed;
        });
        require(changed==1,"no intermediate self map");
      }
      if (trial==5) {
        unsigned changed=0;
        copy->walk([&](mlir::arith::DivFOp div) {
          auto lhs=div.getLhs();
          div->setOperand(0,div.getRhs());
          div->setOperand(1,lhs);
          ++changed;
        });
        require(changed==1,"missing prefix division");
      }
      require(mlir::succeeded(mlir::verify(*copy)),"map-chain probe must be valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:")==(trial<4),
              "chain substitution accepted or wrong gate: "+error);
    }
    return;
  }
  if (mode=="--map-sum" || mode=="--map-pair") {
    const bool pointwise=mode=="--map-pair";
    auto fresh=cg::MlirNativeRegion::issue(e,cg::ClosedHostOptimization::None,false,error);
    require(bool(fresh),error);
    require(!cg::verifyMlirNativeRegionProposal(e,opt,fresh->structuredRegion(),error),
            "fusion plan accepted an unfused payload");
    require(!cg::verifyMlirNativeRegionProposal(e,cg::ClosedHostOptimization::None,
                                                native->structuredRegion(),error),
            "fresh plan accepted a fused map");
    for (unsigned trial=0;trial<(pointwise ? 7u : 6u);++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      llvm::SmallVector<mlir::func::CallOp> guards, consumers;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_check_map_v1") guards.push_back(call);
        if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) consumers.push_back(call);
      });
      require(guards.size()==5 && consumers.size()==(pointwise ? 6u : 5u) && guards[0].getOperand(3)!=guards[0].getOperand(4),
              "wrong map fusion structure");
      // The sub is not commutative. A consistent substitution even on
      // both sides of a success edge must disagree with the source.
      for (auto call : {guards[0],consumers[0]}) {
        if (trial==2 || (trial==0 && call==guards[0]) || (trial==1 && call==consumers[0])) {
          auto lhs=call.getOperand(3);
          call->setOperand(3,call.getOperand(4));
          call->setOperand(4,lhs);
        }
      }
      if (trial==3) guards[0]->setOperand(2,guards[0].getOperand(1));
      if (trial==4) {
        auto guard=guards[0];
        mlir::OpBuilder b(guard.getOperation());
        auto truth=mlir::arith::ConstantOp::create(b,guard.getLoc(),b.getI32IntegerAttr(1));
        guard.getResult(0).replaceAllUsesWith(truth.getResult());
        guard.erase();
      }
      if (trial==5) {
        unsigned changed=0;
        copy->walk([&](mlir::arith::SubFOp sub) {
          auto lhs=sub.getOperand(0);
          sub->setOperand(0,sub.getOperand(1));
          sub->setOperand(1,lhs);
          ++changed;
        });
        require(changed==(pointwise ? 3u : 1u),"wrong subtraction count in transported maps");
      }
      if (trial==6) {
        // Still well typed, but reads the fresh destination in place of
        // the second use of the first map's rounded element. Never execute.
        unsigned changed=0;
        copy->walk([&](mlir::arith::MulFOp mul) {
          if (mul.getLhs()!=mul.getRhs()) return;
          auto *block=mul->getBlock();
          require(block->getNumArguments()==2,"self-map must have a single tensor input");
          mul->setOperand(1,block->getArgument(1));
          ++changed;
        });
        require(changed==1,"missing shared scalar in transported map");
      }
      require(mlir::succeeded(mlir::verify(*copy)),"fusion probe must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:")==(trial<5),
              "substituted fused map accepted or refused at wrong gate: "+error);
    }
    return;
  }
  if (mode=="--project") {
    const auto fresh=cg::ClosedHostOptimization::None;
    auto baseline=cg::MlirNativeRegion::issue(e,fresh,false,error);
    require(bool(baseline),error);
    require(!cg::verifyMlirNativeRegionProposal(e,fresh,native->structuredRegion(),error),
            "fresh plan accepted a projected graph");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,baseline->structuredRegion(),error),
            "projection plan accepted a materialized broadcast");
    for (unsigned trial=0;trial<7;++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      llvm::SmallVector<mlir::func::CallOp> guards, maps;
      copy->walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_check_broadcast_v1") guards.push_back(call);
        if (call.getCallee().starts_with("__mdsl_native_checked_tensor_")) maps.push_back(call);
      });
      require(guards.size()==2 && maps.size()==2 && maps[0].getCallee()==maps[1].getCallee() &&
              guards[0].getOperand(3)!=guards[1].getOperand(3) &&
              guards[0].getOperand(4)!=guards[1].getOperand(4),
              "expected two independent projected sites with one implementation");
      // All four inputs dominate both pairs. Even a *consistent* replacement
      // at guard and map must fail the binding to the original source IDs.
      if (trial==0 || trial==2) guards[1]->setOperand(3,guards[0].getOperand(3));
      if (trial==1 || trial==2) maps[1]->setOperand(4,maps[0].getOperand(4));
      if (trial==3) {
        guards[1]->setOperand(4,guards[0].getOperand(4));
        maps[1]->setOperand(3,maps[0].getOperand(3));
      }
      if (trial==4) guards[1]->setOperand(2,guards[1].getOperand(1)); // wrong broadcast spec
      if (trial==5) maps[1]->setOperand(2,guards[1].getOperand(1));   // wrong retirement site
      if (trial==6) {
        // Project rows instead of columns. Both are legal dynamic indexing
        // maps but only the latter implements the requested broadcast<1>.
        unsigned changes=0;
        copy->walk([&](mlir::Operation *op) {
          if (op->getName().getStringRef()!="linalg.generic") return;
          auto parent=op->getParentOfType<mlir::func::FuncOp>();
          if (!parent || !parent.getName().starts_with("__mdsl_tensor_body_")) return;
          auto attrs=op->getAttrOfType<mlir::ArrayAttr>("indexing_maps");
          if (!attrs || attrs.size()!=3) return;
          auto rhs=mlir::dyn_cast<mlir::AffineMapAttr>(attrs[1]);
          if (!rhs || rhs.getValue().getNumDims()!=2 || rhs.getValue().getNumResults()!=1) return;
          mlir::Builder b(&context);
          auto rows=mlir::AffineMapAttr::get(mlir::AffineMap::get(2,0,{b.getAffineDimExpr(0)},&context));
          op->setAttr("indexing_maps",b.getArrayAttr({attrs[0],rows,attrs[2]}));
          ++changes;
        });
        require(changes==1,"missing projected RHS body");
      }
      require(mlir::succeeded(mlir::verify(*copy)),"projection probe must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error) &&
              error.starts_with("MLIR-native source frontier verification failed:")==(trial!=6),
              "substituted projection accepted or refused at wrong gate: "+error);
    }
    return;
  }
  if (mode=="--repeated-axis") {
    // The canonical three requested dimensions have equal meaning, but each
    // emitted getter must still consume a real immutable Value at this site.
    mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone();
    auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
    llvm::SmallVector<mlir::func::CallOp> getters;
    control.walk([&](mlir::func::CallOp c) {
      if (c.getCallee()=="__mdsl_native_extent_v1") getters.push_back(c);
    });
    require(getters.size()==3 && getters[0]->getBlock()==getters[2]->getBlock(),
            "missing repeated-axis getters at one checked read");
    for (unsigned i=1; i<3; ++i) {
      auto c=getters[i];
      c.getResult(0).replaceAllUsesWith(getters[0].getResult(0));
      c->setOperand(0,control.getArgument(0)); // session is !llvm.ptr, not a Value
    }
    require(mlir::succeeded(mlir::verify(*clone)),"orphan getter probe must remain valid MLIR");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "orphan opaque-pointer getters did not fail at the source frontier: "+error);
    return;
  }
  if (mode=="--closure") {
    llvm::SmallVector<mlir::func::CallOp> divides;
    graph->walk([&](mlir::func::CallOp op) {
      if (op.getCallee()=="__mdsl_native_checked_tensor_17") divides.push_back(op);
    });
    require(divides.size()==2,"missing scalar divisions");
    // The divisor parameter is a perfectly valid dominating f32. It cannot
    // substitute for the temperature loaded after the RMS publication.
    divides[1]->setOperand(4,divides[0].getOperand(4));
    require(mlir::succeeded(mlir::verify(*graph)),"invalid scalar divisor probe");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*graph),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "different dominating scalar replaced late snapshot");
    return;
  }
  if (mode=="--select") {
    for (unsigned trial=0;trial<2;++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> copy=graph->clone();
      unsigned changes=0;
      if (!trial) {
        copy->walk([&](mlir::func::CallOp c) {
          if (c.getCallee().starts_with("__mdsl_native_checked_tensor_") && c.getNumOperands()==8) {
            c->setOperand(5,c.getOperand(6)); // true and false are both opaque Value handles
            ++changes;
          }
        });
      } else {
        copy->walk([&](mlir::arith::CmpFOp cmp) {
          if (cmp.getPredicate()==mlir::arith::CmpFPredicate::UNE) {
            cmp.setPredicate(mlir::arith::CmpFPredicate::ONE);
            ++changes;
          }
        });
      }
      require(changes==(trial ? 1u : 6u) && mlir::succeeded(mlir::verify(*copy)),
              "invalid conditional tensor probe");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*copy),error),
              "mismatched selection arm or NaN law accepted");
      if (!trial)
        require(error.starts_with("MLIR-native source frontier verification failed:"),
                "select-arm substitution reached structural comparison: "+error);
    }
    return;
  }
  if (mode=="--reindex") {
    // Replace the nonadjacent swap by the identity. All extents are dynamic,
    // so a legal MLIR permutation is not necessarily the requested one.
    unsigned changed=0;
    graph->walk([&](mlir::Operation *op) {
      if (op->getName().getStringRef()!="linalg.transpose") return;
      auto axes=op->getAttrOfType<mlir::DenseI64ArrayAttr>("permutation");
      if (axes && axes.size()==6) {
        op->setAttr("permutation",mlir::Builder(&context).getDenseI64ArrayAttr({0,1,2,3,4,5}));
        ++changed;
      }
    });
    require(changed==1 && mlir::succeeded(mlir::verify(*graph)),"invalid axis probe");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*graph),error),
            "unrequested permutation accepted");
    return;
  }
  if (mode=="--reuse") {
    const auto fresh=cg::ClosedHostOptimization::None;
    auto baseline=cg::MlirNativeRegion::issue(e,fresh,false,error);
    require(bool(baseline),error);
    require(!cg::verifyMlirNativeRegionProposal(e,fresh,native->structuredRegion(),error),
            "fresh plan accepted a consuming graph");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,baseline->structuredRegion(),error),
            "consuming plan accepted a fresh graph");
    llvm::SmallVector<mlir::func::CallOp> sites;
    graph->walk([&](mlir::func::CallOp op) {
      if (op.getCallee().starts_with("__mdsl_native_checked_tensor_")) sites.push_back(op);
    });
    require(sites.size()==3 && !sites[0].getCallee().ends_with("_lhs") &&
            sites[1].getCallee().ends_with("_lhs"),"last-use assignment");
    // Both are !llvm.ptr, but the second difference consumed Y at frontier 7.
    sites[2]->setOperand(3,sites[1].getOperand(3));
    require(mlir::succeeded(mlir::verify(*graph)),"stale use must remain legal MLIR");
    require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*graph),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "consumed value substituted for the live difference: "+error);
    return;
  }
  if (mode=="--general") {
    // Projection-only and composed proposals use the same guard and axes.
    // The composed graph takes the difference at the subsequent self-map;
    // neither graph can serve as the other's storage authorization.
    const auto proj=cg::ClosedHostOptimization::ProjectBroadcast;
    const auto both=cg::ClosedHostOptimization::ProjectThenReuse;
    auto projected=cg::MlirNativeRegion::issue(e,proj,false,error);
    require(bool(projected),error);
    auto combined=cg::MlirNativeRegion::issue(e,both,false,error);
    require(bool(combined),error);
    require(cg::verifyMlirNativeRegionProposal(e,both,combined->structuredRegion(),error),error);
    require(cg::verifyMlirNativeRegionProposal(e,proj,projected->structuredRegion(),error),error);
    require(!cg::verifyMlirNativeRegionProposal(e,proj,combined->structuredRegion(),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "projection accepted an unrequested private take");
    require(!cg::verifyMlirNativeRegionProposal(e,both,projected->structuredRegion(),error) &&
            error.starts_with("MLIR-native source frontier verification failed:"),
            "composition accepted a missing private take");
    // A well-typed, dominating pointer need not denote a still-live value.
    // Retarget the reduction to the difference already taken by the square.
    auto stale = mlir::parseSourceString<mlir::ModuleOp>(combined->structuredRegion(), &context);
    require(bool(stale), "invalid combined control");
    llvm::SmallVector<mlir::func::CallOp> maps;
    stale->walk([&](mlir::func::CallOp op) {
      if (op.getCallee().starts_with("__mdsl_native_checked_tensor_")) maps.push_back(op);
    });
    require(maps.size()==5 && maps[2].getCallee().ends_with("_self"), "missing composed take");
    maps[3]->setOperand(3, maps[2].getOperand(3));
    require(mlir::succeeded(mlir::verify(*stale)), "composed stale use must be valid MLIR");
    require(!cg::verifyMlirNativeRegionProposal(e,both,cr::printModule(*stale),error) &&
            error.find("tensor still live after consuming map")!=std::string::npos,
            "wrong composed take verification: "+error);
    for (unsigned trial=0; trial<3; ++trial) {
      mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone();
      llvm::SmallVector<mlir::func::CallOp> sites;
      clone->walk([&](mlir::func::CallOp op) {
        if (op.getCallee().starts_with("__mdsl_native_checked_tensor_")) sites.push_back(op);
      });
      require(sites.size()==6,"unseen projection tensor sites");
      if (trial==0) {
        // Opaque Value pointers are not permission to bind a different shape.
        sites[0]->setOperand(3,sites[0].getOperand(4));
      } else if (trial==1) {
        // A simultaneous swap of two equal-typed bodies and checks.
        auto a=sites[2].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        auto b=sites[3].getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        auto ref=a.getValueAttr(), callee=sites[2].getCalleeAttr();
        a.setValueAttr(b.getValueAttr()); b.setValueAttr(ref);
        sites[2].setCalleeAttr(sites[3].getCalleeAttr()); sites[3].setCalleeAttr(callee);
      } else {
        unsigned changed=0;
        clone->walk([&](mlir::arith::SubFOp sub) {
          sub->setOperand(1,sub.getLhs()); ++changed;
        });
        require(changed==1,"missing structured difference");
      }
      require(mlir::succeeded(mlir::verify(*clone)),"probe is not valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:")== (trial!=2),
              "general substitution accepted or refused at wrong gate: "+error);
    }
    return;
  }
  if (mode=="--view2") {
    require(e.hasMatrixViewParameter(),"missing sealed matrix view");
    for (auto symbol : {"__mdsl_native_read_v1", "__mdsl_native_publish_v1", "__mdsl_native_observe_v1"}) {
      mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone();
      auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
      llvm::SmallVector<mlir::func::CallOp> calls;
      control.walk([&](mlir::func::CallOp call) {
        if (call.getCallee()==symbol) calls.push_back(call);
      });
      require(calls.size()==2,"both matrix spellings must use the checked matrix ABI");
      // The same mathematical type and the same !llvm.ptr ABI do not make
      // two descriptors interchangeable, even when they can alias at runtime.
      unsigned index = calls.front().getCallee()=="__mdsl_native_publish_v1" ? 3 : 2;
      require(calls[0].getOperand(index)!=calls[1].getOperand(index),"missing distinct matrix bindings");
      calls[1]->setOperand(index,calls[0].getOperand(index));
      require(mlir::succeeded(mlir::verify(*clone)),"matrix binding probe must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "matrix descriptor substitution was not refused at source frontier: "+error);
    }
    return;
  }
  if (mode=="--snapshot") {
    for (unsigned which : {0u,1u,2u,3u,4u}) {
      mlir::OwningOpRef<mlir::ModuleOp> clone=graph->clone();
      auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
      llvm::SmallVector<mlir::func::CallOp> reads;
      mlir::func::CallOp add;
      control.walk([&](mlir::func::CallOp call) {
        if (call.getCallee()=="__mdsl_native_read_scalar_v1") reads.push_back(call);
        if (call.getCallee()=="__mdsl_native_checked_scalar_add_v1") add=call;
      });
      require(reads.size()==3 && add,"missing scalar snapshot sites");
      // The three resources may alias. No equivalence or permission to elide
      // any late validation follows from equal types or observed addresses.
      if (which==0) reads[1]->setOperand(2,reads[0].getOperand(2));
      if (which==1) reads[1]->setOperand(3,reads[0].getOperand(3));
      if (which==2) add->setOperand(4,add.getOperand(3));
      if (which==3) reads[2]->setOperand(2,reads[1].getOperand(2));
      if (which==4) {
        // Rebind both ends consistently. Pointer agreement is insufficient:
        // each immutable snapshot has its own compiler-assigned result slot.
        auto *next=reads[1]->getBlock()->getNextNode();
        auto load=mlir::dyn_cast<mlir::LLVM::LoadOp>(next->front());
        require(load && load.getAddr()==reads[1].getOperand(3),"missing success load for late read");
        reads[1]->setOperand(3,reads[0].getOperand(3));
        load->setOperand(0,reads[0].getOperand(3));
      }
      require(mlir::succeeded(mlir::verify(*clone)),"snapshot probe must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "snapshot was not refused at the source frontier: "+error);
    }
    return;
  }
  if (mode=="--dense") {
    for (unsigned which : {0u,1u,2u}) {
      mlir::OwningOpRef<mlir::ModuleOp> clone=graph->clone();
      auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
      mlir::func::CallOp product,scale,add,mul;
      control.walk([&](mlir::func::CallOp c) {
        if (c.getCallee()=="__mdsl_native_checked_rank3_mul_vv_v1") product=c;
        if (c.getCallee()=="__mdsl_native_checked_rank3_mul_vs_v1") scale=c;
        if (c.getCallee()=="__mdsl_native_checked_matrix_add_vv_v1") add=c;
        if (c.getCallee()=="__mdsl_native_checked_matrix_mul_vs_v1") mul=c;
      });
      require(product && scale && add && mul,"absent dense recipe");
      // Opaque handles allow well-typed rank confusion; identical f32 types
      // also allow the original parameter to replace the rank-three fold.
      if (which==0) add->setOperand(4,product.getOperand(4));
      if (which==1) mul->setOperand(4,scale.getOperand(4));
      if (which==2) mul->setOperand(3,add.getOperand(3));
      require(mlir::succeeded(mlir::verify(*clone)),"dense substitution must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "dense value substitution did not fail at its source frontier: "+error);
    }
    return;
  }
  if (mode=="--matrix") {
    for (unsigned which : {0u,1u,2u}) {
      mlir::OwningOpRef<mlir::ModuleOp> clone=graph->clone();
      auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
      mlir::func::CallOp bias,square,sum;
      control.walk([&](mlir::func::CallOp c) {
        if (c.getCallee()=="__mdsl_native_checked_matrix_add_vs_v1") bias=c;
        if (c.getCallee()=="__mdsl_native_checked_matrix_mul_vv_v1") square=c;
        if (c.getCallee()=="__mdsl_native_checked_matrix_sum_v1") sum=c;
      });
      require(bias && square && sum && square.getOperand(3)==square.getOperand(4),
              "absent matrix bias/square/sum source flow");
      // All three pointer substitutions are well typed in LLVM/MLIR. None
      // has the value, ordering, or scalar result ownership of this source.
      if (which==0) square->setOperand(4,bias.getOperand(3)); // unbiased GEMM product
      if (which==1) sum->setOperand(3,square.getOperand(3)); // biased but unsquared
      if (which==2) sum->setOperand(4,bias.getOperand(5)); // pointer to a Value, not float
      require(mlir::succeeded(mlir::verify(*clone)),"matrix proposal probe must remain valid MLIR");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              "matrix substitution did not fail at exact source frontier: "+error);
    }
    return;
  }
  if (mode=="--rank3") {
    auto challenge = [&](const char *label,auto mutation) {
      mlir::OwningOpRef<mlir::ModuleOp> clone=graph->clone();
      auto control=clone->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_control_v1");
      require(bool(control),"missing native control");
      llvm::SmallVector<mlir::func::CallOp> axes;
      mlir::func::CallOp add,sum;
      control.walk([&](mlir::func::CallOp c) {
        if (c.getCallee()=="__mdsl_native_extent_v1") axes.push_back(c);
        if (c.getCallee()=="__mdsl_native_checked_rank3_add_v1") add=c;
        if (c.getCallee()=="__mdsl_native_checked_rank3_sum_v1") sum=c;
      });
      require(axes.size()==3 && add && sum,"missing checked rank-three source sites");
      mutation(axes,add,sum);
      require(mlir::succeeded(mlir::verify(*clone)),std::string(label)+": invalid MLIR mutation");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:"),
              std::string(label)+": wrong refusal gate: "+error);
    };
    challenge("confuse axes with equal runtime extents",[](auto &axes,auto,auto) {
      axes[2]->setOperand(1,axes[1].getOperand(1));
    });
    challenge("use pre-publication snapshot instead of late tensor",[](auto &,auto add,auto sum) {
      sum->setOperand(3,add.getOperand(3));
    });
    challenge("reuse output slot instead of private scalar storage",[](auto &,auto add,auto sum) {
      sum->setOperand(4,add.getOperand(5));
    });
    return;
  }
  if (mode=="--vector") {
    auto challenge = [&](const char *label, bool frontier, auto mutation) {
      mlir::OwningOpRef<mlir::ModuleOp> clone = graph->clone();
      llvm::SmallVector<mlir::func::CallOp> sites;
      clone->walk([&](mlir::func::CallOp op) {
        if (op.getCallee().starts_with("__mdsl_native_checked_vector_")) sites.push_back(op);
      });
      require(sites.size()==4 && sites[0].getCallee().ends_with("_add_vv_v1") &&
              sites[1].getCallee().ends_with("_mul_vv_v1") && sites[2].getCallee().ends_with("_mul_vs_v1") &&
              sites[3].getCallee().ends_with("_sum_v1"), "missing source-selected vector form");
      mutation(*clone,sites);
      require(mlir::succeeded(mlir::verify(*clone)),std::string(label)+": invalid MLIR mutation");
      require(!cg::verifyMlirNativeRegionProposal(e,opt,cr::printModule(*clone),error) &&
              error.starts_with("MLIR-native source frontier verification failed:")==frontier,
              std::string(label)+": wrong acceptance/gate: "+error);
    };
    challenge("commuted source inputs",true,[](auto, auto &ops) {
      auto a=ops[0].getOperand(3), b=ops[0].getOperand(4);
      ops[0]->setOperand(3,b); ops[0]->setOperand(4,a);
    });
    challenge("matched callee and mathematical reference swapped across VV sites",true,[](auto, auto &ops) {
      // Both signatures and the whole-graph count of each recipe stay correct.
      mlir::func::CallOp add=ops[0], mul=ops[1];
      auto a=add.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      auto m=mul.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      auto addRef=a.getValueAttr(), addCallee=add.getCalleeAttr();
      a.setValueAttr(m.getValueAttr()); m.setValueAttr(addRef);
      add.setCalleeAttr(mul.getCalleeAttr()); mul.setCalleeAttr(addCallee);
    });
    challenge("unused duplicate mathematical reference",true,[](auto, auto &ops) {
      mlir::func::CallOp call=ops[0];
      auto ref=call.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      mlir::OpBuilder b(ref.getOperation());
      b.clone(*ref.getOperation());
    });
    challenge("pre-publication vector substituted for late read",true,[](auto, auto &ops) {
      ops[1]->setOperand(4,ops[0].getOperand(3));
    });
    challenge("shared private map output slot",true,[](auto, auto &ops) {
      ops[1]->setOperand(5,ops[0].getOperand(5));
    });
    challenge("stale pre-map vector for sum",true,[](auto, auto &ops) {
      ops[3]->setOperand(3,ops[0].getOperand(3));
    });
    challenge("different issued map result for sum",true,[](auto, auto &ops) {
      // w is the dominating VV product, not v=mul_vs(w,scale).
      ops[3]->setOperand(3,ops[2].getOperand(3));
    });
    challenge("negated reduction initial zero",false,[](mlir::ModuleOp module, auto &) {
      auto fn=module.lookupSymbol<mlir::func::FuncOp>("__matcore_strict_vector_sum_f32_v1");
      require(bool(fn),"missing sum definition");
      unsigned changed=0;
      fn.walk([&](mlir::arith::ConstantOp c) {
        if (c.getType().isF32()) {
          c->setAttr("value",mlir::Builder(c.getContext()).getF32FloatAttr(-0.0F)); ++changed;
        }
      });
      require(changed==1,"unexpected sum initializer");
    });
    return;
  }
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
    if (argc!=2 && !(argc==3 && (std::string(argv[2])=="--vector" || std::string(argv[2])=="--rank3" ||
                                 std::string(argv[2])=="--matrix" || std::string(argv[2])=="--dense" ||
                                 std::string(argv[2])=="--snapshot" || std::string(argv[2])=="--view2" ||
                                 std::string(argv[2])=="--reuse" || std::string(argv[2])=="--project" ||
                                 std::string(argv[2])=="--retire" || std::string(argv[2])=="--borrow" || std::string(argv[2])=="--project-chain" ||
                                 std::string(argv[2])=="--bridge" ||
                                 std::string(argv[2])=="--map-sum" || std::string(argv[2])=="--map-pair" ||
                                 std::string(argv[2])=="--scalar-chain" || std::string(argv[2])=="--root-maps" || std::string(argv[2])=="--map-chain" || std::string(argv[2])=="--general"))) return 2;
    const auto source=std::filesystem::absolute(argv[1]);
    run(source,argc==3 ? argv[2] : "");
    if (argc==3 && std::string(argv[2])=="--borrow")
      run(source.parent_path()/"borrow_chain.mdsl","--loan-chain");
    if (argc==3 && std::string(argv[2])=="--general")
      run(source.parent_path()/"general_unseen_reindex.mdsl","--reindex");
    if (argc==3 && std::string(argv[2])=="--general")
      run(source.parent_path()/"general_unseen_select.mdsl","--select");
    if (argc==3 && std::string(argv[2])=="--general")
      run(source.parent_path()/"general_unseen_scalar.mdsl","--closure");
    if (argc==3 && std::string(argv[2])=="--general") {
      dr::Staging fixture(std::filesystem::temp_directory_path());
      const auto project=fixture.path/"project.mdsl";
      dr::write(project,R"(#include <matcore/region.h>
namespace m=matcore::mdsl;
using M=m::tensor_view<float,2>;
using V=m::tensor_view<float,1>;
MATCORE_REGION m::Result pipeline(M A,M B,V X,V Y,M P,M Q) noexcept {
  auto a=m::read(A,2,3);
  auto b=m::read(B,2,3);
  auto x=m::read(X,3);
  auto y=m::read(Y,3);
  auto u=m::broadcast<1>(x,a,m::Numerics::strict_f32);
  auto p=m::div(a,u,m::Numerics::strict_f32);
  auto v=m::broadcast<1>(y,b,m::Numerics::strict_f32);
  auto q=m::div(b,v,m::Numerics::strict_f32);
  m::publish(p,P);
  m::publish(q,Q);
  return m::complete();
}
)");
      run(project,"--project");
    }
    if (argc==3 && std::string(argv[2])=="--rank3")
      run(source.parent_path()/"rank3_repeated_axis.mdsl","--repeated-axis");
    return 0;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
