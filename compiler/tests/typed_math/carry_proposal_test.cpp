// Exercise the exact issuer pass before and after the SCF rewrite. None of
// the copied bodies here can be linked or used to construct a native issue.
#include "DriverSupport.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/codegen/GeneralTensor.h"
#include "../../lib/mlir/StrictReductionCarry.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

using namespace matcore::mdslc;
namespace {
namespace cpu = cpu_candidate;
namespace cg = codegen;
namespace abi = cg::tensor::abi;
using Opt = cg::ClosedHostOptimization;
using namespace mlir;

void require(bool ok, const std::string &why) {
  if (!ok) throw std::runtime_error(why);
}

void change(func::FuncOp fn, unsigned trial, bool carried) {
  arith::ConstantFloatOp zero;
  arith::MulFOp mul;
  arith::AddFOp add;
  memref::LoadOp input;
  memref::StoreOp store;
  scf::ForOp reduction;
  fn.walk([&](Operation *op) {
    if (auto seed = dyn_cast<arith::ConstantFloatOp>(op)) zero = seed;
    if (auto m = dyn_cast<arith::MulFOp>(op)) mul = m;
    if (auto a = dyn_cast<arith::AddFOp>(op)) add = a;
    if (auto read = dyn_cast<memref::LoadOp>(op); read && read.getMemRef()==fn.getArgument(0)) input=read;
    if (auto write = dyn_cast<memref::StoreOp>(op)) store=write;
  });
  require(zero && mul && add && input && store, "incomplete contraction fixture");
  reduction=add->getParentOfType<scf::ForOp>();
  require(reduction && reduction.getNumResults()==unsigned(carried), "wrong reduction control");
  auto swap=[](Operation *op,unsigned a,unsigned b) {
    auto v=op->getOperand(a);
    op->setOperand(a,op->getOperand(b));
    op->setOperand(b,v);
  };
  switch (trial) {
  case 0: zero->setAttr("value",Builder(fn.getContext()).getF32FloatAttr(-0.0f)); break;
  case 1: swap(mul,0,1); break;
  case 2: swap(add,0,1); break;
  case 3: add.setFastmath(arith::FastMathFlags::reassoc); break;
  case 4: mul.setFastmath(arith::FastMathFlags::contract); break;
  case 5: swap(input,1,2); break;
  case 6: swap(store,2,3); break;
  case 7: reduction->setOperand(0,reduction.getStep()); break;
  case 8: store->setOperand(0,zero.getResult()); break;
  case 9: {
    auto parent=reduction->getParentOfType<scf::ForOp>();
    require(bool(parent),"expected outer loop");
    reduction->setOperand(1,parent.getUpperBound());
    break;
  }
  case 10: {
    OpBuilder b(input);
    b.clone(*input);
    break;
  }
  case 11:
    if (carried) reduction.getBody()->getTerminator()->setOperand(0,mul.getResult());
    else add->setOperand(0,zero.getResult());
    break;
  default: throw std::runtime_error("unknown adversarial change");
  }
}

void run(const std::filesystem::path &source) {
  const auto sdk=driver::Installation::pinnedBuildTreeForTesting();
  auto options=sdk.options(source,{});
  options.region_library=true;
  auto input=frontend::admitExperimentalRegionHost(options,source.parent_path().string(),
      {sdk.public_header.path.string(),sdk.storage_header.path.string()},"pipeline");
  require(bool(input),input.error);
  const auto &e=*input.evidence;
  std::string error;
  auto base=cg::MlirNativeRegion::issue(e,Opt::None,false,error);
  require(bool(base),error);
  auto carry=cg::MlirNativeRegion::issue(e,Opt::CarryReductions,false,error);
  require(bool(carry),error);
  require(base->structuredRegion()==carry->structuredRegion() &&
          base->controlLLVM()==carry->controlLLVM() &&
          base->generalLeaf().bufferized_ir==carry->generalLeaf().bufferized_ir &&
          base->identity()!=carry->identity() && base->mathLLVM()!=carry->mathLLVM() &&
          base->carriedReductions().empty() && carry->carriedReductions()=="3,6,7,8,12,13",
          "carry schedule did not isolate the reduction leaves");
  require(!base->matches(e,Opt::CarryReductions,error) && !carry->matches(e,Opt::None,error),
          "wrong private schedule accepted for compilation");

  MLIRContext ctx;
  auto seed=cpu::RegionStrictOutlineV1::seed(ctx);
  require(bool(seed.structured),seed.error);
  ctx.loadDialect<scf::SCFDialect,memref::MemRefDialect>();
  const cg::tensor::Recipe contract{abi::tensorSpec(abi::TensorOp::Contract,3,2,1,1)};
  for (bool changed : {false,true}) {
    auto &a=changed ? carry->generalLeaf() : base->generalLeaf();
    auto body=parseSourceString<ModuleOp>(a.scheduled_ir,&ctx);
    require(bool(body),"scheduled module could not be reparsed");
    auto get=[&](ModuleOp module) {
      return module.lookupSymbol<func::FuncOp>(cg::tensor::name(contract));
    };
    auto fn=get(*body);
    require(bool(fn),"missing contraction");
    auto validate=[&](func::FuncOp copy) {
      auto check=changed ? cpu::verifyCarriedReduction : cpu::carryStrictReduction;
      return check(copy,{0,3,1},{2,3},error);
    };
    for (unsigned i=0;i<12;++i) {
      OwningOpRef<ModuleOp> copy=body->clone();
      auto test=get(*copy);
      change(test,i,changed);
      require(succeeded(verify(*copy)),"invalid mutation "+std::to_string(i));
      require(!validate(test) && !error.empty(),"unrejected loop substitution "+std::to_string(i));
    }
    require(validate(fn) && succeeded(verify(*body)),error);
    require(!cpu::verifyCarriedReduction(fn,{0,1,3},{2,3},error),
            "valid shape substituted the wrong reduction axis");
  }

  cg::tensor::Recipe max{abi::tensorSpec(abi::TensorOp::MaxAxis,3,0,1)};
  for (bool mixed : {false,true}) {
    cg::tensor::Recipes recipes{{max,{1}}};
    if (mixed) {
      recipes.emplace(contract,std::vector<std::uint64_t>{2});
      cg::tensor::Recipe take{abi::tensorSpec(abi::TensorOp::Add,2,2),cg::tensor::Destination::LastLhs};
      recipes.emplace(take,std::vector<std::uint64_t>{3});
    }
    OwningOpRef<ModuleOp> body=ModuleOp::create(UnknownLoc::get(&ctx));
    require(cg::tensor::seed(*body,recipes,error),error);
    auto denied=cg::tensor::lower(*body,recipes,false,cg::tensor::OutlineSchedule::Carry);
    require(!denied && denied.error.find("carry-reductions")!=std::string::npos,
            "vacuous or combined private schedule accepted: "+denied.error);
  }

  // A fused binary pair is neither a mapped reduction nor an input
  // projection. An independently eligible contraction must not let it
  // pass a carry-only plan, even when the pair uses fresh storage.
  const auto pair=abi::tensorSpec(abi::TensorOp::MapPair,3,3,1,2);
  for (auto spec : {pair,abi::projectedFusionSpec(pair,2,1)}) {
    cg::tensor::Recipes recipes{{contract,{2}},{cg::tensor::Recipe{spec},{3}}};
    OwningOpRef<ModuleOp> body=ModuleOp::create(UnknownLoc::get(&ctx));
    require(cg::tensor::seed(*body,recipes,error),error);
    auto denied=cg::tensor::lower(*body,recipes,false,cg::tensor::OutlineSchedule::Carry);
    require(!denied && denied.error.find("fresh standalone recipes")!=std::string::npos,
            "cross-schedule map pair accepted or failed elsewhere: "+denied.error);
  }

  // A legitimate interchange site must not authorize unrelated schedules
  // hidden elsewhere in the module. These private mixtures cannot be
  // requested by the source driver.
  using cg::tensor::Destination;
  using cg::tensor::Recipe;
  const Recipe axis{abi::tensorSpec(abi::TensorOp::MappedSumAxis,3,3,0,2)};
  const auto add=abi::tensorSpec(abi::TensorOp::Add,2,2);
  for (Recipe other : {Recipe{add,Destination::LastLhs}, Recipe{add,Destination::LastSelf},
                       Recipe{abi::tensorSpec(abi::TensorOp::Add,3,2,1,128)}}) {
    cg::tensor::Recipes recipes{{axis,{2}},{other,{3}}};
    OwningOpRef<ModuleOp> body=ModuleOp::create(UnknownLoc::get(&ctx));
    require(cg::tensor::seed(*body,recipes,error),error);
    auto denied=cg::tensor::lower(*body,recipes,false,cg::tensor::OutlineSchedule::Input);
    require(!denied && denied.error.find("requires fresh recipes")!=std::string::npos,
            "incompatible mapped traversal accepted or failed elsewhere: "+denied.error);
  }
}
} // namespace

int main(int argc,char **argv) {
  try {
    require(argc==2,"expected the checked shared tensor fixture");
    run(argv[1]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
