#include "MatcoreCpuScalarCandidate.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <string_view>

namespace cpu=matcore::mdslc::cpu_candidate;
using V=cpu::StrictVectorPrimitiveV1;
using P=cpu::StrictScalarPrimitiveV1;
struct Case {
  V kind;
  unsigned rank;
  P arithmetic;
  bool scalar;
  const char *bridge;
  const char *method;
};
constexpr Case cases[]={
    {V::AddMatrixVV,2,P::Add,false,"matrix_add_vv","matrixAdd"},
    {V::MulMatrixVS,2,P::Mul,true,"matrix_mul_vs","matrixMul"},
    {V::AddRank3VS,3,P::Add,true,"rank3_add_vs","addRank3"},
    {V::MulRank3VV,3,P::Mul,false,"rank3_mul_vv","mulRank3"},
    {V::MulRank3VS,3,P::Mul,true,"rank3_mul_vs","mulRank3"}};
static_assert(std::size(cases)==std::size(cpu::kStrictDensePrimitivesV1));

int main() {
  mlir::MLIRContext ctx;
  unsigned failures=0;
  auto check=[&](bool ok,llvm::StringRef why) {
    if (!ok) { ++failures; llvm::errs()<<"FAIL: "<<why<<"\n"; }
  };
  check(!cpu::strictVectorRecipeV1(static_cast<V>(cpu::kStrictVectorPrimitiveCountV1)),
        "out-of-range recipe must not acquire a slot");
  for (std::size_t i=0;i<std::size(cases);++i) {
    const auto &[v,rank,op,scalar,bridge,method]=cases[i];
    const auto *recipe=cpu::strictVectorRecipeV1(v);
    const auto symbol=std::string("__matcore_strict_")+bridge+"_f32_v1";
    std::string stage=bridge;
    std::replace(stage.begin(),stage.end(),'_','-');
    check(v==cpu::kStrictDensePrimitivesV1[i] && recipe && recipe->rank==rank &&
          recipe->arithmetic==op && !recipe->reduction && recipe->scalar_rhs==scalar &&
          std::string_view(recipe->bridge)==bridge && std::string_view(recipe->method)==method &&
          cpu::strictVectorSymbolV1(v)==symbol && cpu::strictVectorStageV1(v)==stage+".ll",
          "dense recipe, ABI and stage binding");
    std::string error;
    auto seed=cpu::RegionStrictVectorOutlineV1::seed(ctx,v);
    check(seed && cpu::verifyStrictVectorStructuredV1(*seed,v,error),"exact dense seed");
    if (!seed) continue;
    auto fn=*seed->getOps<mlir::func::FuncOp>().begin();
    auto generic=*fn.front().getOps<mlir::linalg::GenericOp>().begin();
    auto maps=generic.getIndexingMapsArray();
    check(fn.getNumArguments()==3 && fn.getArgument(1).getType().isF32()==scalar &&
          generic.getIteratorTypesArray().size()==rank && maps.size()==3 &&
          maps[0].isIdentity() && maps[2].isIdentity() &&
          (scalar ? maps[1].getNumResults()==0 : maps[1].isIdentity()),
          "dense tensor axes and scalar projection");
    // Even for a commutative arithmetic trait the transported operand order
    // must match the source. Both region arguments are plain f32 values.
    auto &body=generic.getRegion().front().front();
    auto lhs=body.getOperand(0);
    body.setOperand(0,body.getOperand(1));
    body.setOperand(1,lhs);
    check(mlir::succeeded(mlir::verify(*seed)) && !cpu::verifyStrictVectorStructuredV1(*seed,v,error),
          "commuted dense body must be refused");
    for (bool asan:{false,true}) {
      auto artifact=cpu::issueStrictVectorArtifactV1(ctx,v,asan);
      check(bool(artifact),artifact.error);
      if (!artifact) continue;
      llvm::StringRef buf=artifact.bufferized_ir,scf=artifact.scheduled_ir,ir=artifact.llvm_ir;
      check(buf.contains(rank==2?"memref<?x?xf32>":"memref<?x?x?xf32>") &&
            !buf.contains("memref.alloc") && !buf.contains("memref.copy") && !scf.contains("collapse_shape"),
            "One-Shot preserves dense axes and caller-owned destination");
      check(scf.count("scf.for")==rank && scf.count("memref.load")==unsigned(scalar?1:2) &&
            scf.count("memref.store")==1 && scf.count(op==P::Add?"arith.addf":"arith.mulf")==1,
            "strict nested coordinate arithmetic");
      check(ir.contains(symbol) && ir.contains("_mlir_ciface_"+symbol) && ir.contains("ret void") &&
            !ir.contains("llvm.fma") && !ir.contains("malloc") && ir.contains("sanitize_address")==asan,
            "private core and wrapper LLVM instrumentation intent");
      if (asan) continue;
      auto loops=mlir::parseSourceString<mlir::ModuleOp>(scf,&ctx);
      check(loops && cpu::verifyStrictRankedLoopFootprintV1(*loops,v,error),"issued dense loops");
      if (!loops) continue;
      mlir::memref::StoreOp store;
      loops->walk([&](mlir::memref::StoreOp s){store=s;});
      if (!store || store.getIndices().size()!=rank) {check(false,"missing ranked write");continue;}
      // Keep a well-typed store, but reuse the first axis as the last.
      store->setOperand(store->getNumOperands()-1,store.getIndices().front());
      check(mlir::succeeded(mlir::verify(*loops)) &&
            !cpu::verifyStrictRankedLoopFootprintV1(*loops,v,error),
            "incorrect output coordinate must not preserve the loop proof");
    }
  }
  return failures!=0;
}
