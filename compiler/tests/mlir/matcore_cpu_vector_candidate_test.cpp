#include "MatcoreCpuScalarCandidate.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

namespace cpu=matcore::mdslc::cpu_candidate;
using V=cpu::StrictVectorPrimitiveV1;
int main() {
  mlir::MLIRContext ctx;
  unsigned checks=0,bad=0;
  auto check=[&](bool value,llvm::StringRef why){ ++checks; if (!value) { ++bad; llvm::errs()<<"FAIL: "<<why<<"\n"; } };
  for (auto v : cpu::kStrictVectorPrimitivesV1) {
    const bool sum=v==V::Sum, scalar=v==V::AddVS || v==V::MulVS, mul=v==V::MulVV || v==V::MulVS;
    auto m=cpu::RegionStrictVectorOutlineV1::seed(ctx,v);
    std::string e;
    check(m && cpu::verifyStrictVectorStructuredV1(*m,v,e),"canonical structured program");
    if (!m) continue;
    auto f=*m->getOps<mlir::func::FuncOp>().begin();
    auto g=*f.front().getOps<mlir::linalg::GenericOp>().begin();
    check(f.getNumArguments()==(sum?1u:3u) && f.getResultTypes()[0].isF32()==sum,"true SSA/DPS destination");
    check(g.getIteratorTypesArray().size()==1 && g.getIteratorTypesArray().front()==
        (sum?mlir::utils::IteratorType::reduction:mlir::utils::IteratorType::parallel),"sole full-coordinate iterator");
    auto maps=g.getIndexingMapsArray();
    check(maps[0].isIdentity() && (sum ? maps[1].getNumResults()==0 :
        maps[2].isIdentity() && (scalar ? (f.getArgument(1).getType().isF32() && maps[1].getNumResults()==0) :
                                         maps[1].isIdentity())),"vector and scalar RHS are distinct");
    // Still type-correct: swap operands even for Add/Mul. Commutativity must
    // not erase actual source operand identity, e.g. under NaN propagation.
    auto &op=g.getRegion().front().front();
    auto x=op.getOperand(0), y=op.getOperand(1);
    op.setOperand(0,y); op.setOperand(1,x);
    check(mlir::succeeded(mlir::verify(*m)) && !cpu::verifyStrictVectorStructuredV1(*m,v,e),"swapped operands rejected");
    for (bool asan : {false,true}) {
      auto a=cpu::issueStrictVectorArtifactV1(ctx,v,asan); check(bool(a),a.error);
      if (!a) continue;
      llvm::StringRef ir=a.llvm_ir, buf=a.bufferized_ir;
      check(ir.contains("_mlir_ciface_") && ir.contains("sanitize_address")==asan &&
          ir.contains("fadd float")==!mul && ir.contains("fmul float")==mul && !ir.contains("llvm.fma"),
          "strict arithmetic, wrapper and sanitizer intent");
      check(buf.contains("memref.alloca")==sum && !buf.contains("memref.alloc(") &&
          !buf.contains("memref.copy") && !ir.contains("malloc") && !ir.contains("memcpy"),
          "only ordered scalar reduction may own one fixed f32 slot");
      check(ir.contains("ret float")==sum && ir.contains("ret void")==!sum,"no fake scalar descriptor/boxed value");
    }
  }
  llvm::outs()<<checks<<" vector recipe checks; "<<bad<<" failures\n";
  return bad!=0;
}
