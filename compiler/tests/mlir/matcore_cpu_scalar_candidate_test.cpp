#include "MatcoreCpuScalarCandidate.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

namespace cpu=matcore::mdslc::cpu_candidate;
using P=cpu::StrictScalarPrimitiveV1;
int main() {
  mlir::MLIRContext context; unsigned checked=0, failures=0;
  auto require=[&](bool ok,llvm::StringRef label) { ++checked;
    if (!ok) { ++failures; llvm::errs()<<"FAIL: "<<label<<"\n"; } };
  for (auto kind : {P::Dot,P::Mul,P::Add}) {
    std::string error;
    auto seed=cpu::RegionStrictScalarOutlineV1::seed(context,kind);
    require(seed && cpu::verifyStrictScalarStructuredV1(*seed,kind,error),"canonical seed");
    if (!seed) continue;
    auto fn=*seed->getOps<mlir::func::FuncOp>().begin();
    require(fn.getArgumentTypes().size()==2 && fn.getNumResults()==1 && fn.getResultTypes()[0].isF32(),"f32 SSA result");
    if (kind==P::Dot) {
      auto dot=*fn.front().getOps<mlir::linalg::DotOp>().begin();
      dot->setOperand(1,fn.getArgument(0));
    } else {
      auto ret=mlir::cast<mlir::func::ReturnOp>(fn.front().getTerminator());
      ret.setOperand(0,fn.getArgument(0));
    }
    require(mlir::succeeded(mlir::verify(*seed)) && !cpu::verifyStrictScalarStructuredV1(*seed,kind,error),
            "well-typed operand/result substitution refused");
    for (bool asan : {false,true}) {
      auto artifact=cpu::issueStrictScalarArtifactV1(context,kind,asan);
      require(bool(artifact),artifact.error);
      if (!artifact) continue;
      llvm::StringRef ir=artifact.llvm_ir;
      require(ir.contains("define float @") && ir.contains("ret float") &&
          ir.contains("sanitize_address")==asan,"f32 private ABI and producer instrumentation intent");
      require(ir.contains("fmul float")==(kind!=P::Add) && ir.contains("fadd float")==(kind!=P::Mul) &&
          !ir.contains("llvm.fma") && !ir.contains("malloc") && !ir.contains("memcpy") &&
          ir.contains("_mlir_ciface_")== (kind==P::Dot),"exact separate instructions and no heap/foreign symbol");
      require(llvm::StringRef(artifact.bufferized_ir).contains("memref.alloca")== (kind==P::Dot) &&
          !llvm::StringRef(artifact.bufferized_ir).contains("memref.alloc("),"only fixed DOT scratch");
    }
  }
  llvm::outs()<<checked<<" scalar primitive assertions; "<<failures<<" failures\n";
  return failures!=0;
}
