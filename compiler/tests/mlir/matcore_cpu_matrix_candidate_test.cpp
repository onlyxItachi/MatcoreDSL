#include "MatcoreCpuScalarCandidate.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/raw_ostream.h"
#include <array>

namespace cpu=matcore::mdslc::cpu_candidate;
using V=cpu::StrictVectorPrimitiveV1;
int main() {
  mlir::MLIRContext ctx; unsigned failures=0;
  auto check=[&](bool c,llvm::StringRef why){if (!c) {++failures; llvm::errs()<<"FAIL: "<<why<<"\n";}};
  for (auto v:cpu::kStrictMatrixPrimitivesV1) {
    const bool vs=v==V::AddMatrixVS,sum=v==V::SumMatrix;
    auto seed=cpu::RegionStrictVectorOutlineV1::seed(ctx,v);
    std::string error;
    check(seed && cpu::verifyStrictVectorStructuredV1(*seed,v,error),"exact matrix seed");
    if (!seed) continue;
    auto fn=*seed->getOps<mlir::func::FuncOp>().begin();
    auto g=*fn.front().getOps<mlir::linalg::GenericOp>().begin();
    check(fn.getNumArguments()==(sum?1u:3u) && (sum || fn.getArgument(1).getType().isF32()==vs),
          "matrix RHS is either tensor or direct f32");
    // Shape-consistent transpose of all non-scalar indexing maps still
    // forms valid Linalg. The exact closed issuer must not accept it.
    auto maps=g.getIndexingMapsArray();
    constexpr std::array<unsigned,2> transpose{1,0};
    for (auto &m:maps) if (m.getNumResults()==2) m=mlir::AffineMap::getPermutationMap(transpose,&ctx);
    mlir::OpBuilder b(&ctx); g.setIndexingMapsAttr(b.getAffineMapArrayAttr(maps));
    check(mlir::succeeded(mlir::verify(*seed)) && !cpu::verifyStrictVectorStructuredV1(*seed,v,error),
          "well-typed transpose is not this matrix recipe");
    for (bool asan:{false,true}) {
      auto a=cpu::issueStrictVectorArtifactV1(ctx,v,asan); check(bool(a),a.error); if (!a) continue;
      llvm::StringRef s=a.scheduled_ir,buf=a.bufferized_ir,ir=a.llvm_ir;
      check(buf.contains("memref<?x?xf32>") && !buf.contains("memref.copy") && !buf.contains("memref.alloc(") &&
            buf.contains("memref.alloca")==sum && !s.contains("collapse_shape"),"real rank-preserving One-Shot payload");
      check(s.count("scf.for")==2 && s.count("memref.load")==unsigned(sum?3:vs?1:2) &&
            s.count("memref.store")==unsigned(sum?2:1) && s.contains(v==V::MulMatrixVV?"arith.mulf":"arith.addf"),
            "actual loop access and arithmetic footprint");
      check(ir.contains("ret float")==sum && ir.contains("sanitize_address")==asan && !ir.contains("malloc") &&
            !ir.contains("llvm.fma"),"scalar result ABI and strict LLVM");
      if (asan) continue;
      auto scheduled=mlir::parseSourceString<mlir::ModuleOp>(s,&ctx);
      check(scheduled && cpu::verifyStrictRankedLoopFootprintV1(*scheduled,v,error),"issued loop proof");
      if (!scheduled) continue;
      mlir::OwningOpRef<mlir::ModuleOp> wrong=scheduled->clone();
      mlir::Operation *arithmetic=nullptr;
      wrong->walk([&](mlir::Operation *op){if (mlir::isa<mlir::arith::AddFOp,mlir::arith::MulFOp>(op)) arithmetic=op;});
      if (!arithmetic) {check(false,"missing f32 arithmetic");continue;}
      // Same types and load count but no use of scalar/second tensor/element.
      arithmetic->setOperand(1,arithmetic->getOperand(0));
      check(mlir::succeeded(mlir::verify(*wrong)) && !cpu::verifyStrictRankedLoopFootprintV1(*wrong,v,error),
            "a substituted scalar or load cannot keep the footprint");
      mlir::memref::LoadOp input;
      scheduled->walk([&](mlir::memref::LoadOp l){if (l.getIndices().size()==2) input=l;});
      if (!input) {check(false,"missing matrix element load"); continue;}
      // A varying column is a well-typed index but not a proven dimension:
      // for cols > 2 it can address an axis outside the rank-two descriptor.
      mlir::OpBuilder at(input.getOperation());
      auto stray=mlir::memref::DimOp::create(at,input.getLoc(),input.getMemRef(),input.getIndices().back());
      check(mlir::succeeded(mlir::verify(*scheduled)) && !cpu::verifyStrictRankedLoopFootprintV1(*scheduled,v,error) &&
            error.find("unaccounted dimension")!=std::string::npos,"an extra dynamic dimension is not licensed");
      stray.erase();
      at.clone(*input.getOperation());
      check(mlir::succeeded(mlir::verify(*scheduled)) && !cpu::verifyStrictRankedLoopFootprintV1(*scheduled,v,error) &&
            error.find("unaccounted load")!=std::string::npos,"an unused matrix read is not licensed");
    }
  }
  return failures!=0;
}
