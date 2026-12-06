#include "MatcoreCpuScalarCandidate.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <array>
namespace cpu=matcore::mdslc::cpu_candidate;
using V=cpu::StrictVectorPrimitiveV1;
int main() {
  mlir::MLIRContext ctx; unsigned errors=0;
  auto check=[&](bool c,llvm::StringRef why){if (!c) { ++errors; llvm::errs()<<"FAIL: "<<why<<"\n"; }};
  for (auto v : cpu::kStrictRank3PrimitivesV1) {
    bool sum=v==V::SumRank3;
    std::array<unsigned,3> order{0,1,2};
    do {
      auto m=cpu::RegionStrictVectorOutlineV1::seed(ctx,v);
      check(bool(m),"seed"); if (!m) continue;
      auto fn=*m->getOps<mlir::func::FuncOp>().begin();
      auto g=*fn.front().getOps<mlir::linalg::GenericOp>().begin();
      auto maps=g.getIndexingMapsArray();
      check(mlir::cast<mlir::RankedTensorType>(fn.getArgument(0).getType()).getRank()==3 &&
          g.getIteratorTypesArray().size()==3,"preserve actual ranked payload");
      mlir::OpBuilder b(&ctx);
      auto perm=mlir::AffineMap::getPermutationMap(order,&ctx);
      for (auto &map:maps) if (map.getNumResults()==3) map=perm;
      g.setIndexingMapsAttr(b.getAffineMapArrayAttr(maps));
      std::string error;
      check(mlir::succeeded(mlir::verify(*m)) &&
          cpu::verifyStrictVectorStructuredV1(*m,v,error)==(order==std::array<unsigned,3>{0,1,2}),
          "alternate well-typed axis traversal not accepted");
      // All six increasing-axis nests produce distinct f32 results here.
      const float h[]={0x1p24F,-2,1,-0x1p24F,4,-.25F,.5F,-4};
      float result=0;
      for (unsigned n=0;n<8;++n) {
        std::array<unsigned,3> indices{};
        for (unsigned j=0;j<3;++j) indices[order[j]]=(n>>(2-j))&1;
        result+=h[4*indices[0]+2*indices[1]+indices[2]];
      }
      check((result==-.75F)==(order==std::array<unsigned,3>{0,1,2}),"order-sensitive numerical control");
    } while (std::next_permutation(order.begin(),order.end()));
    for (bool asan:{false,true}) {
      auto a=cpu::issueStrictVectorArtifactV1(ctx,v,asan);check(bool(a),a.error);if (!a) continue;
      llvm::StringRef ir=a.llvm_ir,b=a.bufferized_ir,s=a.scheduled_ir;
      check(s.count("scf.for")==3 && s.contains("memref<?x?x?xf32>") && !s.contains("collapse_shape"),"ranked actual loops");
      check(b.contains("memref.alloca")==sum && !b.contains("memref.alloc(") && !b.contains("memref.copy"),"owned scratch only");
      check(ir.contains("ret float")==sum && ir.contains("ret void")==!sum &&
          !ir.contains("malloc") && !ir.contains("llvm.fma") && ir.contains("sanitize_address")==asan,"ranked private LLVM");
    }
  }
  return errors!=0;
}
