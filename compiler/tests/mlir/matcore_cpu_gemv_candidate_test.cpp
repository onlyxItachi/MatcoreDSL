#include "MatcoreCpuGemvCandidate.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"

namespace cpu = matcore::mdslc::cpu_candidate;
using O = matcore::mdslc::closed_region::MatrixOrientation;
int main() {
  mlir::MLIRContext ctx;
  unsigned checks = 0, failures = 0;
  auto expect = [&](bool yes, const std::string &why) {
    ++checks;
    if (!yes) { ++failures; llvm::errs() << "FAIL " << why << "\n"; }
  };
  std::string error;
  std::string normal;
  for (auto o : {O::Normal,O::Transpose}) {
    const char *symbol = cpu::strictGemvSymbolV1(o);
    auto m = cpu::RegionStrictGemvOutlineV1::seed(ctx,o);
    expect(m && cpu::verifyStrictGemvStructuredV1(*m,o,error), "compiler seed: " + error);
    if (!m) continue;
    auto fn = m->lookupSymbol<mlir::func::FuncOp>(symbol);
    if (!fn) return 1;
    auto body = *fn.front().getOps<mlir::linalg::GenericOp>().begin();
    const auto maps = body.getIndexingMapsArray();
    auto i = mlir::getAffineDimExpr(0,&ctx), k = mlir::getAffineDimExpr(1,&ctx);
    expect(maps.size() == 3 &&
        maps[0] == (o == O::Normal ? mlir::AffineMap::get(2,0,{i,k},&ctx) :
                                    mlir::AffineMap::get(2,0,{k,i},&ctx)) &&
        maps[1] == mlir::AffineMap::get(2,0,{k},&ctx) && maps[2] == mlir::AffineMap::get(2,0,{i},&ctx),
        "matrix orientation, vector reduction and destination axes");
    expect(!cpu::verifyStrictGemvStructuredV1(*m,o == O::Normal ? O::Transpose : O::Normal,error),
           "wrong typed orientation accepted");
    auto seeded = body->getOperand(2);
    body->setOperand(2,fn.getArgument(2));
    expect(mlir::succeeded(mlir::verify(*m)) && !cpu::verifyStrictGemvStructuredV1(*m,o,error),
           "upstream-valid bypass of positive-zero destination accepted");
    body->setOperand(2,seeded);
    auto add = *body.getRegion().front().getOps<mlir::arith::AddFOp>().begin();
    add->setOperand(0,body.getRegion().front().getArgument(0));
    expect(mlir::succeeded(mlir::verify(*m)) && !cpu::verifyStrictGemvStructuredV1(*m,o,error),
           "upstream-valid substitution of recurrence accumulator accepted");
    for (bool asan : {false,true}) {
      const auto artifact = cpu::issueStrictGemvArtifactV1(ctx,o,asan);
      expect(bool(artifact), "issue closed primitive: " + artifact.error);
      if (!artifact) continue;
      expect(artifact.semantic_ir.find("mdsl_admission.gemv") != std::string::npos &&
             artifact.semantic_ir.find("inspection_only_no_execution") != std::string::npos &&
             artifact.structured_ir.find("linalg.generic") != std::string::npos &&
             artifact.bufferized_ir.find("memref.alloc") == std::string::npos &&
             artifact.bufferized_ir.find("memref.copy") == std::string::npos &&
             artifact.scheduled_ir == artifact.bufferized_ir, "strict primitive distinct from executed source graph");
      expect(artifact.llvm_ir.find(std::string("@_mlir_ciface_")+symbol) != std::string::npos &&
             artifact.llvm_ir.find(" fmul float ") != std::string::npos &&
             artifact.llvm_ir.find(" fadd float ") != std::string::npos &&
             (artifact.llvm_ir.find("sanitize_address") != std::string::npos) == asan &&
             artifact.manifest.find("schema=matcore-builtin-strict-cpu-gemv-v1\n") == 0,
             "true three-descriptor orientation-specific LLVM and sanitizer contract");
      if (!asan) {
        if (o == O::Normal) normal = artifact.llvm_ir;
        else expect(artifact.llvm_ir != normal, "N/T must not share the wrong artifact");
      }
    }
  }
  expect(!cpu::RegionStrictGemvOutlineV1::seed(ctx,static_cast<O>(99)), "unknown orientation seeded");
  llvm::outs() << checks << " strict GEMV primitive checks, " << failures << " failures\n";
  return failures != 0;
}
