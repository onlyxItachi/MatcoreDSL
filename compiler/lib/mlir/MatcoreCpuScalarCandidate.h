#ifndef MATCORE_MDSLC_MLIR_CPU_SCALAR_CANDIDATE_H
#define MATCORE_MDSLC_MLIR_CPU_SCALAR_CANDIDATE_H

#include "MatcoreCpuGemmCandidate.h" // shared artifact carrier only

namespace matcore::mdslc::cpu_candidate {
enum class StrictScalarPrimitiveV1 { Dot, Mul, Add };
const char *strictScalarSymbolV1(StrictScalarPrimitiveV1);
bool verifyStrictScalarStructuredV1(mlir::ModuleOp, StrictScalarPrimitiveV1, std::string &error);
GemmArtifactV1 issueStrictScalarArtifactV1(mlir::MLIRContext &, StrictScalarPrimitiveV1, bool asan);

class RegionStrictScalarOutlineV1 {
  friend class matcore::mdslc::codegen::MlirNativeRegion;
  static GemmArtifactV1 lower(mlir::MLIRContext &, mlir::OwningOpRef<mlir::ModuleOp>,
                             StrictScalarPrimitiveV1, bool asan);
public:
  static mlir::OwningOpRef<mlir::ModuleOp> seed(mlir::MLIRContext &, StrictScalarPrimitiveV1);
};
} // namespace matcore::mdslc::cpu_candidate
#endif
