#ifndef MATCORE_MDSLC_MLIR_CPU_GEMV_CANDIDATE_H
#define MATCORE_MDSLC_MLIR_CPU_GEMV_CANDIDATE_H

#include "../ir/ClosedRegionProgram.h"
#include "MatcoreCpuGemmCandidate.h" // Shared artifact field carrier, not the GEMM recipe.

namespace matcore::mdslc::cpu_candidate {

const char *strictGemvSymbolV1(closed_region::MatrixOrientation);
// Inspection only. Does not accept artifacts or confer source execution authority.
bool verifyStrictGemvStructuredV1(mlir::ModuleOp, closed_region::MatrixOrientation,
                                 std::string &error);
GemmArtifactV1 issueStrictGemvArtifactV1(mlir::MLIRContext &,
                                        closed_region::MatrixOrientation,
                                        bool address_sanitizer);

// The only consumer of an actual transported function is the authenticated
// region outliner. Both orientations accept physical dense (matrix,vector,
// writable vector); transpose changes the index map, not the input layout.
class RegionStrictGemvOutlineV1 {
  friend class matcore::mdslc::codegen::MlirNativeRegion;
  static GemmArtifactV1 lower(mlir::MLIRContext &, mlir::OwningOpRef<mlir::ModuleOp>,
                             closed_region::MatrixOrientation, bool address_sanitizer, bool carry);
public:
  static mlir::OwningOpRef<mlir::ModuleOp> seed(mlir::MLIRContext &, closed_region::MatrixOrientation);
};
} // namespace matcore::mdslc::cpu_candidate
#endif
