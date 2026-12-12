#ifndef MATCORE_MDSLC_MLIR_CPU_SCALAR_CANDIDATE_H
#define MATCORE_MDSLC_MLIR_CPU_SCALAR_CANDIDATE_H

#include "MatcoreCpuGemmCandidate.h" // shared artifact carrier only
#include <iterator>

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
enum class StrictVectorPrimitiveV1 { AddVV, AddVS, MulVV, MulVS, Sum, AddRank3, SumRank3,
                                     AddMatrixVS, MulMatrixVV, SumMatrix,
                                     AddMatrixVV, MulMatrixVS, AddRank3VS, MulRank3VV, MulRank3VS };
inline constexpr StrictVectorPrimitiveV1 kStrictVectorPrimitivesV1[]={
  StrictVectorPrimitiveV1::AddVV,StrictVectorPrimitiveV1::AddVS,StrictVectorPrimitiveV1::MulVV,
  StrictVectorPrimitiveV1::MulVS,StrictVectorPrimitiveV1::Sum};
inline constexpr StrictVectorPrimitiveV1 kStrictRank3PrimitivesV1[]={
  StrictVectorPrimitiveV1::AddRank3,StrictVectorPrimitiveV1::SumRank3};
inline constexpr StrictVectorPrimitiveV1 kStrictMatrixPrimitivesV1[]={
  StrictVectorPrimitiveV1::AddMatrixVS,StrictVectorPrimitiveV1::MulMatrixVV,StrictVectorPrimitiveV1::SumMatrix};
// Additional slots of the dense family, not additions to earlier kit closures.
inline constexpr StrictVectorPrimitiveV1 kStrictDensePrimitivesV1[]={
  StrictVectorPrimitiveV1::AddMatrixVV,StrictVectorPrimitiveV1::MulMatrixVS,
  StrictVectorPrimitiveV1::AddRank3VS,StrictVectorPrimitiveV1::MulRank3VV,StrictVectorPrimitiveV1::MulRank3VS};
inline constexpr auto kStrictVectorPrimitiveCountV1 =
    std::size(kStrictVectorPrimitivesV1) + std::size(kStrictRank3PrimitivesV1) +
    std::size(kStrictMatrixPrimitivesV1) + std::size(kStrictDensePrimitivesV1);
// Private lowering and checked bridge identities, never source/type authority.
struct StrictVectorRecipeV1 {
  const char *symbol;
  const char *stage;
  StrictScalarPrimitiveV1 arithmetic;
  bool scalar_rhs;
  unsigned rank;
  bool reduction;
  const char *bridge;
  const char *method;
};
const StrictVectorRecipeV1 *strictVectorRecipeV1(StrictVectorPrimitiveV1);
const char *strictVectorSymbolV1(StrictVectorPrimitiveV1);
const char *strictVectorStageV1(StrictVectorPrimitiveV1);
bool verifyStrictVectorStructuredV1(mlir::ModuleOp, StrictVectorPrimitiveV1, std::string &error);
// Diagnostic for the fixed rank-three SCF memory/iteration footprint only.
// A submitted module cannot be issued, linked or executed through this API.
bool verifyStrictRank3LoopFootprintV1(mlir::ModuleOp, StrictVectorPrimitiveV1, std::string &error);
bool verifyStrictRankedLoopFootprintV1(mlir::ModuleOp, StrictVectorPrimitiveV1, std::string &error);
GemmArtifactV1 issueStrictVectorArtifactV1(mlir::MLIRContext &, StrictVectorPrimitiveV1, bool asan);
class RegionStrictVectorOutlineV1 {
  friend class matcore::mdslc::codegen::MlirNativeRegion;
  static GemmArtifactV1 lower(mlir::MLIRContext &, mlir::OwningOpRef<mlir::ModuleOp>,
                             StrictVectorPrimitiveV1, bool asan);
public:
  static mlir::OwningOpRef<mlir::ModuleOp> seed(mlir::MLIRContext &, StrictVectorPrimitiveV1);
};
} // namespace matcore::mdslc::cpu_candidate
#endif
