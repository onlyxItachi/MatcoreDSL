#ifndef MATCORE_MDSLC_MLIR_CPU_GEMM_CANDIDATE_H
#define MATCORE_MDSLC_MLIR_CPU_GEMM_CANDIDATE_H

#include "MatcoreCpuTarget.h"
#include "MatcoreGemmOutputPattern.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include <cstdint>
#include <string>

namespace llvm { class Module; }
namespace matcore::mdslc::codegen { class MlirNativeRegion; }

namespace matcore::mdslc::cpu_candidate {

inline constexpr char kStrictGemmSymbolV1[] = "__matcore_strict_gemm_f32_v1";
inline constexpr char kStrictGemmCInterfaceV1[] =
    "_mlir_ciface___matcore_strict_gemm_f32_v1";
inline constexpr char kCpuTargetV1[] = "x86_64-pc-linux-gnu";

// Private compiler-owned primitive, not source admission and not a public ABI.
// The leaf accepts three canonical dynamic rank-2 memref descriptors. Callers
// must check M/K/N relations, nonnegative signed-index extents, representable
// byte counts, offset=0 and strides={columns,1}, host f32 access, live
// capacity, race freedom, compatible FP controls, and a destination isolated
// from both inputs. Zero M/N is empty; zero K overwrites every output element
// with positive zero. The descriptor objects themselves must exist; empty
// operand data may be null. The leaf allocates no tensor storage, performs no
// publication, and preserves neither host FP status nor failure ordering
// itself: the region adapter owns these obligations. No imported/serialized
// MLIR can be submitted to its issuer.
struct GemmStagesV1 {
  mlir::OwningOpRef<mlir::ModuleOp> semantic;
  mlir::OwningOpRef<mlir::ModuleOp> structured;
  mlir::OwningOpRef<mlir::ModuleOp> bufferized;
  std::string error;
  explicit operator bool() const { return bool(bufferized); }
};
using StrictGemmStagesV1 = GemmStagesV1;

StrictGemmStagesV1 buildStrictGemmStagesV1(mlir::MLIRContext &context);
// Compiler-owned positive static specialization of the same primitive. Target
// index/byte/dispatch envelopes remain the responsibility of the closed target
// issuer; this overload grants neither source nor execution authority.
struct StaticGemmShapeV1 {
  std::int64_t m = 0, k = 0, n = 0;
  bool operator==(const StaticGemmShapeV1 &) const = default;
};
StrictGemmStagesV1 buildStrictGemmStagesV1(mlir::MLIRContext &context,
                                        StaticGemmShapeV1 shape);
// Self-consistency checks only; none grants source/execution authority. Linalg
// reduction iterator identity does not itself encode increasing-K order. Only
// the issuer's fixed loop pipelines are defended here; arbitrary tiling,
// vectorization or reassociation needs a separate numerical-order proof.
bool verifyStrictGemmStructuredV1(mlir::ModuleOp module, std::string &error);
bool verifyStrictGemmBufferizedV1(mlir::ModuleOp module, std::string &error);
bool verifyStrictGemmStructuredV1(mlir::ModuleOp module,
                                 StaticGemmShapeV1 shape, std::string &error);
bool verifyStrictGemmBufferizedV1(mlir::ModuleOp module,
                                 StaticGemmShapeV1 shape, std::string &error);

// Internal realization choice, not mathematical semantics or runtime policy.
// All retain increasing scalar K for every output and separate f32 arithmetic.
// Raw output-tiled invocations additionally require each next tile IV to be
// representable: M <= INT64_MAX-(tile_m-1), N <= INT64_MAX-(tile_n-1).
// The unchanged source adapter skips empty output/zero K and only enters a leaf
// after nonempty f32 output byte bounds, which are strictly stronger. This is
// not a new semantic dimension limit, source check, or failure frontier.
// OutputTiledPeelNMKN retains the same raw caller preconditions. Only a separate
// authenticated source-driver request may connect it to the checked adapter;
// neither this primitive API nor its inspection manifest grants source authority.
enum class StrictGemmScheduleV1 {
  ScalarMNK,
  RowContiguousMKN,
  OutputTiledMKN,
  // Separately requested realization; never an automatic/default selection.
  // Existing output-tiled artifacts and default routes retain their v1 graph.
  OutputTiledPeelNMKN,
};

// Self-consistency/derivation only: callers cannot obtain execution authority
// by submitting a serialized module to these inspection helpers.
mlir::OwningOpRef<mlir::ModuleOp>
deriveStrictGemmRowContiguousV1(mlir::ModuleOp bufferized, std::string &error);
bool verifyStrictGemmRowContiguousV1(mlir::ModuleOp module, std::string &error);

// Private ABI fact preservation, not an LLVM importer or a body verifier.
// Precondition: issuer-owned preoptimization LLVM from the already-checked
// structured/destination derivation and fixed lowering. Check its signature
// before encoding the existing C-data isolation guarantee; A/B may alias.
// This helper alone never grants source/execution authority to supplied IR.
bool preserveStrictGemmOutputStorageV1(llvm::Module &module, std::string &error);

struct GemmArtifactV1 {
  std::string llvm_ir;
  std::string semantic_ir;
  std::string structured_ir;
  std::string bufferized_ir;
  std::string scheduled_ir;
  std::string transform_ir;
  std::string manifest;
  std::string error;
  explicit operator bool() const { return !llvm_ir.empty(); }
};
using StrictGemmArtifactV1 = GemmArtifactV1;

// Only the compiler-owned region outliner can consume the actual structured
// island it removed from its checked executable derivation. In particular,
// verifyStrictGemmStructuredV1 is not an importer.
class RegionStrictOutlineV1 {
  friend class matcore::mdslc::codegen::MlirNativeRegion;
  static StrictGemmArtifactV1 lower(mlir::MLIRContext &, StrictGemmStagesV1,
                                   bool address_sanitizer, StrictGemmScheduleV1,
                                   gemm_pattern::OutputTilePatternV1, StrictCpuIsaV1);
public:
  // Built-in structured mathematical payload only; no bufferization or artifact.
  static StrictGemmStagesV1 seed(mlir::MLIRContext &);
};

// Closed issuer: only the built-in verified strict primitive, exact 21.1.8
// schedules, closed baseline Linux target set and fixed x86 MKN ISA
// refinements. No refinements change the source numerical contract. Address instrumentation is carried
// as LLVM function attributes, not presumed from the host link command.
// Target selection is not a source/ABI/FP/physical execution certificate.
StrictGemmArtifactV1 issueStrictGemmArtifactV1(mlir::MLIRContext &context,
    bool address_sanitizer,
    StrictGemmScheduleV1 schedule = StrictGemmScheduleV1::ScalarMNK,
    CpuTargetV1 target = CpuTargetV1::LinuxX86_64,
    StrictCpuIsaV1 isa = StrictCpuIsaV1::Baseline,
    gemm_pattern::OutputTilePatternV1 tiles = {0, 0});

} // namespace matcore::mdslc::cpu_candidate
#endif
