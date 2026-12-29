#pragma once

#include "ClosedHostDerivedPlan.h"
#include "ExperimentalRegionEmitter.h"
#include "../mlir/MatcoreCpuGemmCandidate.h"
#include "../mlir/MatcoreCpuFusedGemmCandidate.h"
#include "../mlir/MatcoreCpuGemvCandidate.h"
#include "../mlir/MatcoreCpuScalarCandidate.h"
#include <array>

namespace matcore::mdslc::codegen {
// Immutable in-process issuance. There is no from-IR or from-manifest
// constructor. The DSO binder consumes leaf() from this very same object.
class MlirNativeRegion final {
public:
  static std::shared_ptr<const MlirNativeRegion> issue(
      const frontend::AuthenticatedClosedRegionEvidence &, ClosedHostOptimization,
      bool address_sanitizer, std::string &error,
      cpu_candidate::StrictGemmScheduleV1 schedule = cpu_candidate::StrictGemmScheduleV1::ScalarMNK,
      gemm_pattern::OutputTilePatternV1 tiles = {},
      ClosedCpuPolicy policy = ClosedCpuPolicy::GeneratedStrict,
      TensorLifetime lifetime = TensorLifetime::Standard,
      MappedSumOrder order = MappedSumOrder::Default);
  // Comma-separated one-based source sites selected for an ordered loop carry.
  const std::string &carriedReductions() const { return carried_reductions_; }
  // Only terminal sites whose physical fold traversal actually changed.
  const std::string &mappedInputSites() const { return mapped_input_sites_; }
  // Sorted last-success:producer pairs. Empty for ordinary scope lifetimes.
  const std::string &retiredHandles() const { return retired_handles_; }
  const std::string &borrowedReads() const { return borrowed_reads_; }
  TensorLifetime tensorLifetime() const {
    if (!borrowed_reads_.empty()) return TensorLifetime::Borrow;
    return retired_handles_.empty() ? TensorLifetime::Standard : TensorLifetime::Retire;
  }
  const cpu_candidate::StrictGemmArtifactV1 &leaf() const { return leaf_; }
  const cpu_candidate::GemmArtifactV1 &generalLeaf() const { return general_leaf_; }
  bool hasRankedMath() const { return !math_llvm_.empty(); }
  bool hasScalarMath() const { return scalar_math_; }
  bool hasVectorMath() const { return vector_math_; }
  bool hasRank3Math() const { return rank3_math_; }
  bool hasDenseMath() const { return dense_math_; }
  bool hasMatrixMath() const { return matrix_math_; }
  const cpu_candidate::GemmArtifactV1 &vectorLeaf(cpu_candidate::StrictVectorPrimitiveV1 kind) const {
    return vector_leaves_.at(static_cast<std::size_t>(kind));
  }
  const cpu_candidate::GemmArtifactV1 &scalarLeaf(cpu_candidate::StrictScalarPrimitiveV1 kind) const {
    return scalar_leaves_.at(static_cast<std::size_t>(kind));
  }
  const std::string &mathLLVM() const { return math_llvm_; }
  const std::string &mathManifests() const { return math_manifests_; }
  const cpu_candidate::GemmArtifactV1 &gemvLeaf(closed_region::MatrixOrientation o) const {
    return o == closed_region::MatrixOrientation::Normal ? gemv_normal_ : gemv_transpose_;
  }
  bool isFusedPair() const { return optimization_ == ClosedHostOptimization::StrictFusedPair; }
  const cpu_candidate::StrictFusedGemmArtifactV1 &fusedPairLeaf() const { return fused_leaf_; }
  const std::string &structuredRegion() const { return structured_; }
  const std::string &controlLLVM() const { return llvm_; }
  const std::string &identity() const { return identity_; }
  bool matches(const frontend::AuthenticatedClosedRegionEvidence &,
               ClosedHostOptimization, bool address_sanitizer, std::string &error,
               ClosedCpuPolicy policy = ClosedCpuPolicy::GeneratedStrict,
               MappedSumOrder order = MappedSumOrder::Default) const;
  bool matches(const frontend::AuthenticatedClosedRegionEvidence &e,
               ClosedHostOptimization optimization, std::string &error,
               ClosedCpuPolicy policy = ClosedCpuPolicy::GeneratedStrict,
               MappedSumOrder order = MappedSumOrder::Default) const {
    return matches(e, optimization, sanitized_, error, policy, order);
  }
  // Fragments of the source-bound RAII/ABI shell. No per-operation sequencing
  // appears in the shell: the only control entry is defined by controlLLVM().
  const std::string &shellDeclarations() const { return declarations_; }
  const std::string &shellInvocation() const { return invocation_; }
private:
  explicit MlirNativeRegion(frontend::AuthenticatedClosedRegionEvidence);
  MlirNativeRegion(const MlirNativeRegion &) = delete;
  frontend::AuthenticatedClosedRegionEvidence evidence_;
  ClosedHostOptimization optimization_ = ClosedHostOptimization::None;
  bool sanitized_ = false;
  ClosedCpuPolicy policy_ = ClosedCpuPolicy::GeneratedStrict;
  cpu_candidate::StrictGemmArtifactV1 leaf_;
  cpu_candidate::StrictFusedGemmArtifactV1 fused_leaf_;
  cpu_candidate::GemmArtifactV1 gemv_normal_, gemv_transpose_;
  cpu_candidate::GemmArtifactV1 general_leaf_;
  bool scalar_math_ = false;
  bool vector_math_ = false;
  bool rank3_math_ = false;
  bool matrix_math_ = false;
  bool dense_math_ = false;
  std::array<cpu_candidate::GemmArtifactV1,3> scalar_leaves_;
  std::array<cpu_candidate::GemmArtifactV1,cpu_candidate::kStrictVectorPrimitiveCountV1> vector_leaves_;
  std::string structured_, llvm_, identity_, plan_, declarations_, invocation_;
  std::string retired_handles_, borrowed_reads_, carried_reductions_, mapped_input_sites_;
  std::string math_llvm_, math_manifests_;
};

// Diagnostic only. A valid but reordered, rewired or re-attributed graph is
// not a derivation. The proposal never reaches an artifact issuer or linker.
bool verifyMlirNativeRegionProposal(const frontend::AuthenticatedClosedRegionEvidence &,
                                    ClosedHostOptimization, const std::string &proposal,
                                    std::string &error, TensorLifetime lifetime = TensorLifetime::Standard,
                                    MappedSumOrder order = MappedSumOrder::Default);
} // namespace matcore::mdslc::codegen
