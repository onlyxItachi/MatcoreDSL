#pragma once
// Private source-compilation ownership. No source/runtime callback, submitted
// IR, artifact importer, cache reader, or installed consumer API is provided.
#include "DriverSupport.h"
#include <cstdint>
#include <memory>

namespace matcore::mdslc::codegen { class MlirNativeRegion; }
namespace matcore::mdslc::driver {
// Closed arithmetic recipe. Compiler pipeline selection is independent.
enum class SourcePatternRealizationV1 {
  OutputTiledMKN, OutputTiledPeelNMKN, ScalarMNK, StrictFusedPair, StrictAvx2,
  RankedMath, ScalarMath, VectorMath, Rank3Math, MatrixMath, DenseMath, GeneralTensor // Derived from authenticated source, never CLI selectors.
};
struct OutputTileRequest {
  std::int64_t m = 0, n = 0;
  SourcePatternRealizationV1 realization = SourcePatternRealizationV1::OutputTiledMKN;
  codegen::ExperimentalCompilerPipeline pipeline = codegen::ExperimentalCompilerPipeline::Hybrid;
};
OutputTileRequest parseOutputTileRequest(const std::string &,
    SourcePatternRealizationV1 = SourcePatternRealizationV1::OutputTiledMKN);
void validateSourcePatternInvocation(codegen::ClosedCpuPolicy,
    codegen::ClosedHostOptimization, bool compile_only,
    SourcePatternRealizationV1 = SourcePatternRealizationV1::OutputTiledMKN,
    codegen::ExperimentalCompilerPipeline = codegen::ExperimentalCompilerPipeline::Hybrid);

class SourcePatternBundle {
public:
  explicit SourcePatternBundle(const fs::path &output);
  ~SourcePatternBundle();
  SourcePatternBundle(const SourcePatternBundle &) = delete;
  SourcePatternBundle &operator=(const SourcePatternBundle &) = delete;
  const fs::path &path() const { return path_; }
  void unchangedOwnership() const;
  void retain() noexcept { retained_ = true; }
private:
  fs::path output_;
  fs::path path_;
  support::FileSnapshotV1 ownership_;
  bool retained_ = false;
  friend class SourcePatternInstance;
  friend void compileSourcePatternAndPublish(const Installation &, const Staging &,
      const fs::path &, const codegen::ExperimentalLLVMCompilation &,
      const SourcePatternInstance &);
};

// Noninstalled deterministic test-only phase hooks. Each runs AFTER immutable
// capture and is followed by the same mandatory recheck as normal issuance.
struct SourcePatternTestHooks {
  std::function<void(const fs::path &)> after_issue;
  std::function<void(const fs::path &)> after_object;
  std::function<void(const fs::path &)> after_dso;
};

class SourcePatternInstance {
public:
  static SourcePatternInstance issue(const Installation &, SourcePatternBundle &,
      const frontend::AuthenticatedClosedRegionEvidence &, const std::string &region,
      codegen::ClosedCpuPolicy, codegen::ClosedHostOptimization, OutputTileRequest,
      codegen::TensorLifetime = codegen::TensorLifetime::Standard,
      codegen::MappedSumOrder order = codegen::MappedSumOrder::Default);
  static SourcePatternInstance issueForTesting(const Installation &, SourcePatternBundle &,
      const frontend::AuthenticatedClosedRegionEvidence &, const std::string &region,
      codegen::ClosedCpuPolicy, codegen::ClosedHostOptimization, OutputTileRequest,
      const SourcePatternTestHooks &, codegen::TensorLifetime = codegen::TensorLifetime::Standard,
      codegen::MappedSumOrder order = codegen::MappedSumOrder::Default);
  codegen::ExperimentalCompilerInputs compilerInputs(const fs::path &,
      const frontend::AuthenticatedClosedRegionEvidence &) const;
  const fs::path &candidatePath() const { return candidates_.path; }
  void unchanged() const;
  void verifyCompilation(const codegen::ExperimentalLLVMCompilation &) const;
  void verifyExecutable(const Artifact &) const;
  void publishLibrary(const Staging &, const codegen::ExperimentalLLVMCompilation &) const;
private:
  SourcePatternInstance(const Installation &, SourcePatternBundle &,
      const frontend::AuthenticatedClosedRegionEvidence &, const std::string &region,
      codegen::ClosedCpuPolicy, codegen::ClosedHostOptimization, OutputTileRequest,
      const SourcePatternTestHooks &, codegen::TensorLifetime, codegen::MappedSumOrder);
  const Installation *installation_;
  const SourcePatternBundle *bundle_;
  std::shared_ptr<const frontend::closed_region_host::HostInputSnapshot> host_;
  Artifact kit_, exports_, candidates_;
  std::vector<Artifact> issued_;
  std::string soname_, runtime_soname_, executable_runpath_;
  SourcePatternRealizationV1 realization_ = SourcePatternRealizationV1::ScalarMNK;
  fs::path object_;
  std::shared_ptr<const codegen::SourcePatternCompilationBinding> compilation_binding_;
  std::shared_ptr<const codegen::MlirNativeRegion> mlir_native_;
  friend void compileSourcePatternAndPublish(const Installation &, const Staging &,
      const fs::path &, const codegen::ExperimentalLLVMCompilation &,
      const SourcePatternInstance &);
};
} // namespace matcore::mdslc::driver
