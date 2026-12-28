#pragma once

#include "ClosedHostEmitter.h"

namespace matcore::mdslc::codegen {
class MlirNativeRegion;
enum class ExperimentalCompilerPipeline { Hybrid, MlirNative };
// Physical traversal of already fused single-axis folds, not a math permission.
enum class MappedSumOrder { Default, Input };

// Implementation policy belongs to compilation/dispatch, not mathematical IR
// or source syntax. Forced unsupported candidates fail rather than fall back.
// Preserve the CPU-first private composition order, not a public/wire ABI.
enum class ClosedCpuPolicy {
  Automatic = 0, NativeStrict = 1, GeneratedStrict = 2, ExistingNative = 3,
  OpenBLAS = 4, GeneratedReassociate = 5, GeneratedStrictAvx = 6,
  GeneratedStrictAvx2 = 7, GeneratedStrictAvx512f = 8,
  GeneratedNvvm = 9, GeneratedRocdl = 10
};

struct ExperimentalRegionEmission {
  ClosedHostEmission contract;
  std::string helper_cpp;
  std::string helper_symbol;
  std::string host_symbol;
  std::vector<std::string> retired_value_helpers;
};
struct ExperimentalRegionEmissionResult {
  std::optional<ExperimentalRegionEmission> emission;
  std::string error;
  explicit operator bool() const { return emission.has_value(); }
};

// Requires the new named-function admission seal and its re-admitted binding.
// Emits a compiler-owned implementation TU, not a replacement host source.
// Clang compiles the original frozen host; a separate ABI-checked LLVM thunk
// connects only its authenticated function to this generated implementation.
ExperimentalRegionEmissionResult emitExperimentalRegion(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedCpuPolicy policy = ClosedCpuPolicy::Automatic,
    ClosedHostOptimization optimization = ClosedHostOptimization::None,
    const MlirNativeRegion *native = nullptr,
    MappedSumOrder = MappedSumOrder::Default);

} // namespace matcore::mdslc::codegen
