#pragma once
#include "../ir/ClosedRegionProgram.h"
#include "../mlir/MatcoreCpuGemmCandidate.h"
#include "../runtime/StrictTensorSpec.h"
#include <map>
#include <vector>

namespace llvm { class Function; }
namespace mlir::func { class FuncOp; }

namespace matcore::mdslc::codegen::tensor {
namespace cr = closed_region;
namespace abi = runtime::closed_host_v1;
// A recipe key includes its proven destination relation. It is not passed as
// a capability to the runtime. Source signatures retain their reserved bits.
enum class Destination { Fresh, LastLhs, LastSelf };
inline constexpr unsigned maxMapPrefix = 6;
struct Recipe {
  std::uint64_t spec;
  Destination dst = Destination::Fresh;
  // Earlier maps, in source order. The final two operations use the
  // existing fused signature. The runtime receives only site and spec.
  std::vector<abi::TensorOp> prefix{};
  bool operator<(const Recipe &r) const {
    if (spec!=r.spec) return spec<r.spec;
    return dst!=r.dst ? dst<r.dst : prefix<r.prefix;
  }
  std::string suffix() const {
    auto result=std::to_string(spec)+(dst==Destination::Fresh ? "" :
                                    dst==Destination::LastLhs ? "_lhs" : "_self");
    if (!prefix.empty()) {
      result+="_pre";
      for (auto op:prefix) result+=std::to_string(static_cast<unsigned>(op));
    }
    return result;
  }
};
using Recipes = std::map<Recipe, std::vector<std::uint64_t>>;

inline std::string name(const Recipe &recipe) { return "__mdsl_tensor_body_" + recipe.suffix(); }
inline std::string checked(const Recipe &recipe) { return "__mdsl_native_checked_tensor_" + recipe.suffix(); }
inline std::string bridge(const Recipe &recipe) { return "__mdsl_native_tensor_" + recipe.suffix(); }

bool operation(cr::Operation::Kind);
bool required(const cr::Region &, const cr::RegionValueTypes &);
std::uint64_t signature(const cr::Operation &, const cr::RegionValueTypes &);
std::uint64_t projectedSignature(const cr::Operation &broadcast, const cr::Operation &map,
                                 const cr::RegionValueTypes &);
std::uint64_t fusedMapSignature(const cr::Operation &map, const cr::Operation &consumer,
                                const cr::RegionValueTypes &);
bool seed(mlir::ModuleOp, const Recipes &, std::string &);
// Internal postconditions on two compiler-issued stages, not import validators.
namespace detail {
bool orderedMappedLoops(mlir::func::FuncOp, const Recipe &);
bool mappedArithmetic(llvm::Function &, const Recipe &);
}
std::string shim(const Recipe &recipe);
cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp, const Recipes &, bool sanitized);
} // namespace matcore::mdslc::codegen::tensor
