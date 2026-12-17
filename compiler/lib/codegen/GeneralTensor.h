#pragma once
#include "../ir/ClosedRegionProgram.h"
#include "../mlir/MatcoreCpuGemmCandidate.h"
#include "../runtime/StrictTensorSpec.h"
#include <map>

namespace matcore::mdslc::codegen::tensor {
namespace cr = closed_region;
namespace abi = runtime::closed_host_v1;
// A recipe key includes its proven destination relation. It is not passed as
// a capability to the runtime. Source signatures retain their reserved bits.
enum class Destination { Fresh, LastLhs, LastSelf };
struct Recipe {
  std::uint64_t spec;
  Destination dst = Destination::Fresh;
  bool operator<(const Recipe &r) const {
    return spec!=r.spec ? spec<r.spec : dst<r.dst;
  }
  std::string suffix() const {
    return std::to_string(spec)+(dst==Destination::Fresh ? "" :
                                dst==Destination::LastLhs ? "_lhs" : "_self");
  }
};
using Recipes = std::map<Recipe, std::vector<std::uint64_t>>;

inline std::string name(Recipe recipe) { return "__mdsl_tensor_body_" + recipe.suffix(); }
inline std::string checked(Recipe recipe) { return "__mdsl_native_checked_tensor_" + recipe.suffix(); }
inline std::string bridge(Recipe recipe) { return "__mdsl_native_tensor_" + recipe.suffix(); }

bool operation(cr::Operation::Kind);
bool carryEligible(Recipe);
bool required(const cr::Region &, const cr::RegionValueTypes &);
std::uint64_t signature(const cr::Operation &, const cr::RegionValueTypes &);
std::uint64_t projectedSignature(const cr::Operation &broadcast, const cr::Operation &map,
                                 const cr::RegionValueTypes &);
std::uint64_t mappedSumSignature(const cr::Operation &map, const cr::Operation &sum,
                                const cr::RegionValueTypes &);
bool seed(mlir::ModuleOp, const Recipes &, std::string &);
std::string shim(Recipe recipe);
cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp, const Recipes &, bool sanitized, bool carry = false);
} // namespace matcore::mdslc::codegen::tensor
