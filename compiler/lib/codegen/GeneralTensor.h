#pragma once
#include "MapInputs.h"
#include "../mlir/MatcoreCpuGemmCandidate.h"
#include "../runtime/StrictTensorSpec.h"
#include <algorithm>
#include <compare>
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
// A derived key, not another program or a host-provided recipe. The verifier
// numbers state/invariant 1/2, then each definition in order. All are live,
// so the last definition must be the yielded result. The count and f32
// operands remain actual arguments, even when guarded for specialization.
struct ScalarStep {
  using Kind = cr::ElementwiseKind;
  Kind kind;
  cr::Id lhs, rhs;
  auto operator<=>(const ScalarStep &) const = default;
};
struct Recipe {
  std::uint64_t spec;
  Destination dst = Destination::Fresh;
  // Earlier maps, in source order. The final two operations use the
  // existing fused signature. The runtime receives only site and spec.
  std::vector<abi::TensorOp> prefix{};
  // Operand order of each binary map AFTER the first. Encode the all-PP
  // case as empty to retain one canonical name for the existing bodies.
  std::vector<MapInputs> tail{};
  std::vector<ScalarStep> steps{};
  // Physical descriptors are always (full, small) for a projection.
  // Root and tail operand roles still refer to mathematical positions.
  bool projectedLhs = false;
  unsigned unrolled = 0; // zero denotes a generic loop, NOT zero trips
  bool capturesScalar() const {
    return std::find(tail.begin(),tail.end(),MapInputs::PS)!=tail.end();
  }
  MapInputs operands(unsigned i) const {
    return tail.empty() ? MapInputs::PP : tail.at(i);
  }
  bool operator<(const Recipe &r) const {
    if (spec!=r.spec) return spec<r.spec;
    if (dst!=r.dst) return dst<r.dst;
    if (steps!=r.steps) return steps<r.steps;
    if (unrolled!=r.unrolled) return unrolled<r.unrolled;
    if (projectedLhs!=r.projectedLhs) return projectedLhs<r.projectedLhs;
    return prefix!=r.prefix ? prefix<r.prefix : tail<r.tail;
  }
  std::string suffix() const {
    auto result=std::to_string(spec)+(dst==Destination::Fresh ? "" :
                                    dst==Destination::LastLhs ? "_lhs" : "_self");
    if (!prefix.empty()) {
      result+="_pre";
      for (auto op:prefix) result+=std::to_string(static_cast<unsigned>(op));
    }
    if (!tail.empty()) {
      result+="_args";
      for (auto pair:tail) result+=std::to_string(static_cast<unsigned>(pair));
    }
    for (auto s:steps) {
      switch (s.kind) {
      case ScalarStep::Kind::Add: result+="_add"; break;
      case ScalarStep::Kind::Mul: result+="_mul"; break;
      case ScalarStep::Kind::Sub: result+="_sub"; break;
      case ScalarStep::Kind::Div: result+="_div"; break;
      default: return {};
      }
      result+=std::to_string(s.lhs)+"_"+std::to_string(s.rhs);
    }
    if (unrolled) result+="_u"+std::to_string(unrolled);
    if (projectedLhs) result+="_left";
    return result;
  }
};
using Recipes = std::map<Recipe, std::vector<std::uint64_t>>;

inline std::string name(const Recipe &recipe) { return "__mdsl_tensor_body_" + recipe.suffix(); }
inline std::string checked(const Recipe &recipe) { return "__mdsl_native_checked_tensor_" + recipe.suffix(); }
inline std::string bridge(const Recipe &recipe) { return "__mdsl_native_tensor_" + recipe.suffix(); }

bool operation(cr::Operation::Kind);
bool carryEligible(const Recipe &);
bool streamEligible(const Recipe &);
enum class OutlineSchedule { Default, Carry, Input, VectorizeIterate, SliceIterate, StreamColumns };
bool inputOrderEligible(const Recipe &);
bool required(const cr::Region &, const cr::RegionValueTypes &);
std::uint64_t signature(const cr::Operation &, const cr::RegionValueTypes &);
std::uint64_t projectedSignature(const cr::Operation &broadcast, const cr::Operation &map,
                                 const cr::RegionValueTypes &, bool projectedLhs = false);
std::uint64_t fusedMapSignature(const cr::Operation &root, const cr::Operation &map,
                                const cr::Operation &consumer,
                                const cr::RegionValueTypes &);
bool seed(mlir::ModuleOp, const Recipes &, std::string &);
// Schedule a private, replay-verified dense recurrence, never input MLIR.
bool vectorizeCoordinates(mlir::func::FuncOp, const Recipe &, std::string &);
// Internal postconditions on two compiler-issued stages, not import validators.
namespace detail {
bool orderedMappedLoops(mlir::func::FuncOp, const Recipe &, bool input_order = false);
bool mappedArithmetic(llvm::Function &, const Recipe &, bool input_order = false);
}
// Physical operand positions which can read either a loan or an owner.
unsigned loanableInputs(const Recipe &);
std::string shim(const Recipe &recipe, unsigned borrowed_inputs = 0);
cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp, const Recipes &, bool sanitized,
                                   OutlineSchedule schedule = OutlineSchedule::Default);
} // namespace matcore::mdslc::codegen::tensor
