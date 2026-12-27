#pragma once
#include "../ir/ClosedRegionProgram.h"
#include <optional>

namespace matcore::mdslc::codegen::tensor {

// Compiler-only operand identities, not runtime tags. P is the immediately
// preceding rounded result. X,Y are the immutable inputs of the first map.
// Position matters even for mathematically commutative operations.
enum class MapInputs : unsigned char { PP, PX, PY, XP, YP };

inline std::optional<MapInputs> mapInputs(const closed_region::Operation &root,
                                          closed_region::Id prev,
                                          const closed_region::Operation &op) {
  using K = closed_region::Operation::Kind;
  if (root.kind != K::ElementwiseBinary || !root.lhs || !root.rhs || !prev ||
      op.kind != K::ElementwiseBinary) return std::nullopt;
  // Repeated root ids have one canonical spelling: X. Descriptor identity
  // or equal run-time extents are never evidence of equal SSA values.
  if (op.lhs == prev) {
    if (op.rhs == prev) return MapInputs::PP;
    if (op.rhs == root.lhs) return MapInputs::PX;
    if (op.rhs == root.rhs) return MapInputs::PY;
  } else if (op.rhs == prev) {
    if (op.lhs == root.lhs) return MapInputs::XP;
    if (op.lhs == root.rhs) return MapInputs::YP;
  }
  return std::nullopt;
}

} // namespace matcore::mdslc::codegen::tensor
