#ifndef MATCORE_MDSLC_RUNTIME_STRICT_TENSOR_SPEC_H
#define MATCORE_MDSLC_RUNTIME_STRICT_TENSOR_SPEC_H

#include <cstdint>

namespace matcore::mdslc::runtime::closed_host_v1 {

// Private compiler/runtime calling convention, not a semantic operation ID or
// an import format. The issued leaf additionally matches the source frontier.
enum class TensorOp : std::uint8_t {
  Add = 1, Mul = 2, Sub = 3, Div = 4, Sum = 5, SumAxis = 6, Sqrt = 7,
  Max = 8, MaxAxis = 9, Contract = 10, Broadcast = 11, Exp = 12,
  SwapAxes = 13, ReshapeLike = 14, SelectCmp = 15,
  ScalarSub = 16, ScalarDiv = 17, ScalarSqrt = 18, ScalarExp = 19,
  MappedSum = 20, MappedSumAxis = 21, MapPair = 22
};
inline constexpr std::uint64_t maxTensorRank = 8;

// Fields occupy successive bytes, low to high. Keep unused axes and the high
// 24 bits zero. SelectCmp uses the axis byte for lt/le/eq/ne/gt/ge (0..5).
// Only projected binary maps set axis2 to 128, with axis the RHS offset.
// Fused maps use axis2 for the producer's dense binary opcode. MapPair
// uses axis for the consumer opcode. The compiler binds the exact scalar
// operands by site; all fused bodies read the two original dense inputs.
// A zero RHS rank denotes no tensor RHS, never rank-zero storage.
constexpr std::uint64_t tensorSpec(TensorOp op, std::uint64_t rank,
                                   std::uint64_t rhs_rank = 0,
                                   std::uint64_t axis = 0,
                                   std::uint64_t axis2 = 0) noexcept {
  if ((rank | rhs_rank | axis | axis2) > 0xff) return 0;
  return static_cast<std::uint64_t>(op) | (rank << 8) | (rhs_rank << 16) |
         (axis << 24) | (axis2 << 32);
}

struct TensorSignature {
  TensorOp op;
  std::uint64_t rank, rhs_rank, axis, axis2;

  constexpr explicit TensorSignature(std::uint64_t bits) noexcept
      : op(static_cast<TensorOp>(bits & 0xff)), rank((bits >> 8) & 0xff),
        rhs_rank((bits >> 16) & 0xff), axis((bits >> 24) & 0xff),
        axis2(bits >> 32) {}

  // SSA scalars have neither tensor descriptors nor axis fields. Keep
  // these signatures disjoint from all tensor operations and rank-zero views.
  constexpr bool scalarValid() const noexcept {
    return !rank && !rhs_rank && !axis && !axis2 &&
           (op == TensorOp::ScalarSub || op == TensorOp::ScalarDiv ||
            op == TensorOp::ScalarSqrt || op == TensorOp::ScalarExp);
  }

  static constexpr bool mapCode(std::uint64_t code) noexcept {
    return code == static_cast<std::uint64_t>(TensorOp::Add) ||
           code == static_cast<std::uint64_t>(TensorOp::Mul) ||
           code == static_cast<std::uint64_t>(TensorOp::Sub) ||
           code == static_cast<std::uint64_t>(TensorOp::Div);
  }
  constexpr bool binaryMap() const noexcept {
    return mapCode(static_cast<std::uint64_t>(op));
  }

  // Distinct private realization, never an implicit expansion of a normal
  // binary map. Its second input is the unexpanded smaller tensor.
  constexpr bool projected() const noexcept {
    return axis2 == 128 && rhs_rank && rhs_rank < rank && rank <= maxTensorRank &&
           axis + rhs_rank <= rank && binaryMap();
  }

  constexpr bool mappedSum() const noexcept {
    // Compare before narrowing: axis2 includes all reserved high bits.
    return rank && rank <= maxTensorRank && rhs_rank == rank && mapCode(axis2) &&
           ((op == TensorOp::MappedSum && !axis) ||
            (op == TensorOp::MappedSumAxis && rank >= 2 && axis < rank));
  }

  constexpr bool mapPair() const noexcept {
    return op == TensorOp::MapPair && rank && rank <= maxTensorRank &&
           rhs_rank == rank && mapCode(axis) && mapCode(axis2);
  }

  constexpr bool fusedMap() const noexcept { return mappedSum() || mapPair(); }

  constexpr bool valid() const noexcept {
    // axis2 retains the reserved bits so every case below rejects them.
    if (!rank || rank > maxTensorRank || rhs_rank > maxTensorRank) return false;
    switch (op) {
    case TensorOp::Add:
    case TensorOp::Mul:
    case TensorOp::Sub:
    case TensorOp::Div:
      return ((!rhs_rank || rhs_rank == rank) && !axis && !axis2) || projected();
    case TensorOp::MappedSum:
    case TensorOp::MappedSumAxis:
    case TensorOp::MapPair:
      return fusedMap();
    case TensorOp::Sum:
    case TensorOp::Max:
    case TensorOp::Sqrt:
    case TensorOp::Exp:
      return !rhs_rank && !axis && !axis2;
    case TensorOp::SumAxis:
    case TensorOp::MaxAxis:
      return rank >= 2 && !rhs_rank && axis < rank && !axis2;
    case TensorOp::Contract:
      return axis < rank && axis2 < rhs_rank && rank + rhs_rank > 2 &&
             rank + rhs_rank - 2 <= maxTensorRank;
    case TensorOp::Broadcast:
      return rank < rhs_rank && axis + rank <= rhs_rank && !axis2;
    case TensorOp::SwapAxes:
      return rank >= 2 && !rhs_rank && axis < rank && axis2 < rank && axis != axis2;
    case TensorOp::ReshapeLike:
      return rhs_rank && !axis && !axis2;
    case TensorOp::SelectCmp:
      return rank == rhs_rank && axis < 6 && !axis2;
    case TensorOp::ScalarSub:
    case TensorOp::ScalarDiv:
    case TensorOp::ScalarSqrt:
    case TensorOp::ScalarExp:
      return false;
    }
    return false;
  }
};

} // namespace matcore::mdslc::runtime::closed_host_v1
#endif
