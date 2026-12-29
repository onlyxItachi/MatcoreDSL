#ifndef MATCORE_MDSLC_RUNTIME_STRICT_TENSOR_SPEC_H
#define MATCORE_MDSLC_RUNTIME_STRICT_TENSOR_SPEC_H

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace matcore::mdslc::runtime::closed_host_v1 {

// Private compiler/runtime calling convention, not a semantic operation ID or
// an import format. The issued leaf additionally matches the source frontier.
enum class TensorOp : std::uint8_t {
  Add = 1, Mul = 2, Sub = 3, Div = 4, Sum = 5, SumAxis = 6, Sqrt = 7,
  Max = 8, MaxAxis = 9, Contract = 10, Broadcast = 11, Exp = 12,
  SwapAxes = 13, ReshapeLike = 14, SelectCmp = 15,
  ScalarSub = 16, ScalarDiv = 17, ScalarSqrt = 18, ScalarExp = 19,
  MappedSum = 20, MappedSumAxis = 21, MapPair = 22,
  ProjectedMapPair = 23, ProjectedMappedSum = 24, ProjectedMappedSumAxis = 25,
  BridgedMappedSum = 26, BridgedMappedSumAxis = 27,
  ScalarIterate = 28, TensorIterate = 29, ContractIterate = 30,
  SlicedContractIterate = 31
};
inline constexpr std::uint64_t maxTensorRank = 8;

// Optional final pointer of __matcore_strict_tensor_v2. Select and bridge
// retain their two read-only slots. Only a multi-step contraction receives
// writable scratch, never through a read-only input pointer. ContractIterate
// gets a full state; SlicedContractIterate gets just the last extent.
struct TensorExtraV2 {
  const float *inputs[2];
  float *scratch;
};
static_assert(std::is_standard_layout_v<TensorExtraV2> &&
              offsetof(TensorExtraV2, inputs) == 0 &&
              offsetof(TensorExtraV2, scratch) == 2 * sizeof(float *) &&
              sizeof(TensorExtraV2) == 3 * sizeof(float *) &&
              alignof(TensorExtraV2) == alignof(float *));

// Fields occupy successive bytes, low to high. Keep unused axes zero.
// SelectCmp uses the axis byte for lt/le/eq/ne/gt/ge (0..5).
// Only projected binary maps set axis2 to 128, with axis the RHS offset.
// Fused maps use axis2 for the producer's dense binary opcode. MapPair
// uses axis for the consumer opcode. The compiler binds exact operand
// order at each site. Projected fusions use bits 40..47 for the RHS offset.
// Bridged sums retain two full inputs and project a third, smaller input:
// its offset occupies bits 40..47 and its rank bits 48..55. All remaining
// high bits are reserved; check the entire final field before narrowing.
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
  std::uint64_t rank, rhs_rank, axis, axis2, projection_axis, extra_rank;

  constexpr explicit TensorSignature(std::uint64_t bits) noexcept
      : op(static_cast<TensorOp>(bits & 0xff)), rank((bits >> 8) & 0xff),
        rhs_rank((bits >> 16) & 0xff), axis((bits >> 24) & 0xff),
        axis2(projectedFusion() || bridged() ? (bits >> 32) & 0xff : bits >> 32),
        projection_axis(bridged() ? (bits >> 40) & 0xff : projectedFusion() ? bits >> 40 : 0),
        extra_rank(bridged() ? bits >> 48 : 0) {}

  // SSA scalars have neither tensor descriptors nor axis fields. Keep
  // these signatures disjoint from all tensor operations and rank-zero views.
  // A recurrence additionally takes one checked u64 count. Never admit it
  // through the ordinary (count-less) scalar-map or dense tensor interfaces.
  constexpr bool iterationValid() const noexcept {
    return op == TensorOp::ScalarIterate && !rank && !rhs_rank && !axis && !axis2;
  }
  // Dense lift retains the seed's rank. The invariant is a scalar or a
  // same-shape field; both have a separate checked u64 trip count.
  constexpr bool tensorIterationValid() const noexcept {
    return op == TensorOp::TensorIterate && rank && rank <= maxTensorRank &&
           (!rhs_rank || rhs_rank == rank) && !axis && !axis2;
  }
  // x always carries the state and y the square matrix A. The side byte
  // chooses A on the left (state axis 0) or right (last state axis);
  // axis2 is the contracted axis of A, including all reserved high bits.
  // Only right-edge contractions with a prefix can use slice scratch.
  constexpr bool slicedContractIterationValid() const noexcept {
    return op == TensorOp::SlicedContractIterate && rank >= 2 && rank <= maxTensorRank &&
           rhs_rank == 2 && axis == 1 && axis2 <= 1;
  }
  constexpr bool contractIterationValid() const noexcept {
    return slicedContractIterationValid() ||
           (op == TensorOp::ContractIterate && rank && rank <= maxTensorRank &&
            rhs_rank == 2 && axis <= 1 && axis2 <= 1);
  }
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

  static constexpr bool projectionFits(std::uint64_t largeRank, std::uint64_t smallRank,
                                       std::uint64_t offset) noexcept {
    return smallRank && smallRank < largeRank && largeRank <= maxTensorRank &&
           offset <= largeRank - smallRank;
  }

  // Distinct private realization, never an implicit expansion of a normal
  // binary map. Its second input is the unexpanded smaller tensor.
  constexpr bool projected() const noexcept {
    return axis2 == 128 && projectionFits(rank, rhs_rank, axis) && binaryMap();
  }

  // Tag only. The last field retains every reserved high bit, so compare
  // the entire offset (or axis2 for older tags) before any narrowing.
  constexpr bool projectedFusion() const noexcept {
    return op == TensorOp::ProjectedMapPair || op == TensorOp::ProjectedMappedSum ||
           op == TensorOp::ProjectedMappedSumAxis;
  }

  constexpr bool bridged() const noexcept {
    return op == TensorOp::BridgedMappedSum || op == TensorOp::BridgedMappedSumAxis;
  }

  constexpr bool fusionInputs() const noexcept {
    if (!mapCode(axis2)) return false;
    if (projectedFusion()) return projectionFits(rank, rhs_rank, projection_axis);
    return rank && rank <= maxTensorRank && rhs_rank == rank &&
           (!bridged() || projectionFits(rank, extra_rank, projection_axis));
  }

  constexpr bool mappedSum() const noexcept {
    if (op == TensorOp::MappedSum || op == TensorOp::ProjectedMappedSum ||
        op == TensorOp::BridgedMappedSum)
      return !axis && fusionInputs();
    return (op == TensorOp::MappedSumAxis || op == TensorOp::ProjectedMappedSumAxis ||
            op == TensorOp::BridgedMappedSumAxis) &&
           rank >= 2 && axis < rank && fusionInputs();
  }

  constexpr bool mapPair() const noexcept {
    return (op == TensorOp::MapPair || op == TensorOp::ProjectedMapPair) &&
           fusionInputs() && mapCode(axis);
  }

  constexpr bool fusedMap() const noexcept { return mappedSum() || mapPair(); }

  constexpr bool valid() const noexcept {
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
    case TensorOp::ProjectedMapPair:
    case TensorOp::ProjectedMappedSum:
    case TensorOp::ProjectedMappedSumAxis:
    case TensorOp::BridgedMappedSum:
    case TensorOp::BridgedMappedSumAxis:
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
      return projectionFits(rhs_rank, rank, axis) && !axis2;
    case TensorOp::SwapAxes:
      return rank >= 2 && !rhs_rank && axis < rank && axis2 < rank && axis != axis2;
    case TensorOp::ReshapeLike:
      return rhs_rank && !axis && !axis2;
    case TensorOp::SelectCmp:
      return rank == rhs_rank && axis < 6 && !axis2;
    case TensorOp::ScalarSub:
    case TensorOp::ScalarDiv:
    case TensorOp::ScalarSqrt:
    case TensorOp::ScalarIterate:
    case TensorOp::TensorIterate:
    case TensorOp::ContractIterate:
    case TensorOp::SlicedContractIterate:
    case TensorOp::ScalarExp:
      return false;
    }
    return false;
  }
};

// Preserve both arithmetic bytes (or the reduction axis) of a checked dense
// fusion. Reject an already projected signature and out-of-range fields before
// packing, including values that would wrap when shifted.
constexpr std::uint64_t projectedFusionSpec(std::uint64_t dense, std::uint64_t smallRank,
                                           std::uint64_t offset) noexcept {
  const TensorSignature sig(dense);
  if (!sig.fusedMap() || !TensorSignature::projectionFits(sig.rank, smallRank, offset)) return 0;
  TensorOp op{};
  switch (sig.op) {
  case TensorOp::MapPair: op = TensorOp::ProjectedMapPair; break;
  case TensorOp::MappedSum: op = TensorOp::ProjectedMappedSum; break;
  case TensorOp::MappedSumAxis: op = TensorOp::ProjectedMappedSumAxis; break;
  default: return 0;
  }
  return tensorSpec(op, sig.rank, smallRank, sig.axis, sig.axis2) | (offset << 40);
}

constexpr std::uint64_t bridgedFusionSpec(std::uint64_t dense, std::uint64_t smallRank,
                                         std::uint64_t offset) noexcept {
  const TensorSignature sig(dense);
  if ((sig.op != TensorOp::MappedSum && sig.op != TensorOp::MappedSumAxis) ||
      !sig.mappedSum() || !TensorSignature::projectionFits(sig.rank, smallRank, offset))
    return 0;
  const auto op = sig.op == TensorOp::MappedSum ? TensorOp::BridgedMappedSum
                                               : TensorOp::BridgedMappedSumAxis;
  return tensorSpec(op, sig.rank, sig.rhs_rank, sig.axis, sig.axis2) |
         (offset << 40) | (smallRank << 48);
}

} // namespace matcore::mdslc::runtime::closed_host_v1
#endif
