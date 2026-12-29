#ifndef MATCORE_MDSLC_CLOSED_HOST_DERIVED_PLAN_H
#define MATCORE_MDSLC_CLOSED_HOST_DERIVED_PLAN_H

#include "../frontend/ClosedRegionAdmission.h"
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace matcore::mdslc::codegen {

// Private storage actions, orthogonal to the mathematical recipe. Each
// requested action must have a nonempty ledger on the issued success path.
enum class TensorLifetime { Standard, Retire, Borrow, BorrowAndRetire };
constexpr bool borrowsInputs(TensorLifetime mode) noexcept {
  return mode == TensorLifetime::Borrow || mode == TensorLifetime::BorrowAndRetire;
}
constexpr bool retiresTemporaries(TensorLifetime mode) noexcept {
  return mode == TensorLifetime::Retire || mode == TensorLifetime::BorrowAndRetire;
}
constexpr TensorLifetime lifetimeFor(bool borrow, bool retire) noexcept {
  if (borrow) return retire ? TensorLifetime::BorrowAndRetire : TensorLifetime::Borrow;
  return retire ? TensorLifetime::Retire : TensorLifetime::Standard;
}
constexpr bool validLifetime(TensorLifetime mode) noexcept {
  return mode == TensorLifetime::Standard || borrowsInputs(mode) || retiresTemporaries(mode);
}

// Private compilation choice, orthogonal to candidate/target selection.
enum class ClosedHostOptimization {
  None, PublicationReadForwarding, StrictFusedPair, ReuseLastUse, ProjectBroadcast,
  ProjectThenReuse, FuseMapSum, CarryReductions, FuseMapChain, FuseBroadcastReduction,
  UnrollIterate, VectorizeIterate, SliceIterate, StreamColumns
};
const char *closedHostOptimizationName(ClosedHostOptimization) noexcept;
constexpr bool projectsBroadcast(ClosedHostOptimization opt) noexcept {
  return opt == ClosedHostOptimization::ProjectBroadcast || opt == ClosedHostOptimization::ProjectThenReuse;
}
constexpr bool reusesLastUse(ClosedHostOptimization opt) noexcept {
  return opt == ClosedHostOptimization::ReuseLastUse || opt == ClosedHostOptimization::ProjectThenReuse;
}
constexpr bool fusesTensorMap(ClosedHostOptimization opt) noexcept {
  return opt == ClosedHostOptimization::FuseMapSum || opt == ClosedHostOptimization::FuseMapChain ||
         opt == ClosedHostOptimization::FuseBroadcastReduction;
}
constexpr bool isCoordinateSchedule(ClosedHostOptimization opt) noexcept {
  return opt == ClosedHostOptimization::UnrollIterate || opt == ClosedHostOptimization::VectorizeIterate;
}
constexpr bool isIterationSchedule(ClosedHostOptimization opt) noexcept {
  return isCoordinateSchedule(opt) || opt == ClosedHostOptimization::SliceIterate ||
         opt == ClosedHostOptimization::StreamColumns;
}
// Whole-state schedules do not admit seed loans.
constexpr bool supportsReadLoans(ClosedHostOptimization opt) noexcept {
  return opt == ClosedHostOptimization::None || fusesTensorMap(opt) || isCoordinateSchedule(opt);
}
constexpr bool isGeneralTensorOptimization(ClosedHostOptimization optimization) noexcept {
  return reusesLastUse(optimization) || projectsBroadcast(optimization) ||
         fusesTensorMap(optimization) || isIterationSchedule(optimization);
}

// A schedule over strict GEMV bodies does not require a general tensor kit.
constexpr bool isSourceMathOptimization(ClosedHostOptimization opt) noexcept {
  return isGeneralTensorOptimization(opt) || opt == ClosedHostOptimization::CarryReductions;
}

// Delimit physical work, not the length of a mathematical Program. The
// last edge supplies the private runtime shape signature; earlier opcodes
// remain part of the issuer's recipe, not an extension of the ABI.
inline constexpr unsigned maxMapChainOperations = 8;
// A compiler expansion budget, not a limit on the mathematical trip count.
inline constexpr unsigned maxUnrolledIterations = 8;

// Ordered one-based sites of an already verified straight-line Program.
// Projection and fusion record the guarded producer; reuse the consuming map.
struct TensorFrontiers {
  std::vector<std::uint64_t> projected, consumed, mapped, bridged, vectorized, sliced, streamed;
  std::map<std::uint64_t, unsigned> unrolled; // selected site -> source trip count
  bool bridges(std::uint64_t frontier) const;
  bool projects(std::uint64_t frontier) const;
  bool fusesMap(std::uint64_t frontier) const;
  bool guardOnly(std::uint64_t frontier) const {
    return projects(frontier) || fusesMap(frontier);
  }
  bool consumes(std::uint64_t frontier) const;
  bool operator==(const TensorFrontiers &) const = default;
};
bool deriveTensorFrontiers(const closed_region::Program &, const closed_region::RegionValueTypes &,
                           ClosedHostOptimization, TensorLifetime, TensorFrontiers &, std::string &error);

struct ClosedHostForwardedRead {
  std::uint64_t read_frontier = 0;
  // This dominating successful publication is the checked resource version.
  // Every later publication invalidates it, even to a distinct descriptor.
  std::uint64_t publication_frontier = 0;
  closed_region::Id resource = 0;
  closed_region::Id value = 0;
  bool operator==(const ClosedHostForwardedRead &) const = default;
};
// Original semantic IDs/frontiers only. The private issuer's row-panel recipe
// is a HOW decision, not a new mathematical operation or serialized authority.
struct ClosedHostStrictFusedPair {
  std::uint64_t first_frontier = 0;
  std::uint64_t second_frontier = 0;
  closed_region::Id a = 0, b = 0, d = 0;
  closed_region::Id intermediate = 0, result = 0;
  std::uint64_t a_read_frontier = 0, b_read_frontier = 0, d_read_frontier = 0;
  bool operator==(const ClosedHostStrictFusedPair &) const = default;
};
struct ClosedHostDerivedPlanResult;

// In-process immutable derivation only. Neither an editable Program, serialized
// attributes, an untrusted proposal nor a successful bool verifier can construct
// one. The payload owns its original admission seal. Consumption still replays
// exact source/witness pairing and recomputes bounded legality; it does not relax
// the original paired-witness contract or discharge a runtime predicate.
class ClosedHostDerivedPlan {
public:
  bool valid() const noexcept { return static_cast<bool>(payload_); }
  // Moved-from queries diagnose invalid use rather than dereference a payload.
  ClosedHostOptimization optimization() const;
  const std::vector<ClosedHostForwardedRead> &forwardedReads() const;
  const std::vector<ClosedHostStrictFusedPair> &strictFusedPairs() const;
  const TensorFrontiers &tensorFrontiers() const;
  const std::string &identity() const;
  const std::string &semanticIdentity() const;

private:
  struct Payload;
  explicit ClosedHostDerivedPlan(std::shared_ptr<const Payload>);
  std::shared_ptr<const Payload> payload_;
  friend ClosedHostDerivedPlanResult deriveClosedHostPlan(
      const frontend::AuthenticatedClosedRegionEvidence &, ClosedHostOptimization, TensorLifetime);
  friend bool verifyClosedHostPlan(
      const frontend::AuthenticatedClosedRegionEvidence &,
      const ClosedHostDerivedPlan &, std::string &);
};

struct ClosedHostDerivedPlanResult {
  std::optional<ClosedHostDerivedPlan> plan;
  std::string error;
  explicit operator bool() const { return plan.has_value(); }
};

ClosedHostDerivedPlanResult deriveClosedHostPlan(
    const frontend::AuthenticatedClosedRegionEvidence &,
    ClosedHostOptimization = ClosedHostOptimization::None,
    TensorLifetime = TensorLifetime::Standard);
bool verifyClosedHostPlan(const frontend::AuthenticatedClosedRegionEvidence &,
                          const ClosedHostDerivedPlan &, std::string &error);

// Untrusted diagnostic/test proposal. Complete canonical-list equality is
// required, including count/order and original frontier numbering. This returns
// no seal or executable authority: the issuer always recomputes its own plan.
bool verifyClosedHostForwardingProposal(
    const frontend::AuthenticatedClosedRegionEvidence &, ClosedHostOptimization,
    const std::vector<ClosedHostForwardedRead> &, std::string &error);
bool verifyClosedHostFusedPairProposal(
    const frontend::AuthenticatedClosedRegionEvidence &, ClosedHostOptimization,
    const std::vector<ClosedHostStrictFusedPair> &, std::string &error);

} // namespace matcore::mdslc::codegen
#endif
