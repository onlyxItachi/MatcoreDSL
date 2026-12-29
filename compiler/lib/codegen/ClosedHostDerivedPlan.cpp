#include "ClosedHostDerivedPlan.h"
#include "MapInputs.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace matcore::mdslc::codegen {
namespace {
bool lastUseInStraightLine(const closed_region::Region &region, closed_region::Id id,
                           std::uint64_t frontier, std::uint64_t *laterUse = nullptr) {
  using namespace closed_region;
  const auto usesValue = [&](const Dimension &dim) {
    return (dim.kind == Dimension::Kind::ValueRows || dim.kind == Dimension::Kind::ValueColumns ||
            dim.kind == Dimension::Kind::ValueAxis) && dim.reference == id;
  };
  std::uint64_t position = 0;
  for (const auto &op : region.body) {
    if (op.kind == Operation::Kind::ShapeIf || !op.then_body.empty() ||
        !op.else_body.empty() || !op.helper_calls.empty()) return false;
    // Repeated operands at this same frontier (e.g. d*d) are not later
    // uses. A shape-only RHS, dead computation or deferred extent still is.
    if (++position > frontier &&
        (op.lhs == id || op.rhs == id || op.on_true == id || op.on_false == id ||
         std::any_of(op.read_extents.begin(), op.read_extents.end(), usesValue))) {
      if (laterUse) *laterUse = position;
      return false;
    }
  }
  return true;
}
bool mayConsumeLhs(const closed_region::Region &region, const closed_region::RegionValueTypes &types,
                   std::uint64_t frontier) {
  using namespace closed_region;
  if (!frontier || frontier > region.body.size()) return false;
  const auto &site = region.body[frontier - 1];
  return site.kind == Operation::Kind::ElementwiseBinary &&
         site.numerical_profile == NumericalProfile::StrictF32 && site.lhs &&
         types.contains(site.lhs) && types.at(site.lhs).kind == ValueKind::Tensor &&
         lastUseInStraightLine(region, site.lhs, frontier);
}

// A checked dense map can stay virtual until the next site. One
// *consumer* is required, not one use: op(p,p) uses the SSA element twice.
bool mayFuseMap(const closed_region::Region &region, const closed_region::RegionValueTypes &types,
                std::uint64_t frontier, const closed_region::Operation *chainRoot,
                std::uint64_t *laterUse, bool throughBroadcast = false) {
  using namespace closed_region;
  if (!frontier || frontier >= region.body.size()) return false;
  const auto &map = region.body[frontier - 1];
  const auto next = frontier + throughBroadcast;
  if (next >= region.body.size()) return false;
  const auto &consumer = region.body[next];
  const auto strictBinary = [](const Operation &op) {
    if (op.kind != Operation::Kind::ElementwiseBinary) return false;
    switch (op.elementwise) {
    case ElementwiseKind::Add:
    case ElementwiseKind::Sub:
    case ElementwiseKind::Mul:
    case ElementwiseKind::Div: return true;
    default: return false;
    }
  };
  if (!strictBinary(map) || !map.result ||
      map.numerical_profile != NumericalProfile::StrictF32 ||
      consumer.numerical_profile != NumericalProfile::StrictF32)
    return false;
  // Only the chain policy admits an additional binary consumer. The
  // original map/sum selector still proves a single adjacent fold.
  if (throughBroadcast) {
    const auto &grid = region.body[frontier];
    if (!chainRoot || grid.kind != Operation::Kind::Broadcast || grid.rhs != map.result ||
        !strictBinary(consumer) || consumer.lhs != map.result || consumer.rhs != grid.result)
      return false;
  } else if (chainRoot && strictBinary(consumer)) {
    if (!tensor::mapInputs(*chainRoot, map.result, consumer, types)) return false;
  } else if (consumer.lhs != map.result || consumer.rhs ||
             (consumer.kind != Operation::Kind::Sum && consumer.kind != Operation::Kind::ReduceAxis)) {
    return false;
  }
  const auto result = types.find(map.result);
  if (result == types.end() || result->second.kind != ValueKind::Tensor ||
      result->second.element != ElementType::F32) return false;
  // The result inherits the lhs type. A dynamic rhs extent can match
  // a known lhs extent (or vice versa). The Program verifier rejects
  // static contradictions; the checked map still compares every extent.
  const auto rank = result->second.shape.extents.size();
  const auto lhs = types.find(map.lhs), rhs = types.find(map.rhs);
  const bool scalar = chainRoot && chainRoot != &map && tensor::scalarValue(types, map.rhs);
  const bool tensorRhs = rhs != types.end() && rhs->second.kind == ValueKind::Tensor &&
                         rhs->second.element == ElementType::F32 && rhs->second.shape.extents.size() == rank;
  return map.lhs && map.rhs && lhs != types.end() && lhs->second == result->second &&
         (scalar || tensorRhs) &&
         rank && rank <= maxDenseRank &&
         (consumer.kind != Operation::Kind::ReduceAxis || (rank > 1 && consumer.axis < rank)) &&
         lastUseInStraightLine(region, map.result, next + 1, laterUse);
}

bool mayProjectBroadcast(const closed_region::Region &region, const closed_region::RegionValueTypes &types,
                         std::uint64_t frontier, bool eitherSide = false) {
  using namespace closed_region;
  if (!frontier || frontier >= region.body.size()) return false;
  const auto &producer = region.body[frontier - 1];
  const auto &map = region.body[frontier];
  const bool right = map.lhs == producer.rhs && map.rhs == producer.result;
  const bool left = map.lhs == producer.result && map.rhs == producer.rhs;
  if (producer.kind != Operation::Kind::Broadcast || map.kind != Operation::Kind::ElementwiseBinary ||
      producer.numerical_profile != NumericalProfile::StrictF32 ||
      map.numerical_profile != NumericalProfile::StrictF32 ||
      !(right || (eitherSide && left)) || map.lhs == map.rhs)
    return false;
  switch (map.elementwise) {
  case ElementwiseKind::Add:
  case ElementwiseKind::Sub:
  case ElementwiseKind::Mul:
  case ElementwiseKind::Div: break;
  default: return false;
  }
  for (Id id : {producer.lhs, producer.rhs, producer.result, map.result}) {
    const auto type = types.find(id);
    if (!id || type == types.end() || type->second.kind != ValueKind::Tensor ||
        type->second.element != ElementType::F32) return false;
  }
  const auto &large = types.at(producer.rhs);
  const auto rank = large.shape.extents.size();
  const auto smallRank = types.at(producer.lhs).shape.extents.size();
  // The verified broadcast and map each preserve like's type, not a static
  // proof of equality of the projected dynamic axes. Check those at runtime.
  return smallRank && smallRank < rank && rank <= maxDenseRank && producer.axis <= rank - smallRank &&
         types.at(producer.result) == large && types.at(map.result) == large &&
         lastUseInStraightLine(region, producer.result, frontier + 1);
}

// A shape use is not a license to skip a producer. Here and only here,
// the next two operations prove what it means: broadcast(W,P) consumes
// P's shape; map(P,grid) consumes its elements. Nothing else may use
// either value. The tensor/tensor root and every later map preserve the
// full shape, so the original lhs can witness those checks at run time.
std::uint64_t matchBroadcastFold(const closed_region::Region &region,
                                 const closed_region::RegionValueTypes &types,
                                 std::uint64_t first, TensorFrontiers &sites) {
  using namespace closed_region;
  using Kind = Operation::Kind;
  const auto &root = region.body.at(first - 1);
  Id scalar = 0;
  std::uint64_t bridge = 0, pos = first;
  for (unsigned maps = 1; maps < maxMapChainOperations && pos < region.body.size(); ++maps) {
    const auto &map = region.body[pos - 1];
    const auto &next = region.body[pos];
    if (!bridge && next.kind == Kind::Broadcast) {
      if (!mayProjectBroadcast(region, types, pos + 1) || next.rhs != map.result ||
          !mayFuseMap(region, types, pos, &root, nullptr, true)) return 0;
      bridge = pos + 1;
      pos += 2;
      continue;
    }
    if (!mayFuseMap(region, types, pos, &root, nullptr)) return 0;
    if (next.kind == Kind::Sum || next.kind == Kind::ReduceAxis) {
      if (!bridge) return 0;
      sites.bridged.push_back(bridge);
      sites.projected.push_back(bridge);
      for (auto f = first; f <= pos; ++f)
        if (f != bridge) sites.mapped.push_back(f);
      return pos + 1;
    }
    // No fourth tensor role: the full-shape roots are consumed exactly
    // once in the element expression. Preserve PP and one scalar SSA.
    if (next.lhs != map.result) return 0;
    if (next.rhs != map.result) {
      if (!tensor::scalarValue(types, next.rhs) || (scalar && scalar != next.rhs)) return 0;
      scalar = next.rhs;
    }
    ++pos;
  }
  return 0;
}

} // namespace

bool TensorFrontiers::bridges(std::uint64_t frontier) const {
  return std::binary_search(bridged.begin(), bridged.end(), frontier);
}
bool TensorFrontiers::projects(std::uint64_t frontier) const {
  return std::binary_search(projected.begin(), projected.end(), frontier);
}
bool TensorFrontiers::consumes(std::uint64_t frontier) const {
  return std::binary_search(consumed.begin(), consumed.end(), frontier);
}
bool TensorFrontiers::fusesMap(std::uint64_t frontier) const {
  return std::binary_search(mapped.begin(), mapped.end(), frontier);
}

bool deriveTensorFrontiers(const closed_region::Program &program, const closed_region::RegionValueTypes &types,
                           ClosedHostOptimization optimization, TensorLifetime lifetime,
                           TensorFrontiers &out, std::string &error) {
  if (program.regions.size() != 1) {
    error = "expected one verified region for tensor optimization";
    return false;
  }
  const auto &region = program.regions.front();
  TensorFrontiers sites;
  const auto name = closedHostOptimizationName(optimization);
  if (!name || !isGeneralTensorOptimization(optimization) || !validLifetime(lifetime)) {
    error = "expected a tensor optimization";
    return false;
  }
  if (optimization == ClosedHostOptimization::StreamColumns) {
    // The last free coordinate must be the last axis of the RHS, for
    // both a standalone contraction and the actual body of an iteration.
    using namespace closed_region;
    if (lifetime != TensorLifetime::Standard) {
      error = "stream-columns requires standard owned inputs"; return false;
    }
    for (std::size_t i = 0; i < region.body.size(); ++i) {
      const auto &op = region.body[i];
      const auto *dot = &op;
      auto right = op.rhs;
      if (op.kind == Operation::Kind::Iterate) {
        if (!op.iteration || op.iteration->domain != Iteration::Domain::WholeState ||
            op.iteration->body.size() != 1) {
          error = "stream-columns requires whole-state contraction steps"; return false;
        }
        dot = &op.iteration->body.front();
        // Checked body operands 1 and 2 denote state and fixed matrix.
        right = dot->rhs == 1 ? op.lhs : op.rhs;
      } else if (op.kind != Operation::Kind::Contract) continue;
      auto rhs = types.find(right);
      if (dot->kind != Operation::Kind::Contract || rhs == types.end() ||
          rhs->second.kind != ValueKind::Tensor || dot->axis2 + 1 >= rhs->second.shape.extents.size()) {
        error = "stream-columns requires a free final RHS axis for every contraction"; return false;
      }
      sites.streamed.push_back(i + 1);
    }
    if (sites.streamed.empty()) {
      error = "stream-columns requires a contraction"; return false;
    }
    out = std::move(sites);
    return true;
  }
  if (optimization == ClosedHostOptimization::SliceIterate) {
    // A right contraction changes only the last axis. Each fixed tuple
    // of leading coordinates has an independent trajectory. This is a
    // physical traversal of a verified recurrence, not a new source op.
    using namespace closed_region;
    if (lifetime != TensorLifetime::Standard) {
      error = "slice-iterate requires standard owned inputs"; return false;
    }
    for (std::size_t i = 0; i < region.body.size(); ++i) {
      const auto &op = region.body[i];
      if (op.kind != Operation::Kind::Iterate) continue;
      const auto value = types.find(op.lhs);
      if (!op.iteration || op.iteration->domain != Iteration::Domain::WholeState ||
          op.iteration->body.size() != 1 || value == types.end() ||
          value->second.kind != ValueKind::Tensor || value->second.shape.extents.size() < 2 ||
          op.iteration->body.front().lhs != 1) {
        error = "slice-iterate requires every step to contract a rank 2-8 state on the right";
        return false;
      }
      sites.sliced.push_back(i + 1);
    }
    if (sites.sliced.empty()) {
      error = "slice-iterate requires a right-edge iteration"; return false;
    }
    out = std::move(sites);
    return true;
  }
  for (const auto &op : region.body) {
    if (op.kind != closed_region::Operation::Kind::Iterate) continue;
    auto rhs = types.find(op.rhs);
    if (rhs == types.end() || rhs->second.kind != closed_region::ValueKind::Scalar) {
      error = "iterate with a tensor invariant requires --optimization none"; return false;
    }
  }
  if (optimization == ClosedHostOptimization::VectorizeIterate) {
    if (retiresTemporaries(lifetime)) {
      error = "vectorize-iterate cannot retire temporaries";
      return false;
    }
    // Checked dense steps have one identity-indexed state, an invariant
    // scalar and no action or read of any other coordinate in the body.
    for (std::size_t i = 0; i < region.body.size(); ++i) {
      const auto &op = region.body[i];
      if (op.kind != closed_region::Operation::Kind::Iterate) continue;
      const auto value = types.find(op.result);
      if (!op.iteration || value == types.end()) {
        error = "missing checked iteration type"; return false;
      }
      if (value->second.kind == closed_region::ValueKind::Tensor) sites.vectorized.push_back(i + 1);
    }
    if (sites.vectorized.empty()) {
      error = "vectorize-iterate requires at least one dense iteration";
      return false;
    }
  } else if (optimization == ClosedHostOptimization::UnrollIterate) {
    if (retiresTemporaries(lifetime)) {
      error = "unroll-iterate cannot retire temporaries";
      return false;
    }
    for (std::size_t i = 0; i < region.body.size(); ++i) {
      const auto &op = region.body[i];
      if (op.kind != closed_region::Operation::Kind::Iterate || !op.iteration) continue;
      const auto &count = op.iteration->count;
      if (count.kind == closed_region::Dimension::Kind::Literal && count.literal &&
          count.literal <= maxUnrolledIterations)
        sites.unrolled.emplace(i + 1, static_cast<unsigned>(count.literal));
    }
    if (sites.unrolled.empty()) {
      error = "unroll-iterate requires a literal step count between 1 and " +
              std::to_string(maxUnrolledIterations);
      return false;
    }
  } else if (optimization == ClosedHostOptimization::FuseBroadcastReduction) {
    for (std::size_t first = 1; first < region.body.size();) {
      const auto end = matchBroadcastFold(region, types, first, sites);
      first = end ? end + 1 : first + 1;
    }
    if (sites.bridged.empty()) {
      error = "fuse-broadcast-reduction requires an exclusive strict map, broadcast, map and ordered sum";
      return false;
    }
  } else if (fusesTensorMap(optimization)) {
    const bool chain = optimization == ClosedHostOptimization::FuseMapChain;
    // Projecting a formerly materialized left operand can remove the only
    // early release or move the small input's last use to the final call.
    // A final effect consumes at most one tensor. The distinct full and
    // small inputs therefore leave a real earlier retirement opportunity,
    // even when the run uses both until its terminal. Do not regress an
    // existing --retire-temporaries request on a trailing math/shape use.
    using Kind = closed_region::Operation::Kind;
    const bool endsInEffect = !region.body.empty() &&
                              (region.body.back().kind == Kind::Publish ||
                               region.body.back().kind == Kind::PublishScalar ||
                               region.body.back().kind == Kind::Observe);
    // A left-rooted run previously materialized the broadcast, and both
    // original inputs could borrow. A projected root cannot keep these
    // loans. Preserve that existing schedule across the entire request:
    // two candidates must not each rely on the other to retain a loan.
    const bool allowLeft = endsInEffect && !borrowsInputs(lifetime);
    // Both callers have verified source identities and site bounds.
    const auto location = [&](const closed_region::Operation &op) {
      const auto &site = op.site;
      return " at " + program.source_files.at(site.file_id - 1).path + ":" +
             std::to_string(site.line) + ":" + std::to_string(site.column);
    };
    // Keep the first otherwise matching edge rejected for liveness.
    // A later eligible run still wins; never turn this note into a veto.
    std::uint64_t producer = 0, laterUse = 0;
    // Scan left to right. A use outside the immediate consumer (including
    // a shape use) ends the run. Reductions can only be terminal.
    for (std::size_t first = 1; first < region.body.size();) {
      auto last = first;
      closed_region::Id scalar = 0;
      while (mayFuseMap(region, types, last, chain ? &region.body[first - 1] : nullptr,
                        producer ? nullptr : &laterUse)) {
        const auto &use = region.body[last];
        if (use.kind == closed_region::Operation::Kind::ElementwiseBinary &&
            tensor::scalarValue(types, use.rhs)) {
          if (scalar && scalar != use.rhs) {
            error = "fuse-map-chain supports at most one distinct scalar SSA operand per run" +
                    location(use);
            return false;
          }
          scalar = use.rhs;
        }
        ++last;
        if (last - first + 1 > maxMapChainOperations) {
          error = "fuse-map-chain exceeds the eight-operation issuance bound" + location(use);
          return false;
        }
      }
      if (laterUse && !producer) producer = last;
      if (last > first) {
        // Only a broadcast used exclusively by this root may lose its
        // storage. An unrelated projection elsewhere is not part of a run.
        if (chain && mayProjectBroadcast(region, types, first - 1, /*eitherSide=*/allowLeft))
          sites.projected.push_back(first - 1);
        for (auto f = first; f < last; ++f) sites.mapped.push_back(f);
      }
      first = last + 1;
    }
    if (sites.mapped.empty()) {
      error = chain
                  ? "fuse-map-chain requires an adjacent strict dense binary map and compatible map or sum"
                  : "fuse-map-sum requires an adjacent sole-use tensor-tensor binary map and strict sum";
      if (producer) {
        const auto &use = region.body[laterUse - 1];
        error += "; map at frontier " + std::to_string(producer) + " is still needed at frontier " +
                 std::to_string(laterUse);
        if (use.kind == closed_region::Operation::Kind::Read) error += " (read extent)";
        error += location(use);
      }
      return false;
    }
  }
  if (projectsBroadcast(optimization)) {
    for (std::size_t f = 1; f <= region.body.size(); ++f)
      if (mayProjectBroadcast(region, types, f)) sites.projected.push_back(f);
    if (sites.projected.empty()) {
      error = std::string(name) + " requires at least one eligible adjacent broadcast and binary map";
      return false;
    }
  }
  if (reusesLastUse(optimization)) {
    // Projection extends the small operand's use from the guard p through
    // the fresh consumer p+1. No site lies between them. For any other
    // consuming map the original use at p already excludes earlier takes.
    // This argument requires adjacency and straight-line source order.
    for (std::size_t f = 1; f <= region.body.size(); ++f)
      if (!sites.projects(f - 1) && mayConsumeLhs(region, types, f))
        sites.consumed.push_back(f);
    if (sites.consumed.empty()) {
      error = std::string(name) + " requires at least one eligible last-use binary lhs";
      return false;
    }
  }
  out = std::move(sites);
  return true;
}

namespace {
namespace cr = closed_region;
constexpr unsigned plan_revision = 2;
// Binds this derivation to the reviewed strict pair issuer/adapter contract.
// It does not encode that issuer's panel width into semantic Program records.
constexpr unsigned strict_pair_contract_revision = 1;

std::string hash(const std::string &bytes) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
}
bool digest(const std::string &value) {
  return value.size() == 64 &&
         std::all_of(value.begin(), value.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}
struct Snapshot {
  std::string semantic_sha256;
  std::string host_context_identity;
  TensorFrontiers tensor_frontiers;
};

// These two historical optimizers were qualified only on the original
// rank-two vocabulary. Refuse an unsupported mixed region wholesale, including
// dead operations, unused descriptors and both arms of shape control.
bool legacyOptimizationBody(const std::vector<cr::Operation> &body) {
  for (const auto &op : body) {
    switch (op.kind) {
    case cr::Operation::Kind::Read:
      if (op.read_extents.size() != 2) return false;
      break;
    case cr::Operation::Kind::Gemm:
    case cr::Operation::Kind::Publish:
    case cr::Operation::Kind::Observe:
      break;
    case cr::Operation::Kind::ShapeIf:
      if (!legacyOptimizationBody(op.then_body) || !legacyOptimizationBody(op.else_body)) return false;
      break;
    case cr::Operation::Kind::SelectCmp:
    case cr::Operation::Kind::ReshapeLike:
    case cr::Operation::Kind::Broadcast:
    case cr::Operation::Kind::Contract:
    case cr::Operation::Kind::ElementwiseBinary:
    case cr::Operation::Kind::Max:
    case cr::Operation::Kind::MaxAxis:
    case cr::Operation::Kind::Exp:
    case cr::Operation::Kind::SwapAxes:
    case cr::Operation::Kind::Sqrt:
    case cr::Operation::Kind::ReduceAxis:
    case cr::Operation::Kind::Sum:
    case cr::Operation::Kind::Gemv:
    case cr::Operation::Kind::Dot:
    case cr::Operation::Kind::Iterate:
    case cr::Operation::Kind::ScalarMul:
    case cr::Operation::Kind::ScalarAdd:
    case cr::Operation::Kind::ReadScalar:
    case cr::Operation::Kind::PublishScalar:
    default: return false;
    }
  }
  return true;
}

bool authenticatedSnapshot(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedHostOptimization optimization, TensorLifetime lifetime, Snapshot &snapshot,
    std::string &error) {
  if (!validLifetime(lifetime)) {
    error = "unknown tensor lifetime";
    return false;
  }
  // This query also rejects a moved-from evidence before payload access.
  if (!evidence.hasHostContext()) {
    error = "closed host derivation requires authenticated real host context";
    return false;
  }
  const auto &program = evidence.program();
  const auto &host = evidence.hostContextIdentity();
  if (program.regions.size() != 1 || !digest(program.source_sha256) ||
      !host.starts_with("sha256:") || !digest(host.substr(7))) {
    error = "closed host derivation requires one region and complete identities";
    return false;
  }
  mlir::MLIRContext context;
  auto witness = cr::buildModule(program, context);
  if (!witness) { error = witness.error; return false; }
  if (!frontend::verifyClosedRegionMatchesEvidence(evidence, *witness.module, error))
    return false;
  const auto &region = program.regions.front();
  if (optimization != ClosedHostOptimization::None &&
      !isIterationSchedule(optimization) &&
      std::any_of(region.body.begin(), region.body.end(), [&](const auto &op) {
        if (op.kind != cr::Operation::Kind::Iterate) return false;
        // Carry is a reduction policy, not a general iteration schedule.
        // Do not grant its eligibility to a pointwise sibling.
        return optimization != ClosedHostOptimization::CarryReductions ||
               lifetime != TensorLifetime::Standard || !op.iteration ||
               op.iteration->domain != cr::Iteration::Domain::WholeState;
      })) {
    error = "iterate currently requires --optimization none or an eligible iteration schedule"; return false;
  }
  if (isSourceMathOptimization(optimization)) {
    if (!evidence.entryBinding() || !evidence.entryBinding()->value_helpers.empty()) {
      error = std::string(closedHostOptimizationName(optimization)) +
              " requires one named straight-line region without helpers";
      return false;
    }
    cr::VerifiedProgramTypes facts;
    if (!cr::verifyProgram(program,error,&facts)) return false;
    if (isGeneralTensorOptimization(optimization) &&
        !deriveTensorFrontiers(program, facts.regions.front(), optimization, lifetime,
                               snapshot.tensor_frontiers, error)) return false;
  } else if (optimization != ClosedHostOptimization::None &&
      (evidence.hasMatrixViewParameter() || !region.scalar_parameters.empty() || !legacyOptimizationBody(region.body) ||
       !std::all_of(region.resources.begin(), region.resources.end(), [](const auto &resource) {
         return resource.type == cr::ValueType::tensor(cr::ElementType::F32, 2);
       }))) {
    error = "requested closed optimization is not qualified for typed resources or non-GEMM math";
    return false;
  }
  snapshot.semantic_sha256 = hash(cr::printModule(*witness.module));
  snapshot.host_context_identity = host;
  return true;
}

// One current binding is sufficient: all descriptors MAY alias. Reads, GEMMs
// and owning observations do not write host resources. No descriptor inequality
// supplies disjointness. A branch is a conservative entry/join barrier; its own
// straight-line sub-body may establish a fresh local dominating publication.
class Derivation {
public:
  void body(const std::vector<cr::Operation> &operations) {
    for (const auto &operation : operations) {
      const auto frontier = next_frontier_++;
      switch (operation.kind) {
      case cr::Operation::Kind::Read:
        if (current_ && current_->resource == operation.resource) {
          auto forwarding = *current_;
          forwarding.read_frontier = frontier;
          reads_.push_back(forwarding);
        }
        break;
      case cr::Operation::Kind::Publish:
        current_ = ClosedHostForwardedRead{
            0, frontier, operation.resource, operation.lhs};
        break;
      case cr::Operation::Kind::PublishScalar:
        // Not eligible for forwarding. A scalar write may alias any resource.
        current_.reset();
        break;
      case cr::Operation::Kind::ShapeIf:
        current_.reset();
        body(operation.then_body);
        current_.reset();
        body(operation.else_body);
        current_.reset();
        break;
      case cr::Operation::Kind::Gemm:
      case cr::Operation::Kind::SelectCmp:
      case cr::Operation::Kind::ReshapeLike:
      case cr::Operation::Kind::Broadcast:
      case cr::Operation::Kind::Contract:
      case cr::Operation::Kind::ElementwiseBinary:
      case cr::Operation::Kind::Max:
      case cr::Operation::Kind::MaxAxis:
      case cr::Operation::Kind::Exp:
      case cr::Operation::Kind::SwapAxes:
      case cr::Operation::Kind::Sqrt:
      case cr::Operation::Kind::ReduceAxis:
      case cr::Operation::Kind::Sum:
      case cr::Operation::Kind::Gemv:
      case cr::Operation::Kind::Dot:
      case cr::Operation::Kind::Iterate:
      case cr::Operation::Kind::ScalarMul:
      case cr::Operation::Kind::ScalarAdd: // never selected: envelope checked before derivation
      case cr::Operation::Kind::ReadScalar:
      case cr::Operation::Kind::Observe:
        break;
      }
    }
  }
  std::vector<ClosedHostForwardedRead> take() { return std::move(reads_); }
private:
  std::uint64_t next_frontier_ = 1;
  std::optional<ClosedHostForwardedRead> current_;
  std::vector<ClosedHostForwardedRead> reads_;
};

std::vector<ClosedHostForwardedRead> deriveReads(
    const cr::Program &program, ClosedHostOptimization optimization) {
  if (optimization != ClosedHostOptimization::PublicationReadForwarding) return {};
  Derivation derivation;
  derivation.body(program.regions.front().body);
  return derivation.take();
}

using UseCounts = std::map<cr::Id, std::uint64_t>;
void dimensionUse(const cr::Dimension &dimension, UseCounts &uses) {
  if (dimension.kind == cr::Dimension::Kind::ValueRows ||
      dimension.kind == cr::Dimension::Kind::ValueColumns ||
      dimension.kind == cr::Dimension::Kind::ValueAxis)
    ++uses[dimension.reference];
}
void countUses(const std::vector<cr::Operation> &body, UseCounts &uses) {
  for (const auto &operation : body) {
    switch (operation.kind) {
    case cr::Operation::Kind::Read:
      for (const auto &dim : operation.read_extents) dimensionUse(dim, uses);
      break;
    case cr::Operation::Kind::SelectCmp:
      ++uses[operation.on_true];
      ++uses[operation.on_false];
      [[fallthrough]];
    case cr::Operation::Kind::ReshapeLike:
    case cr::Operation::Kind::Broadcast:
    case cr::Operation::Kind::Contract:
    case cr::Operation::Kind::ElementwiseBinary:
    case cr::Operation::Kind::Gemm:
    case cr::Operation::Kind::Gemv:
    case cr::Operation::Kind::Dot:
    case cr::Operation::Kind::Iterate:
    case cr::Operation::Kind::ScalarMul:
    case cr::Operation::Kind::ScalarAdd:
      ++uses[operation.lhs];
      ++uses[operation.rhs];
      break;
    case cr::Operation::Kind::Publish:
    case cr::Operation::Kind::PublishScalar:
    case cr::Operation::Kind::Max:
    case cr::Operation::Kind::MaxAxis:
    case cr::Operation::Kind::Exp:
    case cr::Operation::Kind::SwapAxes:
    case cr::Operation::Kind::Sqrt:
    case cr::Operation::Kind::ReduceAxis:
    case cr::Operation::Kind::Sum:
      ++uses[operation.lhs];
      break;
    case cr::Operation::Kind::ReadScalar:
    case cr::Operation::Kind::Observe:
      break;
    case cr::Operation::Kind::ShapeIf:
      dimensionUse(operation.condition_lhs, uses);
      dimensionUse(operation.condition_rhs, uses);
      countUses(operation.then_body, uses);
      countUses(operation.else_body, uses);
      break;
    }
  }
}

class PairDerivation {
public:
  explicit PairDerivation(const UseCounts &uses) : uses_(uses) {}
  void body(const std::vector<cr::Operation> &operations,
            std::map<cr::Id, std::uint64_t> reads = {}) {
    for (std::size_t index = 0; index < operations.size(); ++index) {
      const auto &operation = operations[index];
      const auto frontier = next_frontier_++;
      if (operation.kind == cr::Operation::Kind::Read)
        reads.emplace(operation.result, frontier);
      if (operation.kind == cr::Operation::Kind::ShapeIf) {
        // Each arm inherits only dominating immutable snapshots. Sibling-local
        // definitions never escape; both arms still consume original IDs.
        body(operation.then_body, reads);
        body(operation.else_body, reads);
      }
      if (index + 1 == operations.size() ||
          operation.kind != cr::Operation::Kind::Gemm ||
          operation.numerical_profile != cr::NumericalProfile::StrictF32)
        continue;
      const auto &consumer = operations[index + 1];
      const auto use = uses_.find(operation.result);
      if (consumer.kind != cr::Operation::Kind::Gemm ||
          consumer.numerical_profile != cr::NumericalProfile::StrictF32 ||
          consumer.lhs != operation.result || use == uses_.end() || use->second != 1 ||
          !reads.contains(operation.lhs) || !reads.contains(operation.rhs) ||
          !reads.contains(consumer.rhs))
        continue;
      pairs_.push_back({frontier, next_frontier_++, operation.lhs, operation.rhs,
                        consumer.rhs, operation.result, consumer.result,
                        reads.at(operation.lhs), reads.at(operation.rhs),
                        reads.at(consumer.rhs)});
      ++index; // Nonoverlapping, exactly adjacent windows only.
    }
  }
  std::vector<ClosedHostStrictFusedPair> take() { return std::move(pairs_); }
private:
  const UseCounts &uses_;
  std::uint64_t next_frontier_ = 1;
  std::vector<ClosedHostStrictFusedPair> pairs_;
};

std::vector<ClosedHostStrictFusedPair> derivePairs(
    const cr::Program &program, ClosedHostOptimization optimization) {
  if (optimization != ClosedHostOptimization::StrictFusedPair) return {};
  UseCounts uses;
  countUses(program.regions.front().body, uses);
  PairDerivation derivation(uses);
  derivation.body(program.regions.front().body);
  return derivation.take();
}

std::string planIdentity(const Snapshot &snapshot, ClosedHostOptimization optimization,
                         const std::vector<ClosedHostForwardedRead> &reads,
                         const std::vector<ClosedHostStrictFusedPair> &pairs) {
  std::ostringstream bytes;
  bytes << "matcore.closed_host.derived_plan:" << plan_revision << ':'
        << closedHostOptimizationName(optimization) << ':'
        << snapshot.semantic_sha256 << ':' << snapshot.host_context_identity
        << ':' << reads.size();
  for (const auto &read : reads)
    bytes << ':' << read.read_frontier << ':' << read.publication_frontier
          << ':' << read.resource << ':' << read.value;
  bytes << ':' << strict_pair_contract_revision << ':' << pairs.size();
  for (const auto &pair : pairs)
    bytes << ':' << pair.first_frontier << ':' << pair.second_frontier
          << ':' << pair.a << ':' << pair.b << ':' << pair.d
          << ':' << pair.intermediate << ':' << pair.result
          << ':' << pair.a_read_frontier << ':' << pair.b_read_frontier
          << ':' << pair.d_read_frontier;
  const auto &sites = snapshot.tensor_frontiers;
  if (!sites.streamed.empty()) {
    bytes << ":stream-columns-v1:" << sites.streamed.size();
    for (auto site : sites.streamed) bytes << ':' << site;
  }
  if (!sites.sliced.empty()) {
    bytes << ":slice-iterate-right-v1:" << sites.sliced.size();
    for (auto site : sites.sliced) bytes << ':' << site;
  }
  if (!sites.vectorized.empty()) {
    bytes << ":vectorize-iterate-x4-v1:" << sites.vectorized.size();
    for (auto site : sites.vectorized) bytes << ':' << site;
  }
  if (!sites.unrolled.empty()) {
    bytes << ":unroll-iterate-v1:" << sites.unrolled.size();
    for (const auto &[site, count] : sites.unrolled) bytes << ':' << site << ':' << count;
  }
  if (fusesTensorMap(optimization)) {
    bytes << ':' << closedHostOptimizationName(optimization) << "-v1:" << sites.mapped.size();
    for (auto frontier : sites.mapped) bytes << ':' << frontier;
  }
  if (!sites.bridged.empty()) {
    bytes << ":bridged-broadcast-v1:" << sites.bridged.size();
    for (auto frontier : sites.bridged) bytes << ':' << frontier;
  }
  if (!sites.projected.empty()) {
    bytes << ":project-broadcast-v1:" << sites.projected.size();
    for (auto frontier : sites.projected) bytes << ':' << frontier;
  }
  if (reusesLastUse(optimization)) {
    bytes << ":consume-lhs-v1:" << sites.consumed.size();
    for (auto frontier : sites.consumed) bytes << ':' << frontier;
  }
  return hash(bytes.str());
}
} // namespace

struct ClosedHostDerivedPlan::Payload {
  frontend::AuthenticatedClosedRegionEvidence evidence;
  unsigned revision;
  ClosedHostOptimization optimization;
  TensorLifetime lifetime;
  Snapshot snapshot;
  std::vector<ClosedHostForwardedRead> reads;
  std::vector<ClosedHostStrictFusedPair> pairs;
  std::string identity;
};

const char *closedHostOptimizationName(ClosedHostOptimization optimization) noexcept {
  switch (optimization) {
  case ClosedHostOptimization::None: return "none";
  case ClosedHostOptimization::PublicationReadForwarding: return "publication-read-forwarding";
  case ClosedHostOptimization::StrictFusedPair: return "strict-fused-pair";
  case ClosedHostOptimization::ReuseLastUse: return "reuse-last-use";
  case ClosedHostOptimization::ProjectBroadcast: return "project-broadcast";
  case ClosedHostOptimization::ProjectThenReuse: return "project-then-reuse";
  case ClosedHostOptimization::FuseMapSum: return "fuse-map-sum";
  case ClosedHostOptimization::UnrollIterate: return "unroll-iterate";
  case ClosedHostOptimization::SliceIterate: return "slice-iterate";
  case ClosedHostOptimization::StreamColumns: return "stream-columns";
  case ClosedHostOptimization::VectorizeIterate: return "vectorize-iterate";
  case ClosedHostOptimization::CarryReductions: return "carry-reductions";
  case ClosedHostOptimization::FuseMapChain: return "fuse-map-chain";
  case ClosedHostOptimization::FuseBroadcastReduction: return "fuse-broadcast-reduction";
  }
  return nullptr;
}
ClosedHostDerivedPlan::ClosedHostDerivedPlan(std::shared_ptr<const Payload> payload)
    : payload_(std::move(payload)) {}
ClosedHostOptimization ClosedHostDerivedPlan::optimization() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->optimization;
}
const std::vector<ClosedHostForwardedRead> &ClosedHostDerivedPlan::forwardedReads() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->reads;
}
const std::vector<ClosedHostStrictFusedPair> &ClosedHostDerivedPlan::strictFusedPairs() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->pairs;
}
const TensorFrontiers &ClosedHostDerivedPlan::tensorFrontiers() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->snapshot.tensor_frontiers;
}
const std::string &ClosedHostDerivedPlan::identity() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->identity;
}
const std::string &ClosedHostDerivedPlan::semanticIdentity() const {
  if (!payload_) throw std::logic_error("moved-from closed host derivation has no authority");
  return payload_->snapshot.semantic_sha256;
}

ClosedHostDerivedPlanResult deriveClosedHostPlan(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedHostOptimization optimization, TensorLifetime lifetime) {
  ClosedHostDerivedPlanResult result;
  if (!closedHostOptimizationName(optimization)) {
    result.error = "unknown closed host optimization";
    return result;
  }
  Snapshot snapshot;
  if (!authenticatedSnapshot(evidence, optimization, lifetime, snapshot, result.error)) return result;
  auto reads = deriveReads(evidence.program(), optimization);
  auto pairs = derivePairs(evidence.program(), optimization);
  if (optimization == ClosedHostOptimization::StrictFusedPair && pairs.empty()) {
    result.error = "strict-fused-pair requires an eligible adjacent pure strict GEMM pair with read inputs and a private single-use intermediate";
    return result;
  }
  auto identity = planIdentity(snapshot, optimization, reads, pairs);
  result.plan = ClosedHostDerivedPlan(std::make_shared<const ClosedHostDerivedPlan::Payload>(
      ClosedHostDerivedPlan::Payload{evidence, plan_revision, optimization, lifetime,
                                   std::move(snapshot), std::move(reads),
                                   std::move(pairs), std::move(identity)}));
  return result;
}

bool verifyClosedHostPlan(const frontend::AuthenticatedClosedRegionEvidence &evidence,
                          const ClosedHostDerivedPlan &plan, std::string &error) {
  if (!plan.payload_) {
    error = "moved-from closed host derivation has no authority";
    return false;
  }
  const auto &payload = *plan.payload_;
  if (payload.revision != plan_revision ||
      !closedHostOptimizationName(payload.optimization)) {
    error = "unsupported closed host derivation revision or optimization";
    return false;
  }
  Snapshot snapshot;
  if (!authenticatedSnapshot(evidence, payload.optimization, payload.lifetime, snapshot, error)) return false;
  const auto reads = deriveReads(evidence.program(), payload.optimization);
  const auto pairs = derivePairs(evidence.program(), payload.optimization);
  if (!payload.evidence.hasHostContext() ||
      snapshot.semantic_sha256 != payload.snapshot.semantic_sha256 ||
      snapshot.host_context_identity != payload.snapshot.host_context_identity ||
      snapshot.tensor_frontiers != payload.snapshot.tensor_frontiers ||
      payload.evidence.hostContextIdentity() != snapshot.host_context_identity ||
      reads != payload.reads ||
      pairs != payload.pairs ||
      (payload.optimization == ClosedHostOptimization::StrictFusedPair && pairs.empty()) ||
      planIdentity(snapshot, payload.optimization, reads, pairs) != payload.identity) {
    error = "closed host derivation does not match authenticated source or bounded legality";
    return false;
  }
  return true;
}

bool verifyClosedHostForwardingProposal(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedHostOptimization optimization,
    const std::vector<ClosedHostForwardedRead> &proposal, std::string &error) {
  if (optimization != ClosedHostOptimization::None &&
      optimization != ClosedHostOptimization::PublicationReadForwarding) {
    error = "unknown closed host optimization";
    return false;
  }
  Snapshot snapshot;
  if (!authenticatedSnapshot(evidence, optimization, TensorLifetime::Standard, snapshot, error)) return false;
  if (deriveReads(evidence.program(), optimization) != proposal) {
    error = "forwarding proposal differs from the complete bounded source derivation";
    return false;
  }
  return true;
}

bool verifyClosedHostFusedPairProposal(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedHostOptimization optimization,
    const std::vector<ClosedHostStrictFusedPair> &proposal, std::string &error) {
  if (optimization != ClosedHostOptimization::None &&
      optimization != ClosedHostOptimization::StrictFusedPair) {
    error = "unknown or incompatible closed host pair optimization";
    return false;
  }
  Snapshot snapshot;
  if (!authenticatedSnapshot(evidence, optimization, TensorLifetime::Standard, snapshot, error)) return false;
  const auto pairs = derivePairs(evidence.program(), optimization);
  if ((optimization == ClosedHostOptimization::StrictFusedPair && pairs.empty()) ||
      pairs != proposal) {
    error = "strict pair proposal differs from the complete bounded source derivation";
    return false;
  }
  return true;
}
} // namespace matcore::mdslc::codegen
