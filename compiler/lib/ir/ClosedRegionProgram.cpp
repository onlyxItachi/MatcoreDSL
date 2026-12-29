#include "ClosedRegionProgramChecks.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>

namespace matcore::mdslc::closed_region {
namespace detail {
using Extent = TensorShape::Extent;
constexpr auto maximum = std::numeric_limits<std::int64_t>::max();

bool fail(std::string &error, const std::string &message) {
  error = "closed-region admission: " + message;
  return false;
}
bool digest(const std::string &value) {
  return value.size() == 64 && std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}
bool filesValid(const std::vector<SourceFile> &files, const std::string &main_path,
                const std::string &main_digest) {
  if (files.empty() || files.size() > 4096 || files.front().path != main_path ||
      files.front().sha256 != main_digest) return false;
  std::set<std::string> paths;
  std::uint64_t bytes = 0;
  for (std::size_t index = 0; index < files.size(); ++index) {
    const auto &file = files[index];
    if (file.id != index + 1 || file.path.empty() || file.path.size() > 4096 ||
        file.path.find('\0') != std::string::npos || !digest(file.sha256) ||
        !file.byte_size || file.byte_size > 16U * 1024U * 1024U ||
        !paths.insert(file.path).second ||
        (index > 1 && files[index - 1].path >= file.path)) return false;
    bytes += file.byte_size;
  }
  return bytes <= 64U * 1024U * 1024U;
}
bool siteValid(const SourceSite &site, const std::vector<SourceFile> &files) {
  if (!site.file_id || site.file_id > files.size()) return false;
  const auto size = files[site.file_id - 1].byte_size;
  return site.length && site.line && site.column && site.offset <= maximum &&
         site.length <= static_cast<std::uint64_t>(maximum) - site.offset &&
         site.line <= maximum && site.column <= maximum && site.offset <= size &&
         site.length <= size - site.offset;
}
static bool emptyDimension(const Dimension &dim) {
  return dim.kind == Dimension::Kind::Literal && !dim.literal && !dim.reference && !dim.axis;
}
static bool profileValid(const Operation &op) {
  if (op.kind == Operation::Kind::Exp)
    return op.numerical_profile == NumericalProfile::HostLibmF32;
  return op.numerical_profile == NumericalProfile::StrictF32 ||
         (op.kind == Operation::Kind::Gemm && op.numerical_profile == NumericalProfile::ReassociateF32);
}
static bool comparisonValid(Comparison comparison) {
  return comparison >= Comparison::Less && comparison <= Comparison::GreaterEqual;
}
static bool dimension(const Dimension &dim, const std::set<Id> &parameters,
               const std::map<Id, ValueType> &values, Extent &extent,
               std::string &error) {
  if (dim.kind != Dimension::Kind::ValueAxis && dim.axis)
    return fail(error, "unexpected dimension axis");
  switch (dim.kind) {
  case Dimension::Kind::Literal:
    if (dim.reference || dim.literal > static_cast<std::uint64_t>(maximum))
      return fail(error, "literal extent is not a nonnegative signed-index value");
    extent = static_cast<std::int64_t>(dim.literal);
    return true;
  case Dimension::Kind::ShapeParameter:
    if (dim.literal || !parameters.count(dim.reference))
      return fail(error, "dimension does not reference a declared shape parameter");
    extent.reset();
    return true;
  case Dimension::Kind::ValueRows:
  case Dimension::Kind::ValueColumns:
  case Dimension::Kind::ValueAxis: {
    auto found = values.find(dim.reference);
    if (dim.literal || found == values.end())
      return fail(error, "dimension references a value outside its dominating scope");
    const auto &type = found->second;
    if (type.kind != ValueKind::Tensor ||
        (dim.kind != Dimension::Kind::ValueAxis && type.shape.extents.size() != 2) ||
        dim.valueAxis() >= type.shape.extents.size())
      return fail(error, "dimension axis is outside the value rank");
    extent = type.shape.extents[dim.valueAxis()];
    return true;
  }
  }
  return fail(error, "unknown dimension kind");
}
static bool checkedElementCount(const TensorShape &shape, Extent &count, std::string &error) {
  bool empty = false, dynamic = false;
  for (auto extent : shape.extents) {
    if (extent && *extent > static_cast<std::uint64_t>(maximum))
      return fail(error, "extent overflows the semantic index domain");
    if (!extent) dynamic = true;
    else if (*extent == 0) empty = true;
  }
  // A known zero determines the count even in a partially dynamic shape.
  if (empty) { count = 0; return true; }
  // A dynamic axis may be zero. Even an overflowing product of *other*
  // static axes cannot prove this tensor overflows (e.g. [n, MAX, MAX]).
  // Retain the complete product check at the ordered read/allocation frontier.
  if (dynamic) { count.reset(); return true; }
  std::uint64_t product = 1;
  for (auto extent : shape.extents) {
    if (*extent > static_cast<std::uint64_t>(maximum) / product)
      return fail(error, "static extent product overflows the semantic index domain");
    product *= *extent;
  }
  count = product;
  return true;
}
bool extentProduct(const TensorShape &shape, std::string &error) {
  Extent ignored;
  return checkedElementCount(shape, ignored, error);
}
// Shared logical shape law for Program and its exact witness. This is not a
// GEMV-by-GEMM rewrite; physical indexing maps are owned by the MLIR topology.
bool productType(bool vector, MatrixOrientation orientation, const ValueType &lhs,
                 const ValueType &rhs, ValueType &result, std::string &error) {
  if (orientation != MatrixOrientation::Normal && !(vector && orientation == MatrixOrientation::Transpose))
    return fail(error, "unsupported contraction orientation");
  const auto &a = lhs.shape.extents, &b = rhs.shape.extents;
  if (lhs.kind != ValueKind::Tensor || rhs.kind != ValueKind::Tensor ||
      lhs.element != ElementType::F32 || rhs.element != ElementType::F32 ||
      a.size() != 2 || b.size() != (vector ? 1U : 2U))
    return fail(error, "contraction operand rank or element type mismatch");
  const unsigned outer = orientation == MatrixOrientation::Transpose ? 1 : 0;
  if (a[1-outer] && b[0] && a[1-outer] != b[0])
    return fail(error, "statically incompatible contraction dimensions");
  result = ValueType::tensor(ElementType::F32, b.size());
  result.shape.extents[0] = a[outer];
  if (!vector) result.shape.extents[1] = b[1];
  return extentProduct(result.shape, error);
}
static bool denseTensor(const ValueType &type) {
  return type.kind == ValueKind::Tensor && type.element == ElementType::F32 &&
         !type.shape.extents.empty() && type.shape.extents.size() <= maxDenseRank;
}
// Match only known axes here. A successful static check is not a proof
// that the run-time extents agree, not even for an empty domain.
static bool compatibleAxes(const ValueType &lhs, const ValueType &rhs, std::string &error) {
  const auto &a = lhs.shape.extents, &b = rhs.shape.extents;
  if (!denseTensor(rhs) || b.size() != a.size())
    return fail(error, "wrong arithmetic operand rank or type");
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i] && b[i] && a[i] != b[i]) return fail(error, "statically incompatible tensor dimensions");
  return true;
}
static bool pointwiseOperands(const ValueType &seed, const ValueType &invariant, std::string &error) {
  const auto scalar = ValueType::scalar(ElementType::F32);
  if (seed == scalar)
    return invariant == scalar || fail(error, "scalar iterate requires a scalar f32 invariant");
  if (!denseTensor(seed)) return fail(error, "iterate requires a scalar or dense f32 state");
  return invariant == scalar || compatibleAxes(seed, invariant, error);
}
bool selectResultType(const ValueType &lhs, const ValueType &rhs, const ValueType &onTrue,
                      const ValueType &onFalse, ValueType &result, std::string &error) {
  // A dynamic lhs must not hide conflicting known extents in the other
  // operands. Keep the lhs type: equality at runtime is still required.
  auto known = lhs.shape.extents;
  for (const auto *operand : {&lhs, &rhs, &onTrue, &onFalse}) {
    if (!denseTensor(*operand) || operand->shape.extents.size() != known.size())
      return fail(error, "select_cmp requires four equal-rank dense f32 tensors");
    for (std::size_t i = 0; i < known.size(); ++i) {
      const auto extent = operand->shape.extents[i];
      if (known[i] && extent && known[i] != extent)
        return fail(error, "select_cmp requires equal shapes on all four operands");
      if (extent) known[i] = extent;
    }
  }
  result = lhs;
  return true;
}
// Equal dynamic extents remain a checked obligation, never an alias/shape
// proof. Result products are checked separately: an empty reduction domain
// does not imply an empty or even representable output.
bool arithmeticResultType(const Operation &op, const ValueType &lhs,
                          const ValueType *rhs, ValueType &result, std::string &error) {
  using K = Operation::Kind;
  const auto kind = op.kind;
  const auto scalar = ValueType::scalar(ElementType::F32);
  const auto rank = lhs.shape.extents.size();
  const bool dense = denseTensor(lhs);
  const bool map = kind == K::ElementwiseBinary;
  if (op.elementwise != ElementwiseKind::Add &&
      !(map && (op.elementwise == ElementwiseKind::Mul || op.elementwise == ElementwiseKind::Sub ||
                op.elementwise == ElementwiseKind::Div)))
    return fail(error, "unknown or misplaced elementwise operation");
  result = scalar;
  // Scalar SSA is distinct from rank-zero tensor storage. Scalar add and
  // multiply keep their dedicated kinds, not alternate map spellings.
  if (lhs == scalar && (map || kind == K::Sqrt || kind == K::Exp) && !op.helper_calls.empty())
    return fail(error, "scalar elementwise operations require a region");
  if (lhs == scalar && (kind == K::Sqrt || kind == K::Exp))
    return !rhs || fail(error, "unary scalar operation requires one f32 SSA value");
  if (lhs == scalar && map) {
    if (op.elementwise != ElementwiseKind::Sub && op.elementwise != ElementwiseKind::Div)
      return fail(error, "scalar elementwise operation must be subtraction or division");
    return (rhs && *rhs == scalar) || fail(error, "scalar subtraction and division require two f32 SSA values");
  }
  const bool full = kind == K::Sum || kind == K::Max;
  const bool axisReduction = kind == K::ReduceAxis || kind == K::MaxAxis;
  if (full || axisReduction || kind == K::Sqrt || kind == K::Exp || kind == K::SwapAxes) {
    if (!dense || rhs) return fail(error, "unary operation requires one qualified f32 tensor");
    if (full) return true;
    result = lhs;
    if (axisReduction) {
      if (rank < 2 || op.axis >= rank) return fail(error, "invalid reduction axis or rank");
      result.shape.extents.erase(result.shape.extents.begin() + op.axis);
    } else if (kind == K::SwapAxes) {
      if (op.axis == op.axis2 || op.axis >= rank || op.axis2 >= rank)
        return fail(error, "swap_axes requires two distinct axes within the input rank");
      std::swap(result.shape.extents[op.axis], result.shape.extents[op.axis2]);
    }
    return extentProduct(result.shape, error);
  }
  if (!rhs) return fail(error, "missing binary operand");
  if (kind == K::Broadcast || kind == K::Contract || kind == K::ReshapeLike) {
    if (!dense || !denseTensor(*rhs)) return fail(error, "expected two dense f32 tensors");
    if (kind == K::ReshapeLike) {
      Extent sourceCount, targetCount;
      if (!checkedElementCount(lhs.shape, sourceCount, error) ||
          !checkedElementCount(rhs->shape, targetCount, error)) return false;
      if (sourceCount && targetCount && sourceCount != targetCount)
        return fail(error, "reshape_like requires equal element counts");
      result = *rhs;
      return true;
    }
    const auto &a = lhs.shape.extents, &b = rhs->shape.extents;
    if (kind == K::Broadcast) {
      if (rank >= b.size() || op.axis > b.size() - rank)
        return fail(error, "broadcast axes must fit inside a higher-rank target");
      for (std::size_t i = 0; i != rank; ++i)
        if (a[i] && b[op.axis + i] && a[i] != b[op.axis + i])
          return fail(error, "statically incompatible broadcast axes");
      result = *rhs;
    } else {
      if (op.axis >= rank || op.axis2 >= b.size() ||
          rank + b.size() <= 2 || rank + b.size() - 2 > maxDenseRank)
        return fail(error, "invalid contraction axes or result rank");
      if (a[op.axis] && b[op.axis2] && a[op.axis] != b[op.axis2])
        return fail(error, "statically incompatible contraction axes");
      result = ValueType::tensor(ElementType::F32, 0);
      for (std::size_t i = 0; i != rank; ++i)
        if (i != op.axis) result.shape.extents.push_back(a[i]);
      for (std::size_t i = 0; i != b.size(); ++i)
        if (i != op.axis2) result.shape.extents.push_back(b[i]);
    }
    return extentProduct(result.shape, error);
  }
  if (kind == K::Dot || map) {
    if (!dense || (!map && rank != 1))
      return fail(error, "unsupported arithmetic tensor rank or operator");
    // DOT is vector-vector only. Maps admit a scalar on the right,
    // never a rank-zero tensor, singleton-axis expansion or an implicit reshape.
    if ((!map || *rhs != scalar) && !compatibleAxes(lhs, *rhs, error)) return false;
    if (map) result = lhs;
    return true;
  }
  return ((kind == Operation::Kind::ScalarMul || kind == Operation::Kind::ScalarAdd) &&
          lhs == scalar && *rhs == scalar) || fail(error, "scalar arithmetic requires two f32 SSA values");
}
static bool verifyBody(const std::vector<Operation> &body,
                const std::map<Id, ValueType> &resources, const std::set<Id> &parameters,
                RegionValueTypes values, RegionValueTypes &allValues,
                const std::vector<SourceFile> &files, unsigned depth, std::string &error) {
  if (depth > 16)
    return fail(error, "shape-control nesting exceeds the bounded admission depth");
  for (const auto &op : body) {
    if (!siteValid(op.site, files) ||
        !std::all_of(op.helper_calls.begin(), op.helper_calls.end(),
                     [&](const SourceSite &site) { return siteValid(site, files); }))
      return fail(error, "invalid source or helper-call site");
    // Shape inference helpers also serve callers without source locations.
    // Attach the verified physical site here, once at the failing operation,
    // never at an enclosing shape branch or a presumed #line location.
    const auto atSite = [&](bool ok) {
      if (!ok)
        error = files[op.site.file_id - 1].path + ":" + std::to_string(op.site.line) + ":" +
                std::to_string(op.site.column) + ": " + error;
      return ok;
    };
    if (!profileValid(op) || !comparisonValid(op.comparison))
      return fail(error, "unsupported numerical profile for operation or unknown comparison");
    if ((op.kind == Operation::Kind::Iterate) != op.iteration.has_value())
      return fail(error, "missing or misplaced iteration body");
    const bool select = op.kind == Operation::Kind::SelectCmp;
    if (!select && (op.on_true || op.on_false))
      return fail(error, "selection operand on unrelated operation");
    const bool hasControl = !op.then_body.empty() || !op.else_body.empty() ||
                            !emptyDimension(op.condition_lhs) ||
                            !emptyDimension(op.condition_rhs) ||
                            (!select && op.comparison != Comparison::Equal);
    const bool hasShape = !op.read_extents.empty();
    if (op.kind != Operation::Kind::ElementwiseBinary && op.elementwise != ElementwiseKind::Add)
      return fail(error, "elementwise operator on unrelated operation");
    const bool twoAxes = op.kind == Operation::Kind::Contract || op.kind == Operation::Kind::SwapAxes;
    if ((!twoAxes && op.axis2) ||
        (!twoAxes && op.kind != Operation::Kind::Broadcast &&
         op.kind != Operation::Kind::ReduceAxis && op.kind != Operation::Kind::MaxAxis && op.axis))
      return fail(error, "axis on unrelated operation");
    if (op.orientation != MatrixOrientation::Normal &&
        !(op.kind == Operation::Kind::Gemv && op.orientation == MatrixOrientation::Transpose))
      return fail(error, "invalid operation orientation");
    auto newValue = [&](ValueType type) {
      if (!op.result || op.result > maximum || !allValues.emplace(op.result, type).second)
        return fail(error, "value identity is zero, duplicate or unrepresentable");
      values.emplace(op.result, type);
      return atSite(extentProduct(type.shape, error));
    };
    auto knownValue = [&](Id id) { return values.find(id) != values.end(); };
    switch (op.kind) {
    case Operation::Kind::Iterate: {
      if (depth || op.site.file_id != 1 || !op.helper_calls.empty() ||
          op.resource || hasShape || hasControl || !knownValue(op.lhs) || !knownValue(op.rhs))
        return atSite(fail(error, "iterate requires a top-level state and invariant"));
      const auto &count = op.iteration->count;
      if (count.kind != Dimension::Kind::Literal && count.kind != Dimension::Kind::ShapeParameter)
        return atSite(fail(error, "iterate count must be a literal or shape parameter"));
      Extent ignored;
      if (!atSite(dimension(count, parameters, values, ignored, error)) ||
          !atSite(verifyIterationBody(*op.iteration, values.at(op.lhs), values.at(op.rhs), files, error)) ||
          !newValue(values.at(op.lhs)))
        return false;
      break;
    }
    case Operation::Kind::ReadScalar:
    case Operation::Kind::Read: {
      if (!resources.count(op.resource) || op.lhs || op.rhs || hasControl ||
          op.numerical_profile != NumericalProfile::StrictF32)
        return fail(error, "read has an invalid resource or unrelated fields");
      auto type = resources.at(op.resource);
      if (op.kind == Operation::Kind::ReadScalar) {
        if (hasShape || !op.helper_calls.empty() || type != ValueType::tensor(ElementType::F32, 0))
          return fail(error, "scalar read requires one rank-zero f32 resource, no extents and no helper calls");
        if (!newValue(ValueType::scalar(ElementType::F32))) return false;
        break;
      }
      if (type.shape.extents.empty() || op.read_extents.size() != type.shape.extents.size())
        return fail(error, "read extent count differs from resource rank");
      for (std::size_t i = 0; i < op.read_extents.size(); ++i)
        if (!atSite(dimension(op.read_extents[i], parameters, values, type.shape.extents[i], error)))
          return false;
      if (!newValue(type)) return false;
      break;
    }
    case Operation::Kind::Gemm:
    case Operation::Kind::Gemv: {
      const bool vector = op.kind == Operation::Kind::Gemv;
      if (!knownValue(op.lhs) || !knownValue(op.rhs) || op.resource ||
          hasShape || hasControl || (vector && op.numerical_profile != NumericalProfile::StrictF32))
        return fail(error, "contraction needs two dominating immutable values and supported numerics");
      ValueType result{};
      if (!atSite(productType(vector, op.orientation, values.at(op.lhs), values.at(op.rhs), result, error)) ||
          !newValue(result))
        return false;
      break;
    }
    case Operation::Kind::ElementwiseBinary:
    case Operation::Kind::SelectCmp:
    case Operation::Kind::ReduceAxis:
    case Operation::Kind::MaxAxis:
    case Operation::Kind::Max:
    case Operation::Kind::Exp:
    case Operation::Kind::Broadcast:
    case Operation::Kind::Contract:
    case Operation::Kind::SwapAxes:
    case Operation::Kind::ReshapeLike:
    case Operation::Kind::Sqrt:
    case Operation::Kind::Sum:
    case Operation::Kind::Dot:
    case Operation::Kind::ScalarMul:
    case Operation::Kind::ScalarAdd: {
      const bool unary = op.kind == Operation::Kind::Sum || op.kind == Operation::Kind::ReduceAxis ||
                         op.kind == Operation::Kind::Sqrt || op.kind == Operation::Kind::Exp ||
                         op.kind == Operation::Kind::Max || op.kind == Operation::Kind::MaxAxis ||
                         op.kind == Operation::Kind::SwapAxes;
      if (!knownValue(op.lhs) || (unary ? op.rhs != 0 : !knownValue(op.rhs)) ||
          op.resource || hasShape || hasControl)
        return fail(error, "arithmetic requires dominating operands only");
      if (select && (!knownValue(op.on_true) || !knownValue(op.on_false) || !op.helper_calls.empty()))
        return fail(error, "select_cmp requires two dominating selection operands in a region");
      ValueType result{};
      const bool valid = select ?
          selectResultType(values.at(op.lhs), values.at(op.rhs), values.at(op.on_true),
                           values.at(op.on_false), result, error) :
          arithmeticResultType(op, values.at(op.lhs), unary ? nullptr : &values.at(op.rhs), result, error);
      if (!atSite(valid)) return false;
      if (!newValue(result)) return false;
      break;
    }
    case Operation::Kind::PublishScalar:
    case Operation::Kind::Publish:
      if (!resources.count(op.resource) || !knownValue(op.lhs) || op.result ||
          op.rhs || hasShape || hasControl ||
          op.numerical_profile != NumericalProfile::StrictF32)
        return fail(error, "publication needs a resource and a dominating value only");
      if ((op.kind == Operation::Kind::PublishScalar
               ? values.at(op.lhs) != ValueType::scalar(ElementType::F32)
               : values.at(op.lhs).kind != ValueKind::Tensor) ||
          values.at(op.lhs).shape.extents.size() != resources.at(op.resource).shape.extents.size())
        return fail(error, "publication value and destination ranks differ");
      break;
    case Operation::Kind::Observe:
      if (!resources.count(op.resource) || op.result || op.lhs || op.rhs ||
          hasShape || hasControl || op.numerical_profile != NumericalProfile::StrictF32)
        return fail(error, "observation needs a declared resource only");
      break;
    case Operation::Kind::ShapeIf: {
      Extent ignored;
      if (op.result || op.resource || op.lhs || op.rhs || hasShape ||
          op.numerical_profile != NumericalProfile::StrictF32)
        return fail(error, "shape-if cannot export branch-local values or resources");
      if (!atSite(dimension(op.condition_lhs, parameters, values, ignored, error)) ||
          !atSite(dimension(op.condition_rhs, parameters, values, ignored, error)) ||
          !verifyBody(op.then_body, resources, parameters, values, allValues, files,
                      depth + 1, error) ||
          !verifyBody(op.else_body, resources, parameters, values, allValues, files,
                      depth + 1, error))
        return false;
      break;
    }
    default:
      return fail(error, "unknown operation kind");
    }
  }
  return true;
}

bool verifyIterationBody(const Iteration &iteration, const ValueType &seed,
                         const ValueType &invariant, const std::vector<SourceFile> &files,
                         std::string &error) {
  const auto &definition = iteration.site;
  const auto withinDefinition = [&](const SourceSite &site) {
    return siteValid(site, files) && site.file_id == definition.file_id &&
           site.offset >= definition.offset &&
           site.offset + site.length <= definition.offset + definition.length;
  };
  if (definition.file_id != 1 || !siteValid(definition, files) || !withinDefinition(iteration.yield_site))
    return fail(error, "invalid iterate step definition or yield site");
  if (iteration.body.empty() || iteration.body.size() > maxIterationBodyOps)
    return fail(error, "iterate step must have one to eight operations");
  const bool whole = iteration.domain == Iteration::Domain::WholeState;
  if (whole) {
    // An edge contraction must replace exactly the axis it removes.
    // A and X may even be the same logical value. Neither may be updated.
    const auto &op = iteration.body.front();
    if (!denseTensor(seed) || !denseTensor(invariant) || invariant.shape.extents.size() != 2 ||
        iteration.body.size() != 1 || op.kind != Operation::Kind::Contract ||
        !((op.lhs == 2 && op.rhs == 1 && op.axis2 == 0) ||
          (op.lhs == 1 && op.rhs == 2 && op.axis == seed.shape.extents.size() - 1)))
      return fail(error, "whole-state iterate requires a matrix contraction on the leading or trailing state axis");
    // The free axis must replace the contracted one, so the matrix has
    // to be square even when the state extent is unknown at this point.
    const auto &dims = invariant.shape.extents;
    if (dims[0] && dims[1] && dims[0] != dims[1])
      return fail(error, "iterate requires a square invariant matrix");
  } else {
    if (iteration.domain != Iteration::Domain::Pointwise)
      return fail(error, "unknown iteration domain");
    if (!pointwiseOperands(seed, invariant, error)) return false;
  }
  Id next = 3;
  for (const auto &op : iteration.body) {
    if ((!whole && !iterationOperator(op)) ||
        op.result != next || !op.helper_calls.empty() || !withinDefinition(op.site))
      return fail(error, "iterate step requires local strict binary arithmetic definitions in order");
    ++next;
  }
  // Reuse ordinary operand, arithmetic, profile, shape and dominance rules.
  // No outer identifiers, resource handles or implicit captures are in scope.
  const auto scalar = ValueType::scalar(ElementType::F32);
  RegionValueTypes locals{{1, whole ? seed : scalar}, {2, whole ? invariant : scalar}};
  if (!verifyBody(iteration.body, {}, {}, locals, locals, files, 1, error)) return false;
  if (iteration.yield < 3 || !locals.count(iteration.yield))
    return fail(error, "iterate step must yield a local result");
  if (whole && !compatibleAxes(seed, locals.at(iteration.yield), error)) return false;
  std::set<Id> live{iteration.yield};
  for (auto it = iteration.body.rbegin(); it != iteration.body.rend(); ++it) {
    if (!live.count(it->result)) return fail(error, "iterate step contains a dead definition");
    live.insert(it->lhs);
    live.insert(it->rhs);
  }
  return live.count(1) || fail(error, "iterate step must use its previous state");
}

} // namespace detail

bool verifyProgram(const Program &program, std::string &error, VerifiedProgramTypes *types) {
  using namespace detail;
  error.clear();
  if (types) types->regions.clear();
  VerifiedProgramTypes checked;
  if (program.source_identity.empty() || !digest(program.source_sha256) ||
      !digest(program.header_sha256) || program.compiler_identity.empty() || program.regions.empty())
    return fail(error, "missing source/header/compiler identity or region");
  if (!filesValid(program.source_files, program.source_identity, program.source_sha256))
    return fail(error, "missing, invalid or nondeterministic semantic source-file table");
  std::set<std::string> names;
  for (const auto &region : program.regions) {
    if (region.name.empty() || !names.insert(region.name).second ||
        region.site.file_id != 1 || !siteValid(region.site, program.source_files))
      return fail(error, "duplicate region name or invalid region source site");
    std::map<Id, ValueType> resources;
    std::set<Id> parameters, parameterIndices;
    RegionValueTypes allValues;
    for (const auto &resource : region.resources)
      if (!resource.id || resource.id > maximum || resource.name.empty() ||
          resource.type.shape.extents.size() > maxDenseRank ||
          resource.type != ValueType::tensor(ElementType::F32, resource.type.shape.extents.size()) ||
          !resources.emplace(resource.id, resource.type).second || resource.parameter_index > maximum ||
          !parameterIndices.insert(resource.parameter_index).second)
        return fail(error, "duplicate or invalid resource parameter");
    for (const auto &parameter : region.shape_parameters)
      if (!parameter.id || parameter.id > maximum || parameter.name.empty() ||
          !parameters.insert(parameter.id).second || parameter.parameter_index > maximum ||
          !parameterIndices.insert(parameter.parameter_index).second)
        return fail(error, "duplicate or invalid shape parameter");
    std::map<Id, ValueType> imported;
    for (const auto &parameter : region.scalar_parameters)
      if (!parameter.id || parameter.id > maximum || parameter.name.empty() ||
          parameter.type != ValueType::scalar(ElementType::F32) ||
          !allValues.emplace(parameter.id, parameter.type).second || parameter.parameter_index > maximum ||
          !parameterIndices.insert(parameter.parameter_index).second)
        return fail(error, "duplicate or invalid scalar parameter");
      else imported.emplace(parameter.id, parameter.type);
    // Resource/shape/scalar groups may be ordered differently from source;
    // their unique ordinals must still be a permutation of all formal slots.
    if (!parameterIndices.empty() && *parameterIndices.rbegin() >= parameterIndices.size())
      return fail(error, "source parameter ordinal exceeds the formal parameter list");
    if (!verifyBody(region.body, resources, parameters, imported, allValues, program.source_files, 0, error))
      return false;
    if (types) checked.regions.push_back(std::move(allValues));
  }
  if (types) *types = std::move(checked);
  return true;
}
} // namespace matcore::mdslc::closed_region
