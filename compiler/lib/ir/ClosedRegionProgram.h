#ifndef MATCORE_MDSLC_IR_CLOSED_REGION_PROGRAM_H
#define MATCORE_MDSLC_IR_CLOSED_REGION_PROGRAM_H

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace matcore::mdslc::closed_region {

// Private, transient admission records. These are neither a serialized IR nor
// execution/source authority. Only the frontend's immutable native seal can
// authenticate their origin. No Clang objects cross this boundary.
using Id = std::uint64_t;
// Bounded admission envelope, not a target layout or a runtime rank operand.
inline constexpr unsigned maxDenseRank = 8;
struct SourceFile {
  Id id = 0;
  std::string path;
  std::string sha256;
  std::uint64_t byte_size = 0;
};
struct SourceSite {
  std::uint64_t offset = 0;
  std::uint64_t length = 0;
  std::uint64_t line = 0;
  std::uint64_t column = 0;
  // Mandatory nonzero reference, never an implicit main-file fallback.
  Id file_id = 0;
};
enum class ElementType { F32, I1 };
enum class ValueKind { Scalar, Tensor };
struct TensorShape {
  using Extent = std::optional<std::uint64_t>; // absent = dynamic; zero is a known extent
  std::vector<Extent> extents;
  bool operator==(const TensorShape &) const = default;
};
struct ValueType {
  ValueKind kind;
  ElementType element;
  TensorShape shape;
  static ValueType tensor(ElementType element, std::size_t rank) {
    return {ValueKind::Tensor, element, {std::vector<TensorShape::Extent>(rank)}};
  }
  static ValueType scalar(ElementType element) { return {ValueKind::Scalar, element, {}}; }
  bool operator==(const ValueType &) const = default;
};
enum class ElementwiseKind { Add, Mul, Sub, Div };
enum class MatrixOrientation { Normal, Transpose };
struct Dimension {
  enum class Kind { Literal, ShapeParameter, ValueRows, ValueColumns, ValueAxis };
  Kind kind = Kind::Literal;
  std::uint64_t literal = 0;
  Id reference = 0;
  std::uint64_t axis = 0; // explicit ValueAxis only
  std::uint64_t valueAxis() const { return kind == Kind::ValueRows ? 0 : kind == Kind::ValueColumns ? 1 : axis; }
};
// HostLibmF32 is exclusive to Exp: host binary32 expf, no fast math or
// reassociation permission. Restore the caller's errno and FP environment.
enum class NumericalProfile { StrictF32, ReassociateF32, HostLibmF32 };
enum class Comparison { Less, LessEqual, Equal, NotEqual, Greater, GreaterEqual };
struct Operation;
inline constexpr unsigned maxIterationBodyOps = 8;
// One closed f32 recurrence. The body's isolated SSA namespace binds 1 to
// the previous state and 2 to the invariant, then defines 3, 4, ... in
// order. These are pure, strict steps, not individual checked frontiers.
struct Iteration {
  // Which values bind the step arguments. This is a mathematical dependency,
  // not the choice to materialize, tile or physically sequence the state.
  enum class Domain { Pointwise, WholeState };
  Domain domain = Domain::Pointwise;
  Dimension count; // Literal or ShapeParameter; check [0, INT64_MAX] at the call.
  SourceSite site; // Step definition, not the outer operation's call site.
  SourceSite yield_site;
  std::vector<Operation> body;
  Id yield = 0; // A local result; the next state.
};
struct Operation {
  enum class Kind { Read, Gemm, Publish, Observe, ShapeIf, Gemv, Dot, ScalarMul, ScalarAdd, PublishScalar,
                    ElementwiseBinary, Sum, ReadScalar, ReduceAxis, Broadcast, Contract, Sqrt,
                    Max, MaxAxis, Exp, SwapAxes, ReshapeLike, SelectCmp, Iterate };
  Kind kind = Kind::Read;
  SourceSite site;
  // A helper's own source site remains `site`; its admitted call sites are
  // retained separately, outermost first. Helpers are expanded, not executed.
  std::vector<SourceSite> helper_calls;
  Id result = 0;
  Id resource = 0;
  Id lhs = 0;
  Id rhs = 0;
  // Read has one dimension per axis. ReadScalar snapshots the f32 bits of
  // a rank-zero external resource into scalar SSA, without indexing or math.
  std::vector<Dimension> read_extents;
  ElementwiseKind elementwise = ElementwiseKind::Add; // meaningful on ElementwiseBinary only
  MatrixOrientation orientation = MatrixOrientation::Normal;
  NumericalProfile numerical_profile = NumericalProfile::StrictF32;
  Comparison comparison = Comparison::Equal;
  Dimension condition_lhs;
  Dimension condition_rhs;
  std::vector<Operation> then_body;
  std::vector<Operation> else_body;
  // Max/MaxAxis fold maximumf in source order from negative infinity, propagating
  // NaNs and preferring positive zero. ReduceAxis/MaxAxis drop lhs[axis].
  // Broadcast matches lhs against the contiguous
  // axes of the rhs shape starting at axis. Contract drops lhs[axis] and
  // rhs[axis2], concatenating the remaining axes in their original order.
  // SwapAxes exchanges two distinct lhs axes. ReshapeLike preserves lhs
  // row-major order at the same element count, using only the rhs shape.
  // Both preserve f32 object representations, including NaN payloads.
  std::uint64_t axis = 0;
  std::uint64_t axis2 = 0;
  // SelectCmp only: eager, equal-shape immutable tensors. Compare lhs and
  // rhs pointwise (unordered is true only for NotEqual); copy the selected
  // f32 representation without arithmetic or a control-flow branch.
  Id on_true = 0;
  Id on_false = 0;
  // Iterate only: lhs = scalar or dense seed, rhs = immutable invariant.
  // Pointwise: apply the scalar SSA body independently to each element
  // with a shared scalar or matching field coordinate. WholeState: carry
  // the entire previous tensor into the next step. Preserve every axis.
  // Both operands are evaluated even at zero, which forwards the seed bits.
  std::optional<Iteration> iteration;
};
// Inside a pointwise step both operands are f32. Preserve the ordinary
// Program encoding of scalar operators (notably sub and div are maps).
inline std::optional<ElementwiseKind> iterationOperator(const Operation &op) {
  using K = Operation::Kind;
  if (op.kind == K::ScalarAdd) return ElementwiseKind::Add;
  if (op.kind == K::ScalarMul) return ElementwiseKind::Mul;
  if (op.kind == K::ElementwiseBinary &&
      (op.elementwise == ElementwiseKind::Sub || op.elementwise == ElementwiseKind::Div))
    return op.elementwise;
  return std::nullopt;
}

struct Resource {
  Id id = 0;
  std::string name;
  std::uint64_t parameter_index = 0;
  ValueType type = ValueType::tensor(ElementType::F32, 2);
};
struct ShapeParameter {
  Id id = 0;
  std::string name;
  std::uint64_t parameter_index = 0;
};
struct ScalarParameter {
  Id id = 0; // An SSA value ID, in the same namespace as Operation::result.
  std::string name;
  std::uint64_t parameter_index = 0;
  ValueType type = ValueType::scalar(ElementType::F32);
};
struct Region {
  std::string name;
  SourceSite site;
  std::vector<Resource> resources;
  std::vector<ShapeParameter> shape_parameters;
  std::vector<Operation> body;
  std::vector<ScalarParameter> scalar_parameters;
};
struct Program {
  std::string source_identity;
  std::string source_sha256;
  std::string header_sha256;
  std::string compiler_identity;
  // Semantic-bearing files only. Main is id 1; additional paths are sorted.
  // The private host-context seal separately owns the complete input closure.
  std::vector<SourceFile> source_files;
  std::vector<Region> regions;
};
// Derived types only, not a source seal or a dominance certificate. All issued
// region IDs (including branch-local IDs) are unique. Isolated iteration
// locals never enter this table. Empty on failure; no partially verified facts.
using RegionValueTypes = std::map<Id, ValueType>;
struct VerifiedProgramTypes { std::vector<RegionValueTypes> regions; };
bool verifyProgram(const Program &program, std::string &error, VerifiedProgramTypes *types = nullptr);

} // namespace matcore::mdslc::closed_region
#endif
