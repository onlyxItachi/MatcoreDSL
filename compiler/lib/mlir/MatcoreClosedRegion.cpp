#include "MatcoreClosedRegion.h"
#include "../ir/ClosedRegionProgramChecks.h"
#include "MatcoreDialect.h"
#include "MatcoreRegionBoundaryOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Verifier.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/ADT/DenseSet.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <map>
#include <set>

namespace matcore::mdslc::closed_region {
namespace {
namespace mdsl = mlir_dialect;
using detail::digest;
using detail::extentProduct;
using detail::fail;
using detail::filesValid;
using detail::productType;
using detail::siteValid;
constexpr auto dynamic = mlir::ShapedType::kDynamic;
constexpr auto maximum = std::numeric_limits<std::int64_t>::max();

// Registered private inspection operations. They intentionally provide no
// lowering, execution interface or speculation permission. Generic MLIR
// verification is followed by the closed whole-module verifier below.
template <class Concrete>
class AdmissionOp : public mlir::Op<Concrete, mlir::OpTrait::VariadicOperands,
                                    mlir::OpTrait::VariadicResults,
                                    mlir::OpTrait::VariadicRegions> {
public:
  using mlir::Op<Concrete, mlir::OpTrait::VariadicOperands,
                 mlir::OpTrait::VariadicResults,
                 mlir::OpTrait::VariadicRegions>::Op;
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
};
#define ADMISSION_OP(CLASS, NAME)                                                \
  class CLASS : public AdmissionOp<CLASS> {                                    \
  public:                                                                     \
    using AdmissionOp::AdmissionOp;                                            \
    static llvm::StringRef getOperationName() { return "mdsl_admission." NAME; } \
  }
ADMISSION_OP(BeginOp, "begin");
ADMISSION_OP(ReadOp, "read");
ADMISSION_OP(ReadScalarOp, "read_scalar");
ADMISSION_OP(CheckOp, "check_gemm");
ADMISSION_OP(GemmOp, "gemm");
ADMISSION_OP(CheckGemvOp, "check_gemv");
ADMISSION_OP(GemvOp, "gemv");
ADMISSION_OP(DotOp, "dot");
ADMISSION_OP(ScalarMulOp, "scalar_mul");
ADMISSION_OP(ScalarAddOp, "scalar_add");
ADMISSION_OP(ElementwiseBinaryOp, "elementwise_binary");
ADMISSION_OP(SumOp, "sum");
ADMISSION_OP(ReduceAxisOp, "sum_axis");
ADMISSION_OP(MaxOp, "max");
ADMISSION_OP(MaxAxisOp, "max_axis");
ADMISSION_OP(ExpOp, "exp");
ADMISSION_OP(BroadcastOp, "broadcast");
ADMISSION_OP(ContractOp, "contract");
ADMISSION_OP(SwapAxesOp, "swap_axes");
ADMISSION_OP(ReshapeLikeOp, "reshape_like");
ADMISSION_OP(SelectCmpOp, "select_cmp");
ADMISSION_OP(SqrtOp, "sqrt");
ADMISSION_OP(PublishScalarOp, "publish_scalar");
ADMISSION_OP(PublishOp, "publish");
ADMISSION_OP(ObserveOp, "observe");
ADMISSION_OP(ShapeIfOp, "shape_if");
ADMISSION_OP(DimOp, "dim");
ADMISSION_OP(StepMulOp, "step_mul");
ADMISSION_OP(StepAddOp, "step_add");
ADMISSION_OP(StepSubOp, "step_sub");
ADMISSION_OP(StepDivOp, "step_div");
ADMISSION_OP(StepContractOp, "step_contract");
#undef ADMISSION_OP
class IterateOp : public mlir::Op<IterateOp, mlir::OpTrait::NOperands<4>::Impl,
                                  mlir::OpTrait::NResults<2>::Impl,
                                  mlir::OpTrait::OneRegion,
                                  mlir::OpTrait::IsIsolatedFromAbove> {
public:
  using Op::Op;
  static llvm::StringRef getOperationName() { return "mdsl_admission.iterate"; }
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
};
class YieldOp : public mlir::Op<YieldOp, mlir::OpTrait::OneOperand,
                                mlir::OpTrait::ZeroResults,
                                mlir::OpTrait::ZeroRegions,
                                mlir::OpTrait::IsTerminator> {
public:
  using Op::Op;
  static llvm::StringRef getOperationName() { return "mdsl_admission.yield"; }
  static llvm::ArrayRef<llvm::StringRef> getAttributeNames() { return {}; }
};
class AdmissionDialect : public mlir::Dialect {
public:
  explicit AdmissionDialect(mlir::MLIRContext *context)
      : Dialect("mdsl_admission", context, mlir::TypeID::get<AdmissionDialect>()) {
    addOperations<BeginOp, ReadOp, ReadScalarOp, CheckOp, GemmOp, CheckGemvOp, GemvOp, PublishOp, ObserveOp,
                  ShapeIfOp, DimOp, YieldOp, DotOp, ScalarMulOp, ScalarAddOp, PublishScalarOp, ElementwiseBinaryOp,
                  SumOp, ReduceAxisOp, MaxOp, MaxAxisOp, ExpOp, BroadcastOp, ContractOp, SqrtOp,
                  SwapAxesOp, ReshapeLikeOp, SelectCmpOp, IterateOp, StepMulOp, StepAddOp,
                  StepSubOp, StepDivOp, StepContractOp>();
  }
  static llvm::StringRef getDialectNamespace() { return "mdsl_admission"; }
};

mlir::DictionaryAttr sourceAttr(mlir::Builder &b, SourceSite site) {
  return b.getDictionaryAttr({b.getNamedAttr("file_id", b.getI64IntegerAttr(site.file_id)),
                             b.getNamedAttr("offset", b.getI64IntegerAttr(site.offset)),
                             b.getNamedAttr("length", b.getI64IntegerAttr(site.length)),
                             b.getNamedAttr("line", b.getI64IntegerAttr(site.line)),
                             b.getNamedAttr("column", b.getI64IntegerAttr(site.column))});
}
mlir::ArrayAttr strings(mlir::Builder &b, llvm::ArrayRef<llvm::StringRef> names) {
  llvm::SmallVector<mlir::Attribute> result;
  for (auto name : names)
    result.push_back(b.getStringAttr(name));
  return b.getArrayAttr(result);
}
llvm::StringRef mapObligation(mlir::Value lhs, mlir::Value rhs) {
  if (rhs.getType().isF32()) return "map_vs";
  const auto t = mlir::dyn_cast<mlir::RankedTensorType>(lhs.getType());
  return t && t.getRank() > 1 ? "map_tt" : "map_vv";
}
// One closed mapping for construction and independent verification. Only
// structural details live here: shape and type legality belong to Program.
struct Arithmetic {
  using K = Operation::Kind;
  K kind;
  llvm::StringRef name;
  bool full() const { return kind == K::Sum || kind == K::Max; }
  bool selectedAxis() const { return kind == K::ReduceAxis || kind == K::MaxAxis; }
  bool maximumf() const { return kind == K::Max || kind == K::MaxAxis; }
  bool select() const { return kind == K::SelectCmp; }
  bool preservesBits() const { return kind == K::SwapAxes || kind == K::ReshapeLike || select(); }
  bool unary() const { return full() || selectedAxis() || kind == K::Sqrt || kind == K::Exp || kind == K::SwapAxes; }
  bool reduction() const { return full() || selectedAxis() || kind == K::Contract || kind == K::Dot; }
  bool scalarInput(mlir::Operation *op) const {
    return (kind == K::ElementwiseBinary || kind == K::Sqrt || kind == K::Exp) &&
           op->getOperand(1).getType().isF32();
  }
  bool scalar(mlir::Operation *op) const {
    return full() || kind == K::Dot || kind == K::ScalarMul || kind == K::ScalarAdd || scalarInput(op);
  }
  const char *identity() const { return maximumf() ? "negative_infinity_f32" : "positive_zero_f32"; }
  unsigned axes() const {
    return (kind == K::Contract || kind == K::SwapAxes) ? 2 : (selectedAxis() || kind == K::Broadcast) ? 1 : 0;
  }
  llvm::StringRef obligation(mlir::Operation *op) const {
    if (scalarInput(op)) return kind == K::Exp ? "scalar_exp" : "scalar";
    if (kind == K::ElementwiseBinary) return mapObligation(op->getOperand(1), op->getOperand(2));
    if (kind == K::ScalarAdd || kind == K::ScalarMul) return "scalar";
    return name.drop_front(llvm::StringRef("mdsl_admission.").size());
  }
};
const Arithmetic iterationMath{Operation::Kind::Iterate, IterateOp::getOperationName()};
const Arithmetic arithmeticOps[] = {
    {Operation::Kind::Dot, DotOp::getOperationName()},
    {Operation::Kind::ScalarMul, ScalarMulOp::getOperationName()},
    {Operation::Kind::ScalarAdd, ScalarAddOp::getOperationName()},
    {Operation::Kind::ElementwiseBinary, ElementwiseBinaryOp::getOperationName()},
    {Operation::Kind::Sum, SumOp::getOperationName()},
    {Operation::Kind::ReduceAxis, ReduceAxisOp::getOperationName()},
    {Operation::Kind::Max, MaxOp::getOperationName()},
    {Operation::Kind::MaxAxis, MaxAxisOp::getOperationName()},
    {Operation::Kind::Exp, ExpOp::getOperationName()},
    {Operation::Kind::Contract, ContractOp::getOperationName()},
    {Operation::Kind::Broadcast, BroadcastOp::getOperationName()},
    {Operation::Kind::SwapAxes, SwapAxesOp::getOperationName()},
    {Operation::Kind::ReshapeLike, ReshapeLikeOp::getOperationName()},
    {Operation::Kind::SelectCmp, SelectCmpOp::getOperationName()},
    {Operation::Kind::Sqrt, SqrtOp::getOperationName()},
};
const Arithmetic *arithmeticOp(llvm::StringRef name) {
  for (const auto &op : arithmeticOps)
    if (op.name == name) return &op;
  return nullptr;
}
const Arithmetic &arithmeticOp(Operation::Kind kind) {
  for (const auto &op : arithmeticOps)
    if (op.kind == kind) return op;
  llvm_unreachable("verified arithmetic kind");
}
constexpr std::array<llvm::StringLiteral, 4> mapNames{"add", "mul", "sub", "div"};
// In Comparison order. Only not_equal is true on unordered f32 inputs.
constexpr std::array<llvm::StringLiteral, 6> selectPredicates{"olt", "ole", "oeq", "une", "ogt", "oge"};
// Called only after building or verifying the two isolated arguments.
llvm::StringRef iterationKind(mlir::Operation *op) {
  if (!op->getRegion(0).front().getArgument(0).getType().isF32()) return "iterate_state";
  if (op->getOperand(2).getType().isF32()) return "iterate";
  return op->getOperand(3).getType().isF32() ? "iterate_elements" : "iterate_field";
}
mlir::DictionaryAttr obligations(mlir::Builder &b, llvm::StringRef kind) {
  if (kind == "iterate_state")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"square_matrix_matches_state_axis_before_count", "count_in_0_to_int64_max_at_frontier", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("realization_required", strings(b, {"whole_previous_state", "same_shape", "invariant_unchanged", "zero_trips_preserve_seed_bits", "immutable_result"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "iterate_field")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"invariant_same_shape_before_count", "count_in_0_to_int64_max_at_frontier", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("realization_required", strings(b, {"ordered_state_recurrence_per_element", "same_shape", "invariant_at_same_coordinate", "invariant_unchanged", "zero_trips_preserve_seed_bits", "immutable_result"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "iterate_elements")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"count_in_0_to_int64_max_at_frontier", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("realization_required", strings(b, {"ordered_state_recurrence_per_element", "same_shape", "invariant_unchanged", "zero_trips_preserve_seed_bits", "immutable_result"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "iterate")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"count_in_0_to_int64_max_at_frontier", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("realization_required", strings(b, {"ordered_state_recurrence", "invariant_unchanged", "zero_trips_preserve_seed_bits"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "read_scalar")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"rank_zero_f32_view_compatible", "declared_capacity_at_least_one", "read_access"})),
        b.getNamedAttr("caller_unproven", strings(b, {"initialized_f32_objects", "capacity", "lifetime", "race_freedom"})),
        b.getNamedAttr("realization_required", strings(b, {"preserve_f32_object_representation", "fp_status_traps_preservation"}))});
  if (kind == "read")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"extent_index_representable", "extent_product_representable", "dense_row_major_f32_view_compatible", "read_access"})),
        b.getNamedAttr("caller_unproven", strings(b, {"initialized_f32_objects", "capacity", "lifetime", "race_freedom"}))});
  if (kind == "check_gemm" || kind == "check_gemv")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"contraction_shape_equal", "result_extent_product_representable", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "exp" || kind == "scalar_exp")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", kind == "exp" ?
            strings(b, {"immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"}) :
            strings(b, {"rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "host_expf_f32", "errno_preservation", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "select_cmp")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"all_four_shapes_equal", "immutable_result_allocation", "gradual_underflow"})),
        b.getNamedAttr("realization_required", strings(b, {"eager_operands", "pointwise_f32_comparison", "preserve_selected_f32_object_representation"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "swap_axes" || kind == "reshape_like")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", kind == "reshape_like" ?
            strings(b, {"element_counts_equal", "result_extent_product_representable", "immutable_result_allocation"}) :
            strings(b, {"result_extent_product_representable", "immutable_result_allocation"})),
        b.getNamedAttr("realization_required", kind == "reshape_like" ?
            strings(b, {"rhs_shape_only", "preserve_row_major_sequence", "preserve_f32_object_representation"}) :
            strings(b, {"exchange_selected_axes", "preserve_f32_object_representation"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "broadcast" || kind == "sum_axis" || kind == "max_axis" || kind == "contract")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", kind == "broadcast" ?
            strings(b, {"projected_extents_equal", "immutable_result_allocation"}) : kind == "contract" ?
            strings(b, {"contraction_shape_equal", "result_extent_product_representable", "immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"}) :
            strings(b, {"result_extent_product_representable", "immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "map_vv" || kind == "map_vs" || kind == "map_tt" || kind == "sqrt")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", kind == "map_tt" ?
            strings(b, {"all_logical_extents_equal", "immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"}) : kind == "map_vv" ?
            strings(b, {"vector_lengths_equal", "immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"}) :
            strings(b, {"immutable_result_allocation", "rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "dot" || kind == "scalar" || kind == "sum" || kind == "max")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", kind == "dot" ?
            strings(b, {"vector_lengths_equal", "rounding_nearest_ties_even", "gradual_underflow"}) :
            strings(b, {"rounding_nearest_ties_even", "gradual_underflow"})),
        b.getNamedAttr("dispatch_retained", strings(b, {"implementation_legality", "fp_status_traps_preservation", "completion", "failure_attribution"}))});
  if (kind == "publish")
    return b.getDictionaryAttr({
        b.getNamedAttr("runtime_required", strings(b, {"destination_shape_layout", "dense_row_major_f32_view_compatible", "write_access"})),
        b.getNamedAttr("caller_unproven", strings(b, {"capacity", "lifetime", "race_freedom"})),
        b.getNamedAttr("realization_required", strings(b, {"preserve_live_immutable_values", "alias_safe_publication", "completion"}))});
  return b.getDictionaryAttr({
      b.getNamedAttr("runtime_required", strings(b, {"read_access", "observation_ready"})),
      b.getNamedAttr("caller_unproven", strings(b, {"capacity", "lifetime", "race_freedom"})),
      b.getNamedAttr("dispatch_retained", strings(b, {"observation_completion", "failure_attribution"}))});
}
void addSource(mlir::Operation *op, mlir::Builder &b, const Operation &source,
               const std::string &path) {
  op->setAttr("source", sourceAttr(b, source.site));
  llvm::SmallVector<mlir::Attribute> calls;
  for (const auto &site : source.helper_calls)
    calls.push_back(sourceAttr(b, site));
  op->setAttr("helper_calls", b.getArrayAttr(calls));
  op->setAttr("frontier", b.getStringAttr(path));
}
const char *reductionOrder(mlir::Operation *op, bool reassociate, const Arithmetic *math) {
  if (math && !math->reduction()) return "none";
  if (math && math->selectedAxis()) return "increasing_selected_axis";
  if (!math || !math->full()) return reassociate ? "reassociation_permitted" : "increasing_k";
  // Malformed supplied witnesses are checked without assuming operand arity/type.
  if (op->getNumOperands() > 1)
    if (auto t = mlir::dyn_cast<mlir::RankedTensorType>(op->getOperand(1).getType()); t && t.getRank() > 1)
      return "lexicographic_increasing_axes_last_fastest";
  return "increasing_axis0";
}
void addNumerics(mlir::Operation *op, mlir::Builder &b, NumericalProfile profile, const Arithmetic *math = nullptr) {
  const bool reassociate = profile == NumericalProfile::ReassociateF32;
  const bool libm = profile == NumericalProfile::HostLibmF32;
  const bool maxFold = math && math->maximumf();
  const bool exact = math && math->preservesBits();
  op->setAttr("numerical_profile", b.getStringAttr(libm ? "host_libm_f32" : reassociate ? "reassociate_f32" : "strict_f32"));
  op->setAttr("accumulator", b.getStringAttr(math && !math->reduction() ? "none" : "f32"));
  op->setAttr("reduction_order", b.getStringAttr(reductionOrder(op, reassociate, math)));
  op->setAttr("multiply_add_contraction", b.getStringAttr(reassociate ? "permitted" : "forbidden"));
  // Host expf under RNE is not a correct-rounding or cross-host promise.
  op->setAttr("operation_boundary_rounding", b.getStringAttr(exact ? "none" : libm ? "host_expf_under_rne" : "f32_nearest_ties_even"));
  op->setAttr("cross_operation_reassociation", b.getStringAttr("forbidden"));
  op->setAttr("special_values", b.getStringAttr(maxFold ? "maximumf_propagate_nan" : "ieee_f32_no_finite_assumption"));
  op->setAttr("signed_zero", b.getStringAttr(exact ? "preserved" : maxFold ? "positive_zero_wins_tie" : "not_ignored"));
  op->setAttr("nan_payload", b.getStringAttr(exact ? "preserved" : "unspecified"));
  op->setAttr("fp_status_traps", b.getStringAttr("adaptation_unresolved_execution_forbidden"));
}
mlir::Operation *create(mlir::OpBuilder &b, llvm::StringRef name,
                       mlir::ValueRange operands, mlir::TypeRange results,
                       unsigned regions = 0) {
  mlir::OperationState state(b.getUnknownLoc(), name);
  state.addOperands(operands);
  state.addTypes(results);
  for (unsigned i = 0; i != regions; ++i)
    state.addRegion();
  return b.create(state);
}
struct BuildState {
  std::map<Id, mlir::Value> resources, parameters, values;
  mlir::Value order;
  std::string epoch = "entry";
};
mlir::Value buildDimension(mlir::OpBuilder &b, const Dimension &dim,
                            const BuildState &state) {
  if (dim.kind == Dimension::Kind::Literal)
    return b.create<mlir::arith::ConstantIntOp>(b.getUnknownLoc(), dim.literal, 64);
  if (dim.kind == Dimension::Kind::ShapeParameter)
    return state.parameters.at(dim.reference);
  auto *op = create(b, DimOp::getOperationName(), state.values.at(dim.reference), b.getI64Type());
  op->setAttr("axis", b.getI64IntegerAttr(dim.valueAxis()));
  return op->getResult(0);
}
std::int64_t dimensionExtent(const Dimension &dim, const BuildState &state) {
  if (dim.kind == Dimension::Kind::Literal)
    return static_cast<std::int64_t>(dim.literal);
  if (dim.kind == Dimension::Kind::ShapeParameter)
    return dynamic;
  return mlir::cast<mlir::RankedTensorType>(state.values.at(dim.reference).getType())
      .getDimSize(dim.valueAxis());
}
ValueType semanticType(mlir::RankedTensorType ranked) {
  auto type = ValueType::tensor(ElementType::F32, ranked.getRank());
  for (std::size_t i = 0; i < type.shape.extents.size(); ++i)
    if (!ranked.isDynamicDim(i)) type.shape.extents[i] = ranked.getDimSize(i);
  return type;
}
ValueType issuedType(mlir::Value value) {
  if (value.getType().isF32()) return ValueType::scalar(ElementType::F32);
  return semanticType(mlir::cast<mlir::RankedTensorType>(value.getType()));
}
// The caller has checked all input types, the arity and the order edge.
bool inferArithmetic(const Operation &op, mlir::ValueRange inputs, ValueType &result, std::string &error) {
  const auto lhs = issuedType(inputs[1]);
  if (op.kind == Operation::Kind::SelectCmp)
    return detail::selectResultType(lhs, issuedType(inputs[2]), issuedType(inputs[3]),
                                    issuedType(inputs[4]), result, error);
  std::optional<ValueType> rhs;
  if (inputs.size() == 3) rhs = issuedType(inputs[2]);
  return detail::arithmeticResultType(op, lhs, rhs ? &*rhs : nullptr, result, error);
}
mlir::Type witnessType(mlir::OpBuilder &b, const ValueType &type) {
  if (type.kind == ValueKind::Scalar) return b.getF32Type();
  llvm::SmallVector<std::int64_t> shape;
  for (const auto extent : type.shape.extents)
    shape.push_back(extent ? static_cast<std::int64_t>(*extent) : dynamic);
  return mlir::RankedTensorType::get(shape, b.getF32Type());
}
// One closed vocabulary for emission and reconstruction, with the same
// semantic operator tags as in a top-level scalar expression.
struct StepEncoding {
  llvm::StringRef name;
  Operation::Kind kind;
  ElementwiseKind elementwise = ElementwiseKind::Add;
};
const StepEncoding stepOps[] = {
    {StepContractOp::getOperationName(), Operation::Kind::Contract},
    {StepAddOp::getOperationName(), Operation::Kind::ScalarAdd},
    {StepMulOp::getOperationName(), Operation::Kind::ScalarMul},
    {StepSubOp::getOperationName(), Operation::Kind::ElementwiseBinary, ElementwiseKind::Sub},
    {StepDivOp::getOperationName(), Operation::Kind::ElementwiseBinary, ElementwiseKind::Div},
};

void buildIterationBody(mlir::OpBuilder &b, mlir::Operation *op, const Iteration &iteration) {
  op->setAttr("step_definition", sourceAttr(b, iteration.site));
  mlir::OpBuilder::InsertionGuard guard(b);
  auto *block = b.createBlock(&op->getRegion(0));
  // Positional binding is (previous state, invariant), never an outer lookup.
  std::map<Id, mlir::Value> locals;
  const bool whole = iteration.domain == Iteration::Domain::WholeState;
  for (unsigned i = 0; i != 2; ++i) {
    mlir::Type type = whole ? op->getOperand(i + 2).getType() : b.getF32Type();
    locals[i + 1] = block->addArgument(type, b.getUnknownLoc());
  }
  for (const auto &step : iteration.body) {
    auto it = std::find_if(std::begin(stepOps), std::end(stepOps), [&](const StepEncoding &s) {
      return s.kind == step.kind && s.elementwise == step.elementwise;
    });
    assert(it != std::end(stepOps) && "verified step operator");
    auto *math = create(b, it->name, {locals.at(step.lhs), locals.at(step.rhs)}, locals.at(1).getType());
    if (step.kind == Operation::Kind::Contract) {
      math->setAttr("axis", b.getI64IntegerAttr(step.axis));
      math->setAttr("axis2", b.getI64IntegerAttr(step.axis2));
      math->setAttr("initial_accumulator", b.getStringAttr(arithmeticOp(step.kind).identity()));
    }
    math->setAttr("source", sourceAttr(b, step.site));
    math->setAttr("local_id", b.getI64IntegerAttr(step.result));
    addNumerics(math, b, step.numerical_profile, &arithmeticOp(step.kind));
    locals[step.result] = math->getResult(0);
  }
  auto *yield = create(b, YieldOp::getOperationName(), locals.at(iteration.yield), {});
  yield->setAttr("source", sourceAttr(b, iteration.yield_site));
}
void buildBody(mlir::OpBuilder &b, const std::vector<Operation> &body,
               BuildState &state, const std::string &prefix) {
  const auto orderType = mdsl::RegionOrderType::get(b.getContext());
  for (std::size_t i = 0; i < body.size(); ++i) {
    const auto &source = body[i];
    const std::string path = prefix + "." + std::to_string(i);
    mlir::Operation *op = nullptr;
    switch (source.kind) {
    case Operation::Kind::Iterate: {
      auto count = buildDimension(b, source.iteration->count, state);
      auto seed = state.values.at(source.lhs);
      op = create(b, IterateOp::getOperationName(),
                  {state.order, count, seed, state.values.at(source.rhs)}, {seed.getType(), orderType}, 1);
      addNumerics(op, b, source.numerical_profile, &iterationMath);
      buildIterationBody(b, op, *source.iteration);
      op->setAttr("obligations", obligations(b, iterationKind(op)));
      op->setAttr("evidence", b.getStringAttr("required_not_discharged"));
      op->setAttr("failure", b.getStringAttr("ordered_checked_failure_no_write"));
      op->setAttr("value_id", b.getI64IntegerAttr(source.result));
      state.values[source.result] = op->getResult(0);
      state.order = op->getResult(1);
      break;
    }
    case Operation::Kind::ReadScalar:
    case Operation::Kind::Read: {
      const bool scalar = source.kind == Operation::Kind::ReadScalar;
      llvm::SmallVector<mlir::Value> inputs{state.order, state.resources.at(source.resource)};
      llvm::SmallVector<std::int64_t> extents;
      for (const auto &d : source.read_extents) {
        inputs.push_back(buildDimension(b, d, state));
        extents.push_back(dimensionExtent(d, state));
      }
      mlir::Type type = b.getF32Type();
      if (!scalar) type = mlir::RankedTensorType::get(extents, b.getF32Type());
      op = create(b, scalar ? ReadScalarOp::getOperationName() : ReadOp::getOperationName(), inputs, {type, orderType});
      op->setAttr("value_id", b.getI64IntegerAttr(source.result));
      op->setAttr("read_semantics", b.getStringAttr(scalar ? "immutable_f32_bits_at_frontier" : "immutable_contents_at_frontier"));
      op->setAttr("failure", b.getStringAttr("ordered_checked_read_failure_no_write"));
      state.values[source.result] = op->getResult(0);
      state.order = op->getResult(1);
      break;
    }
    case Operation::Kind::Gemm:
    case Operation::Kind::Gemv: {
      const bool vector = source.kind == Operation::Kind::Gemv;
      auto orientation = b.getStringAttr(source.orientation == MatrixOrientation::Normal ? "normal" : "transpose");
      auto lhs = state.values.at(source.lhs), rhs = state.values.at(source.rhs);
      auto *check = create(b, vector ? CheckGemvOp::getOperationName() : CheckOp::getOperationName(), {state.order, lhs, rhs}, orderType);
      if (vector) check->setAttr("matrix_orientation", orientation);
      addSource(check, b, source, path + ".check");
      addNumerics(check, b, source.numerical_profile);
      check->setAttr("obligations", obligations(b, vector ? "check_gemv" : "check_gemm"));
      check->setAttr("evidence", b.getStringAttr("required_not_discharged"));
      check->setAttr("failure", b.getStringAttr("ordered_checked_failure_no_write"));
      check->setAttr("resource_epoch", b.getStringAttr(state.epoch));
      auto lhsType = mlir::cast<mlir::RankedTensorType>(lhs.getType());
      auto rhsType = mlir::cast<mlir::RankedTensorType>(rhs.getType());
      ValueType resultType{};
      std::string ignored;
      if (!productType(vector, source.orientation, semanticType(lhsType), semanticType(rhsType), resultType, ignored))
        llvm_unreachable("verified Program contraction");
      auto type = witnessType(b, resultType);
      state.order = check->getResult(0);
      op = create(b, vector ? GemvOp::getOperationName() : GemmOp::getOperationName(), {state.order, lhs, rhs}, type);
      if (vector) op->setAttr("matrix_orientation", orientation);
      addNumerics(op, b, source.numerical_profile);
      op->setAttr("value_id", b.getI64IntegerAttr(source.result));
      op->setAttr("semantics", b.getStringAttr("immutable_mathematical_result"));
      state.values[source.result] = op->getResult(0);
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
      const auto &math = arithmeticOp(source.kind);
      llvm::SmallVector<mlir::Value> inputs{state.order, state.values.at(source.lhs)};
      if (!math.unary()) inputs.push_back(state.values.at(source.rhs));
      if (math.select()) {
        inputs.push_back(state.values.at(source.on_true));
        inputs.push_back(state.values.at(source.on_false));
      }
      ValueType result{};
      std::string ignored;
      if (!inferArithmetic(source, inputs, result, ignored))
        llvm_unreachable("verified Program arithmetic");
      op = create(b, math.name, inputs, {witnessType(b, result), orderType});
      addNumerics(op, b, source.numerical_profile, &math);
      if (source.kind == Operation::Kind::ElementwiseBinary) {
        op->setAttr("domain", b.getStringAttr(math.scalarInput(op) ? "scalar" : "all"));
        op->setAttr("elementwise", b.getStringAttr(mapNames[static_cast<unsigned>(source.elementwise)]));
      } else if (math.select()) {
        op->setAttr("domain", b.getStringAttr("all"));
        op->setAttr("predicate", b.getStringAttr(selectPredicates[static_cast<unsigned>(source.comparison)]));
      }
      if (math.axes()) op->setAttr("axis", b.getI64IntegerAttr(source.axis));
      if (math.axes() == 2) op->setAttr("axis2", b.getI64IntegerAttr(source.axis2));
      if (math.reduction() && source.kind != Operation::Kind::Dot)
        op->setAttr("initial_accumulator", b.getStringAttr(math.identity()));
      op->setAttr("obligations", obligations(b, math.obligation(op)));
      op->setAttr("evidence", b.getStringAttr("required_not_discharged"));
      op->setAttr("failure", b.getStringAttr("ordered_checked_failure_no_write"));
      op->setAttr("value_id", b.getI64IntegerAttr(source.result));
      state.values[source.result] = op->getResult(0);
      state.order = op->getResult(1);
      break;
    }
    case Operation::Kind::PublishScalar:
    case Operation::Kind::Publish:
      op = create(b, source.kind == Operation::Kind::PublishScalar ?
                  PublishScalarOp::getOperationName() : PublishOp::getOperationName(), {state.order, state.resources.at(source.resource), state.values.at(source.lhs)}, orderType);
      op->setAttr("failure", b.getStringAttr("may_partially_mutate_no_rollback"));
      op->setAttr("input_epoch", b.getStringAttr(state.epoch));
      state.epoch = path;
      op->setAttr("output_epoch", b.getStringAttr(state.epoch));
      state.order = op->getResult(0);
      break;
    case Operation::Kind::Observe:
      op = create(b, ObserveOp::getOperationName(), {state.order, state.resources.at(source.resource)}, orderType);
      op->setAttr("semantics", b.getStringAttr("guaranteed_current_resource_observation"));
      op->setAttr("failure", b.getStringAttr("ordered_observation_failure_no_rollback"));
      state.order = op->getResult(0);
      break;
    case Operation::Kind::ShapeIf: {
      auto lhs = buildDimension(b, source.condition_lhs, state);
      auto rhs = buildDimension(b, source.condition_rhs, state);
      const std::array predicates{mlir::arith::CmpIPredicate::ult, mlir::arith::CmpIPredicate::ule,
                                 mlir::arith::CmpIPredicate::eq, mlir::arith::CmpIPredicate::ne,
                                 mlir::arith::CmpIPredicate::ugt, mlir::arith::CmpIPredicate::uge};
      auto condition = mlir::arith::CmpIOp::create(b, b.getUnknownLoc(), predicates[static_cast<unsigned>(source.comparison)], lhs, rhs);
      op = create(b, ShapeIfOp::getOperationName(), {state.order, condition}, orderType, 2);
      op->setAttr("input_epoch", b.getStringAttr(state.epoch));
      for (unsigned branch = 0; branch != 2; ++branch) {
        auto *block = new mlir::Block;
        op->getRegion(branch).push_back(block);
        block->addArgument(orderType, b.getUnknownLoc());
        mlir::OpBuilder nested(b.getContext());
        nested.setInsertionPointToStart(block);
        auto branchState = state;
        branchState.order = block->getArgument(0);
        buildBody(nested, branch ? source.else_body : source.then_body, branchState,
                  path + (branch ? ".else" : ".then"));
        create(nested, YieldOp::getOperationName(), branchState.order, {});
        op->setAttr(branch ? "else_epoch" : "then_epoch", b.getStringAttr(branchState.epoch));
      }
      state.epoch = path + ".join";
      op->setAttr("output_epoch", b.getStringAttr(state.epoch));
      state.order = op->getResult(0);
      break;
    }
    }
    addSource(op, b, source, path);
    op->setAttr("resource_epoch", b.getStringAttr(state.epoch));
    if (source.kind == Operation::Kind::Read || source.kind == Operation::Kind::ReadScalar ||
        source.kind == Operation::Kind::Publish || source.kind == Operation::Kind::PublishScalar ||
        source.kind == Operation::Kind::Observe) {
      op->setAttr("resource_id", b.getI64IntegerAttr(source.resource));
      auto kind = source.kind == Operation::Kind::ReadScalar ? "read_scalar" :
                  source.kind == Operation::Kind::Read ? "read" :
                  source.kind == Operation::Kind::Observe ? "observe" : "publish";
      op->setAttr("obligations", obligations(b, kind));
      op->setAttr("evidence", b.getStringAttr("required_not_discharged"));
      if (source.kind != Operation::Kind::Observe)
        op->setAttr("storage_view", b.getStringAttr("requested_dense_row_major_f32"));
    }
  }
}

bool textIs(mlir::Operation *op, llvm::StringRef name, llvm::StringRef expected) {
  auto attr = op->getAttrOfType<mlir::StringAttr>(name);
  return attr && attr.getValue() == expected;
}
bool i64(mlir::Attribute attr, std::int64_t &value) {
  auto integer = mlir::dyn_cast_or_null<mlir::IntegerAttr>(attr);
  if (!integer || !integer.getType().isSignlessInteger(64))
    return false;
  value = integer.getInt();
  return true;
}
bool sourceValid(mlir::Attribute attr, const std::vector<SourceFile> &files, SourceSite *out = nullptr) {
  auto dict = mlir::dyn_cast_or_null<mlir::DictionaryAttr>(attr);
  std::int64_t file, offset, length, line, column;
  if (!dict || dict.size() != 5 || !i64(dict.get("file_id"), file) || file <= 0 ||
      !i64(dict.get("offset"), offset) || !i64(dict.get("length"), length) ||
      !i64(dict.get("line"), line) || !i64(dict.get("column"), column) ||
      offset < 0 || length <= 0 || line <= 0 || column <= 0 || length > maximum - offset)
    return false;
  SourceSite site{static_cast<std::uint64_t>(offset), static_cast<std::uint64_t>(length),
                  static_cast<std::uint64_t>(line), static_cast<std::uint64_t>(column),
                  static_cast<Id>(file)};
  if (!siteValid(site, files)) return false;
  if (out) *out = site;
  return true;
}
bool tensor(mlir::Type type) {
  auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(type);
  return ranked && ranked.getRank() >= 1 && ranked.getRank() <= maxDenseRank &&
         ranked.getElementType().isF32() && !ranked.getEncoding();
}
void allowNumerics(llvm::SmallVectorImpl<llvm::StringRef> &allowed) {
  allowed.append({"numerical_profile", "accumulator", "reduction_order", "multiply_add_contraction",
                  "operation_boundary_rounding", "cross_operation_reassociation", "special_values",
                  "signed_zero", "nan_payload", "fp_status_traps"});
}
bool numericsValid(mlir::Operation *op, const Arithmetic *math) {
  const bool libm = math && math->kind == Operation::Kind::Exp;
  const bool maxFold = math && math->maximumf();
  const bool exact = math && math->preservesBits();
  const bool reassociate = !math && textIs(op, "numerical_profile", "reassociate_f32");
  return (reassociate || textIs(op, "numerical_profile", libm ? "host_libm_f32" : "strict_f32")) &&
         textIs(op, "accumulator", math && !math->reduction() ? "none" : "f32") &&
         textIs(op, "reduction_order", reductionOrder(op, reassociate, math)) &&
         textIs(op, "multiply_add_contraction", reassociate ? "permitted" : "forbidden") &&
         textIs(op, "operation_boundary_rounding", exact ? "none" : libm ? "host_expf_under_rne" : "f32_nearest_ties_even") &&
         textIs(op, "cross_operation_reassociation", "forbidden") &&
         textIs(op, "special_values", maxFold ? "maximumf_propagate_nan" : "ieee_f32_no_finite_assumption") &&
         textIs(op, "signed_zero", exact ? "preserved" : maxFold ? "positive_zero_wins_tie" : "not_ignored") &&
         textIs(op, "nan_payload", exact ? "preserved" : "unspecified") &&
         textIs(op, "fp_status_traps", "adaptation_unresolved_execution_forbidden");
}
bool attrsAre(mlir::Operation *op, llvm::ArrayRef<llvm::StringRef> allowed,
              std::string &error) {
  for (auto attr : op->getAttrs())
    if (!llvm::is_contained(allowed, attr.getName().strref()))
      return fail(error, "unknown attribute on " + op->getName().getStringRef().str());
  return true;
}
struct VerifyState {
  const std::vector<SourceFile> *source_files = nullptr;
  mlir::Value order;
  std::string epoch = "entry";
  std::map<Id, mlir::Value> resources;
  llvm::DenseMap<mlir::Value, unsigned> resource_ranks;
  llvm::DenseSet<mlir::Value> values;
};
bool verifyIteration(mlir::Operation *op, const VerifyState &state, std::string &error) {
  const auto &files = *state.source_files;
  Iteration iteration;
  SourceSite call;
  if (!mlir::isa<IterateOp>(op) || op->getNumOperands() != 4 || op->getNumRegions() != 1 ||
      !op->getRegion(0).hasOneBlock() || !sourceValid(op->getAttr("source"), files, &call) ||
      call.file_id != 1 || !sourceValid(op->getAttr("step_definition"), files, &iteration.site) ||
      !numericsValid(op, &iterationMath) || !textIs(op, "failure", "ordered_checked_failure_no_write"))
    return fail(error, "invalid iterate structure, source or checked numerical contract");
  auto count = op->getOperand(1);
  auto parameter = mlir::dyn_cast<mlir::BlockArgument>(count);
  // The enclosing function's i64 arguments are verified Shape parameters.
  // Other i64 producers (notably value dimensions) are not legal counts.
  if (!count.getType().isSignlessInteger(64) ||
      (!(parameter && parameter.getOwner() == op->getBlock()) &&
       !count.getDefiningOp<mlir::arith::ConstantIntOp>()))
    return fail(error, "iterate count must be a nonnegative literal or shape parameter");
  auto &block = op->getRegion(0).front();
  if (block.empty() || block.getNumArguments() != 2)
    return fail(error, "iterate requires an isolated step with two arguments");
  llvm::DenseMap<mlir::Value, Id> locals;
  const auto stateType = block.getArgument(0).getType();
  const bool whole = tensor(stateType);
  if (whole) iteration.domain = Iteration::Domain::WholeState;
  for (unsigned i = 0; i < 2; ++i) {
    auto value = op->getOperand(i + 2);
    auto type = block.getArgument(i).getType();
    if (!state.values.count(value) || !(value.getType().isF32() || tensor(value.getType())) ||
        (whole ? type != value.getType() : !type.isF32()))
      return fail(error, "iterate argument does not match the state domain or invariant");
    locals[block.getArgument(i)] = i + 1;
  }
  llvm::SmallVector<llvm::StringRef> allowed{"source", "local_id"};
  allowNumerics(allowed);
  for (auto &step : block.without_terminator()) {
    auto it = std::find_if(std::begin(stepOps), std::end(stepOps), [&](const StepEncoding &s) {
      return s.name == step.getName().getStringRef();
    });
    if (iteration.body.size() >= maxIterationBodyOps ||
        it == std::end(stepOps) || (it->kind == Operation::Kind::Contract) != whole ||
        step.getNumOperands() != 2 || step.getNumResults() != 1 ||
        step.getResult(0).getType() != stateType || step.getNumRegions())
      return fail(error, "unexpected operation or type in iterate step");
    auto &math = iteration.body.emplace_back();
    math.kind = it->kind;
    math.elementwise = it->elementwise;
    if (whole) {
      if (iteration.body.size() != 1) return fail(error, "expected one whole-state contraction");
      allowed.append({"axis", "axis2", "initial_accumulator"});
      std::int64_t a, b;
      if (!i64(step.getAttr("axis"), a) || a < 0 || a >= maxDenseRank ||
          !i64(step.getAttr("axis2"), b) || b < 0 || b >= maxDenseRank ||
          !textIs(&step, "initial_accumulator", arithmeticOp(math.kind).identity()))
        return fail(error, "iterate contraction lost axes or initial accumulator");
      math.axis = a;
      math.axis2 = b;
    }
    std::int64_t id;
    if (!attrsAre(&step, allowed, error) || !numericsValid(&step, &arithmeticOp(math.kind)) ||
        !sourceValid(step.getAttr("source"), files, &math.site) ||
        !i64(step.getAttr("local_id"), id) || id <= 0)
      return fail(error, "invalid iterate step identity or numerical contract");
    math.lhs = locals.lookup(step.getOperand(0));
    math.rhs = locals.lookup(step.getOperand(1));
    math.result = static_cast<Id>(id);
    locals[step.getResult(0)] = math.result;
  }
  auto &yield = block.back();
  if (!mlir::isa<YieldOp>(yield) || yield.getNumOperands() != 1 ||
      !attrsAre(&yield, {"source"}, error) || !sourceValid(yield.getAttr("source"), files, &iteration.yield_site))
    return fail(error, "iterate step lacks a typed yield and source");
  iteration.yield = locals.lookup(yield.getOperand(0));
  return detail::verifyIterationBody(iteration, issuedType(op->getOperand(2)),
                                     issuedType(op->getOperand(3)), files, error);
}
std::int64_t knownExtent(mlir::Value value) {
  if (auto constant = value.getDefiningOp<mlir::arith::ConstantIntOp>())
    return constant.value();
  auto *op = value.getDefiningOp();
  std::int64_t axis;
  if (op && op->getName().getStringRef() == DimOp::getOperationName() &&
      op->getNumOperands() == 1 && tensor(op->getOperand(0).getType()) &&
      i64(op->getAttr("axis"), axis) && axis >= 0 && axis < mlir::cast<mlir::RankedTensorType>(op->getOperand(0).getType()).getRank())
    return mlir::cast<mlir::RankedTensorType>(op->getOperand(0).getType()).getDimSize(axis);
  return dynamic;
}
bool verifyBlock(mlir::Block &block, VerifyState &state, std::set<Id> &ids,
                  std::set<std::string> &frontiers, bool branch, unsigned depth,
                  std::string &error) {
  if (depth > 16)
    return fail(error, "shape-control nesting exceeds the bounded admission depth");
  mlir::Builder b(block.getParent()->getContext());
  auto orderType = mdsl::RegionOrderType::get(b.getContext());
  auto resourceType = mdsl::RegionDescriptorType::get(b.getContext());
  bool ended = false;
  mlir::Operation *pendingCheck = nullptr;
  for (auto &operation : block) {
    auto *op = &operation;
    auto name = op->getName().getStringRef();
    if (ended)
      return fail(error, "operation follows a terminator");
    if (name == "func.return" || name == YieldOp::getOperationName()) {
      if (pendingCheck || op->getNumOperands() != 1 || op->getOperand(0) != state.order ||
          op->getNumResults() || op->getNumRegions() || !op->getAttrs().empty() ||
          (branch != (name == YieldOp::getOperationName())))
        return fail(error, "effect completion token is dropped or branch terminator is invalid");
      ended = true;
      continue;
    }
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantIntOp>(op)) {
      if (pendingCheck || !constant.getType().isSignlessInteger(64) || constant.value() < 0 || !attrsAre(op, {"value"}, error))
        return fail(error, "invalid or misplaced nonnegative extent literal");
      continue;
    }
    if (auto comparison = mlir::dyn_cast<mlir::arith::CmpIOp>(op)) {
      if (pendingCheck || !comparison.getLhs().getType().isSignlessInteger(64) ||
          !comparison.getRhs().getType().isSignlessInteger(64) ||
          !attrsAre(op, {"predicate"}, error))
        return fail(error, "invalid shape comparison");
      const auto predicate = comparison.getPredicate();
      if (predicate != mlir::arith::CmpIPredicate::eq && predicate != mlir::arith::CmpIPredicate::ne &&
          predicate != mlir::arith::CmpIPredicate::ult && predicate != mlir::arith::CmpIPredicate::ule &&
          predicate != mlir::arith::CmpIPredicate::ugt && predicate != mlir::arith::CmpIPredicate::uge)
        return fail(error, "shape comparison is not an admitted unsigned predicate");
      continue;
    }
    if (name == DimOp::getOperationName()) {
      std::int64_t axis;
      if (pendingCheck || op->getNumOperands() != 1 || !state.values.count(op->getOperand(0)) ||
          op->getNumResults() != 1 || !op->getResult(0).getType().isSignlessInteger(64) ||
          op->getNumRegions() || !tensor(op->getOperand(0).getType()) || !i64(op->getAttr("axis"), axis) || axis < 0 ||
          axis >= mlir::cast<mlir::RankedTensorType>(op->getOperand(0).getType()).getRank() ||
          !attrsAre(op, {"axis"}, error))
        return fail(error, "invalid value-dimension query");
      continue;
    }
    if (name == BeginOp::getOperationName()) {
      if (branch || state.order || op->getNumOperands() || op->getNumResults() != 1 ||
          op->getResult(0).getType() != orderType || op->getNumRegions() || !op->getAttrs().empty())
        return fail(error, "invalid entry sequencing token");
      state.order = op->getResult(0);
      continue;
    }
    const bool vector = name == CheckGemvOp::getOperationName() || name == GemvOp::getOperationName();
    const auto *arithmetic = arithmeticOp(name);
    const bool select = arithmetic && arithmetic->select();
    const unsigned operands = select ? 5u : arithmetic && arithmetic->unary() ? 2u : 3u;
    const bool scalarPublish = name == PublishScalarOp::getOperationName();
    const bool scalarRead = name == ReadScalarOp::getOperationName(),
               read = scalarRead || name == ReadOp::getOperationName(),
               check = name == CheckOp::getOperationName() || name == CheckGemvOp::getOperationName(),
               gemm = name == GemmOp::getOperationName() || name == GemvOp::getOperationName(), publish = scalarPublish || name == PublishOp::getOperationName(),
               observe = name == ObserveOp::getOperationName(), shapeIf = name == ShapeIfOp::getOperationName();
    const bool iterate = name == IterateOp::getOperationName();
    if ((!read && !check && !gemm && !arithmetic && !publish && !observe && !shapeIf && !iterate) ||
        op->getNumOperands() == 0 || op->getOperand(0) != state.order)
      return fail(error, "unknown operation or broken ordered effect chain");
    if (pendingCheck && !gemm)
      return fail(error, "checked GEMM frontier is separated from its computation");
    auto calls = op->getAttrOfType<mlir::ArrayAttr>("helper_calls");
    auto frontier = op->getAttrOfType<mlir::StringAttr>("frontier");
    if (!sourceValid(op->getAttr("source"), *state.source_files) || !calls || !frontier || frontier.getValue().empty() ||
        !std::all_of(calls.begin(), calls.end(), [&](mlir::Attribute site) {
          return sourceValid(site, *state.source_files);
        }))
      return fail(error, "missing source/frontier identity");
    if (!frontiers.insert(frontier.getValue().str()).second)
      return fail(error, "duplicate source-effect frontier identity");
    if (!shapeIf && !iterate && op->getNumRegions())
      return fail(error, "unexpected nested region");
    if (!publish && !shapeIf && !textIs(op, "resource_epoch", state.epoch))
      return fail(error, "stale or forged resource epoch");
    llvm::SmallVector<llvm::StringRef> allowed{"source", "helper_calls", "frontier", "resource_epoch"};
    if (iterate) {
      allowed.append({"step_definition", "failure"});
      allowNumerics(allowed);
      if (branch || !calls.empty())
        return fail(error, "iterate must be a top-level operation outside helpers");
      if (!verifyIteration(op, state, error)) return false;
    }
    Operation math;
    if (arithmetic) math.kind = arithmetic->kind;
    if (check || gemm || arithmetic) {
      if (op->getNumOperands() != operands || !numericsValid(op, arithmetic) ||
          !llvm::all_of(op->getOperands().drop_front(), [&](mlir::Value value) {
            return state.values.count(value) &&
                   (tensor(value.getType()) || (arithmetic && value.getType().isF32()));
          }))
        return fail(error, "math lost operand values or numerical contract");
      if (arithmetic && arithmetic->scalarInput(op) && !calls.empty())
        return fail(error, "scalar elementwise operations require a region");
      allowNumerics(allowed);
      if (vector) {
        allowed.push_back("matrix_orientation");
        if (!textIs(op, "numerical_profile", "strict_f32") ||
            !(textIs(op, "matrix_orientation", "normal") || textIs(op, "matrix_orientation", "transpose")))
          return fail(error, "GEMV requires canonical orientation and strict profile");
      }
      if (math.kind == Operation::Kind::ElementwiseBinary) {
        allowed.append({"elementwise", "domain"});
        const auto found = std::find_if(mapNames.begin(), mapNames.end(),
            [&](llvm::StringRef value) { return textIs(op, "elementwise", value); });
        if (found == mapNames.end() || !textIs(op, "domain", arithmetic->scalarInput(op) ? "scalar" : "all"))
          return fail(error, "invalid elementwise operation or domain");
        math.elementwise = static_cast<ElementwiseKind>(found - mapNames.begin());
      } else if (select) {
        allowed.append({"predicate", "domain"});
        const auto found = std::find_if(selectPredicates.begin(), selectPredicates.end(),
            [&](llvm::StringRef value) { return textIs(op, "predicate", value); });
        if (found == selectPredicates.end() || !textIs(op, "domain", "all") || !calls.empty())
          return fail(error, "select_cmp requires a pointwise f32 predicate in a region");
        math.comparison = static_cast<Comparison>(found - selectPredicates.begin());
      }
      for (unsigned i = 0; arithmetic && i != arithmetic->axes(); ++i) {
        const auto key = i ? "axis2" : "axis";
        allowed.push_back(key);
        std::int64_t axis;
        if (!i64(op->getAttr(key), axis) || axis < 0 || axis >= maxDenseRank)
          return fail(error, "missing or invalid axis");
        (i ? math.axis2 : math.axis) = axis;
      }
      if (arithmetic && arithmetic->reduction() && math.kind != Operation::Kind::Dot) {
        allowed.push_back("initial_accumulator");
        if (!textIs(op, "initial_accumulator", arithmetic->identity()))
          return fail(error, "reduction lost the required f32 identity");
      }
    }
    if (read || publish || observe) {
      allowed.push_back("resource_id");
      std::int64_t resource;
      if (!i64(op->getAttr("resource_id"), resource) || resource <= 0 ||
          !state.resources.count(resource) || op->getNumOperands() < 2 ||
          op->getOperand(1) != state.resources.at(resource) || op->getOperand(1).getType() != resourceType)
        return fail(error, "resource identity does not bind its imported capability");
      if (read || publish) {
        allowed.push_back("storage_view");
        if (!textIs(op, "storage_view", "requested_dense_row_major_f32"))
          return fail(error, "resource effect lacks its required dense row-major f32 view contract");
      }
    }
    if (read || check || arithmetic || publish || observe || iterate) {
      allowed.append({"obligations", "evidence"});
      const auto kind = iterate ? iterationKind(op)
                                : arithmetic ? arithmetic->obligation(op) : scalarRead ? "read_scalar" : read ? "read" :
          check ? (vector ? "check_gemv" : "check_gemm") : publish ? "publish" : "observe";
      if (!textIs(op, "evidence", "required_not_discharged") || op->getAttr("obligations") != obligations(b, kind))
        return fail(error, "obligations were dropped, changed or asserted discharged");
    }
    if (read || gemm || arithmetic || iterate) {
      allowed.push_back("value_id");
      const bool scalarResult = (iterate && op->getOperand(2).getType().isF32()) ||
                                scalarRead || (arithmetic && arithmetic->scalar(op));
      std::int64_t id;
      if (!i64(op->getAttr("value_id"), id) || id <= 0 || !ids.insert(id).second ||
          op->getNumResults() != (gemm ? 1u : 2u) ||
          (scalarResult ? !op->getResult(0).getType().isF32() : !tensor(op->getResult(0).getType())))
        return fail(error, "immutable value identity or result type is invalid");
      state.values.insert(op->getResult(0));
    }
    if (read) {
      allowed.append({"read_semantics", "failure"});
      const auto rank = state.resource_ranks.lookup(op->getOperand(1));
      if (scalarRead != (rank == 0) || (scalarRead && !calls.empty()) || op->getNumOperands() != 2 + rank ||
          !llvm::all_of(op->getOperands().drop_front(2), [](mlir::Value v) { return v.getType().isSignlessInteger(64); }) ||
          op->getResult(1).getType() != orderType ||
          !textIs(op, "read_semantics", scalarRead ? "immutable_f32_bits_at_frontier" : "immutable_contents_at_frontier") ||
          !textIs(op, "failure", "ordered_checked_read_failure_no_write"))
        return fail(error, "read is not an immutable value at the current frontier");
      if (!scalarRead) {
        auto type = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
        if (type.getRank() != rank) return fail(error, "read rank differs from resource");
        for (unsigned axis = 0; axis != rank; ++axis) {
          const auto extent = knownExtent(op->getOperand(axis + 2));
          if (extent != dynamic && extent != type.getDimSize(axis))
            return fail(error, "read tensor shape contradicts its explicit extent");
          if (extent == dynamic && !type.isDynamicDim(axis))
            return fail(error, "read invents an unproved static extent");
        }
        if (!extentProduct(semanticType(type).shape, error))
          return false;
      }
      state.order = op->getResult(1);
    } else if (iterate) {
      if (op->getResult(1).getType() != orderType)
        return fail(error, "iterate lost its ordered check token");
      if (op->getResult(0).getType() != op->getOperand(2).getType())
        return fail(error, "iterate changed the carried state type or shape");
      state.order = op->getResult(1);
    } else if (arithmetic) {
      allowed.push_back("failure");
      ValueType result{};
      if (!inferArithmetic(math, op->getOperands(), result, error) ||
          result != issuedType(op->getResult(0)) || op->getResult(1).getType() != orderType ||
          !textIs(op, "failure", "ordered_checked_failure_no_write"))
        return fail(error, "invalid element type, arithmetic result shape or checked frontier");
      state.order = op->getResult(1);
    } else if (check) {
      allowed.push_back("failure");
      if (op->getNumResults() != 1 || op->getResult(0).getType() != orderType ||
          !textIs(op, "failure", "ordered_checked_failure_no_write"))
        return fail(error, "checked failure contract is invalid");
      pendingCheck = op;
      state.order = op->getResult(0);
    } else if (gemm) {
      allowed.push_back("semantics");
      if (!pendingCheck ||
          (pendingCheck->getName().getStringRef() == CheckGemvOp::getOperationName()) != vector ||
          pendingCheck->getAttr("matrix_orientation") != op->getAttr("matrix_orientation") ||
          pendingCheck->getOperand(1) != op->getOperand(1) ||
          pendingCheck->getOperand(2) != op->getOperand(2) ||
          pendingCheck->getAttr("numerical_profile") != op->getAttr("numerical_profile") ||
          !textIs(op, "semantics", "immutable_mathematical_result"))
        return fail(error, "GEMM bypasses its exact checked operand/profile contract");
      auto lhs = mlir::cast<mlir::RankedTensorType>(op->getOperand(1).getType());
      auto rhs = mlir::cast<mlir::RankedTensorType>(op->getOperand(2).getType());
      auto result = mlir::cast<mlir::RankedTensorType>(op->getResult(0).getType());
      ValueType expected{};
      const auto orientation = textIs(op, "matrix_orientation", "transpose") ?
          MatrixOrientation::Transpose : MatrixOrientation::Normal;
      if (!productType(vector, orientation, semanticType(lhs), semanticType(rhs), expected, error) ||
          expected != semanticType(result))
        return fail(error, "invalid contraction operand/result geometry");
      pendingCheck = nullptr;
    } else if (publish || observe) {
      allowed.push_back("failure");
      if (op->getNumResults() != 1 || op->getResult(0).getType() != orderType ||
          op->getNumOperands() != (publish ? 3u : 2u))
        return fail(error, "resource effect has invalid operands/results");
      if (publish) {
        allowed.append({"input_epoch", "output_epoch"});
        const auto type = op->getOperand(2).getType();
        const auto rank = state.resource_ranks.lookup(op->getOperand(1));
        if (!state.values.count(op->getOperand(2)) ||
            (scalarPublish ? (!type.isF32() || rank != 0) :
             (!tensor(type) || mlir::cast<mlir::RankedTensorType>(type).getRank() != rank)) ||
            !textIs(op, "input_epoch", state.epoch) ||
            !textIs(op, "output_epoch", frontier.getValue()) ||
            !textIs(op, "resource_epoch", frontier.getValue()) ||
            !textIs(op, "failure", "may_partially_mutate_no_rollback"))
          return fail(error, "publication lost value, version or partial-failure meaning");
        state.epoch = frontier.getValue().str();
      } else {
        allowed.push_back("semantics");
        if (!textIs(op, "semantics", "guaranteed_current_resource_observation") ||
            !textIs(op, "failure", "ordered_observation_failure_no_rollback"))
          return fail(error, "observation was weakened or lost its failure frontier");
      }
      state.order = op->getResult(0);
    } else if (shapeIf) {
      allowed.append({"input_epoch", "then_epoch", "else_epoch", "output_epoch"});
      if (op->getNumOperands() != 2 || !op->getOperand(1).getType().isInteger(1) ||
          op->getNumResults() != 1 || op->getResult(0).getType() != orderType ||
          op->getNumRegions() != 2 || !textIs(op, "input_epoch", state.epoch))
        return fail(error, "shape-if lost its condition or incoming resource state");
      for (unsigned i = 0; i != 2; ++i) {
        auto &region = op->getRegion(i);
        if (!region.hasOneBlock() || region.front().getNumArguments() != 1 ||
            region.front().getArgument(0).getType() != orderType)
          return fail(error, "shape-if branch lacks its effect argument");
        auto branchState = state;
        branchState.order = region.front().getArgument(0);
        if (!verifyBlock(region.front(), branchState, ids, frontiers, true, depth + 1, error) ||
            !textIs(op, i ? "else_epoch" : "then_epoch", branchState.epoch))
          return fail(error, "shape-if branch resource state is not joined");
      }
      state.epoch = frontier.getValue().str() + ".join";
      if (!textIs(op, "output_epoch", state.epoch) || !textIs(op, "resource_epoch", state.epoch))
        return fail(error, "shape-if joined resource state is invalid");
      if (!frontiers.insert(state.epoch).second)
        return fail(error, "shape-if join reuses a prior source-effect frontier");
      state.order = op->getResult(0);
    }
    if (!attrsAre(op, allowed, error))
      return false;
  }
  return ended || fail(error, "region drops its completion effect token");
}
} // namespace

void registerDialects(mlir::MLIRContext &context) {
  context.getOrLoadDialect<mdsl::MatcoreDialect>();
  context.getOrLoadDialect<mlir::func::FuncDialect>();
  context.getOrLoadDialect<mlir::arith::ArithDialect>();
  context.getOrLoadDialect<AdmissionDialect>();
}
Result buildModule(const Program &program, mlir::MLIRContext &context) {
  Result result;
  if (!verifyProgram(program, result.error))
    return result;
  registerDialects(context);
  mlir::OpBuilder b(&context);
  result.module = mlir::ModuleOp::create(b.getUnknownLoc());
  auto module = *result.module;
  const bool typed = llvm::any_of(program.regions, [](const Region &r) {
    return !r.scalar_parameters.empty() || llvm::any_of(r.resources, [](const Resource &v) { return v.type.shape.extents.size() != 2; });
  });
  module->setAttr("mdsl_admission.schema", b.getStringAttr(typed ? "private_closed_region_typed_v1" : "private_closed_region_v1"));
  module->setAttr("mdsl_admission.authority", b.getStringAttr("inspection_only_no_execution"));
  module->setAttr("mdsl_admission.aliasing", b.getStringAttr("all_resources_may_alias"));
  module->setAttr("mdsl_admission.shape_scalar", b.getStringAttr("unsigned_64_no_target_index_narrowing"));
  module->setAttr("mdsl_admission.source_identity", b.getStringAttr(program.source_identity));
  module->setAttr("mdsl_admission.source_sha256", b.getStringAttr(program.source_sha256));
  module->setAttr("mdsl_admission.header_sha256", b.getStringAttr(program.header_sha256));
  module->setAttr("mdsl_admission.compiler_identity", b.getStringAttr(program.compiler_identity));
  llvm::SmallVector<mlir::Attribute> files;
  for (const auto &file : program.source_files)
    files.push_back(b.getDictionaryAttr({
        b.getNamedAttr("id", b.getI64IntegerAttr(file.id)),
        b.getNamedAttr("path", b.getStringAttr(file.path)),
        b.getNamedAttr("sha256", b.getStringAttr(file.sha256)),
        b.getNamedAttr("byte_size", b.getI64IntegerAttr(file.byte_size))}));
  module->setAttr("mdsl_admission.source_files", b.getArrayAttr(files));
  for (std::size_t i = 0; i < program.regions.size(); ++i) {
    const auto &region = program.regions[i];
    llvm::SmallVector<mlir::Type> inputs(region.resources.size(), mdsl::RegionDescriptorType::get(&context));
    inputs.append(region.shape_parameters.size(), b.getI64Type());
    inputs.append(region.scalar_parameters.size(), b.getF32Type());
    auto orderType = mdsl::RegionOrderType::get(&context);
    auto function = mlir::func::FuncOp::create(b.getUnknownLoc(), region.name, b.getFunctionType(inputs, orderType));
    function.setPrivate();
    function->setAttr("mdsl_admission.source", sourceAttr(b, region.site));
    function->setAttr("mdsl_admission.aliasing", b.getStringAttr("all_resources_may_alias"));
    module.push_back(function);
    auto *block = function.addEntryBlock();
    b.setInsertionPointToStart(block);
    BuildState state;
    unsigned argument = 0;
    for (const auto &resource : region.resources) {
      state.resources[resource.id] = block->getArgument(argument);
      if (resource.type.shape.extents.size() != 2)
        function.setArgAttr(argument, "mdsl_admission.resource_rank", b.getI64IntegerAttr(resource.type.shape.extents.size()));
      function.setArgAttr(argument, "mdsl_admission.resource_id", b.getI64IntegerAttr(resource.id));
      function.setArgAttr(argument, "mdsl_admission.source_parameter", b.getI64IntegerAttr(resource.parameter_index));
      function.setArgAttr(argument++, "mdsl_admission.name", b.getStringAttr(resource.name));
    }
    for (const auto &parameter : region.shape_parameters) {
      state.parameters[parameter.id] = block->getArgument(argument);
      function.setArgAttr(argument, "mdsl_admission.shape_id", b.getI64IntegerAttr(parameter.id));
      function.setArgAttr(argument, "mdsl_admission.source_parameter", b.getI64IntegerAttr(parameter.parameter_index));
      function.setArgAttr(argument++, "mdsl_admission.name", b.getStringAttr(parameter.name));
    }
    for (const auto &parameter : region.scalar_parameters) {
      state.values[parameter.id] = block->getArgument(argument);
      function.setArgAttr(argument, "mdsl_admission.value_id", b.getI64IntegerAttr(parameter.id));
      function.setArgAttr(argument, "mdsl_admission.source_parameter", b.getI64IntegerAttr(parameter.parameter_index));
      function.setArgAttr(argument++, "mdsl_admission.name", b.getStringAttr(parameter.name));
    }
    state.order = create(b, BeginOp::getOperationName(), {}, orderType)->getResult(0);
    buildBody(b, region.body, state, "region" + std::to_string(i));
    mlir::func::ReturnOp::create(b, b.getUnknownLoc(), state.order);
  }
  if (!verifyModule(module, result.error))
    result.module = nullptr;
  return result;
}
bool verifyModule(mlir::ModuleOp module, std::string &error) {
  error.clear();
  if (!module || mlir::failed(mlir::verify(module)))
    return fail(error, "invalid registered MLIR");
  const bool typed = textIs(module, "mdsl_admission.schema", "private_closed_region_typed_v1");
  if ((!typed && !textIs(module, "mdsl_admission.schema", "private_closed_region_v1")) ||
      !textIs(module, "mdsl_admission.authority", "inspection_only_no_execution") ||
      !textIs(module, "mdsl_admission.aliasing", "all_resources_may_alias") ||
      !textIs(module, "mdsl_admission.shape_scalar", "unsigned_64_no_target_index_narrowing") ||
      !attrsAre(module, {"mdsl_admission.schema", "mdsl_admission.authority", "mdsl_admission.aliasing",
                        "mdsl_admission.shape_scalar",
                        "mdsl_admission.source_identity", "mdsl_admission.source_sha256", "mdsl_admission.header_sha256",
                        "mdsl_admission.compiler_identity", "mdsl_admission.source_files"}, error))
    return fail(error, "module changes private inspection authority or alias contract");
  for (auto name : {"mdsl_admission.source_identity", "mdsl_admission.compiler_identity"}) {
    auto value = module->getAttrOfType<mlir::StringAttr>(name);
    if (!value || value.getValue().empty())
      return fail(error, "module lacks source/compiler identity");
  }
  for (auto name : {"mdsl_admission.source_sha256", "mdsl_admission.header_sha256"}) {
    auto value = module->getAttrOfType<mlir::StringAttr>(name);
    if (!value || !digest(value.str()))
      return fail(error, "invalid source/header digest");
  }
  std::vector<SourceFile> files;
  auto table = module->getAttrOfType<mlir::ArrayAttr>("mdsl_admission.source_files");
  if (!table || table.empty() || table.size() > 4096)
    return fail(error, "missing or excessive semantic source-file table");
  for (auto item : table) {
    auto row = mlir::dyn_cast<mlir::DictionaryAttr>(item);
    auto path = row ? row.getAs<mlir::StringAttr>("path") : mlir::StringAttr{};
    auto hash = row ? row.getAs<mlir::StringAttr>("sha256") : mlir::StringAttr{};
    std::int64_t id, size;
    if (!row || row.size() != 4 || !path || !hash || !i64(row.get("id"), id) ||
        !i64(row.get("byte_size"), size) || id <= 0 || size <= 0)
      return fail(error, "invalid semantic source-file record");
    files.push_back({static_cast<Id>(id), path.str(), hash.str(), static_cast<std::uint64_t>(size)});
  }
  if (!filesValid(files, module->getAttrOfType<mlir::StringAttr>("mdsl_admission.source_identity").str(),
                  module->getAttrOfType<mlir::StringAttr>("mdsl_admission.source_sha256").str()))
    return fail(error, "semantic source-file table disagrees with entry or deterministic identity");
  if (module.getBody()->empty())
    return fail(error, "empty admission module");
  for (auto &operation : *module.getBody()) {
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(operation);
    if (!function || function.isExternal() || !function.isPrivate() ||
        !function.getBody().hasOneBlock() || function.getNumResults() != 1 ||
        function.getResultTypes()[0] != mdsl::RegionOrderType::get(module.getContext()) ||
        !sourceValid(function->getAttr("mdsl_admission.source"), files) ||
        !textIs(function, "mdsl_admission.aliasing", "all_resources_may_alias") ||
        !attrsAre(function, {"sym_name", "sym_visibility", "function_type", "arg_attrs",
                            "mdsl_admission.source", "mdsl_admission.aliasing"}, error))
      return fail(error, "invalid private region function");
    VerifyState state;
    state.source_files = &files;
    if (function->getAttrOfType<mlir::DictionaryAttr>("mdsl_admission.source")
            .getAs<mlir::IntegerAttr>("file_id").getInt() != 1)
      return fail(error, "region definition must remain main-file-owned");
    std::set<Id> ids, shapeIds, parameterIds;
    for (unsigned i = 0; i < function.getNumArguments(); ++i) {
      auto attrs = function.getArgAttrDict(i);
      std::int64_t id, parameter;
      auto name = attrs ? attrs.getAs<mlir::StringAttr>("mdsl_admission.name") : mlir::StringAttr{};
      const auto rankAttr = attrs ? attrs.get("mdsl_admission.resource_rank") : mlir::Attribute{};
      if (!attrs || attrs.size() != (rankAttr ? 4u : 3u) || !name || name.getValue().empty() ||
          !i64(attrs.get("mdsl_admission.source_parameter"), parameter) || parameter < 0 ||
          static_cast<std::uint64_t>(parameter) >= function.getNumArguments() ||
          !parameterIds.insert(parameter).second)
        return fail(error, "invalid parameter source binding");
      auto argument = function.getArgument(i);
      if (argument.getType() == mdsl::RegionDescriptorType::get(module.getContext())) {
        std::int64_t rank = 2;
        if (rankAttr && (!typed || !i64(rankAttr, rank) || rank < 0 || rank == 2 || rank > maxDenseRank))
          return fail(error, "invalid resource rank or schema");
        state.resource_ranks[argument] = rank;
        if (!i64(attrs.get("mdsl_admission.resource_id"), id) || id <= 0 ||
            !state.resources.emplace(id, argument).second)
          return fail(error, "invalid resource argument identity");
      } else if (argument.getType().isSignlessInteger(64)) {
        if (rankAttr || !i64(attrs.get("mdsl_admission.shape_id"), id) || id <= 0 || !shapeIds.insert(id).second)
          return fail(error, "invalid shape argument identity");
      } else if (typed && argument.getType().isF32()) {
        if (rankAttr || !i64(attrs.get("mdsl_admission.value_id"), id) || id <= 0 || !ids.insert(id).second)
          return fail(error, "invalid scalar argument identity");
        state.values.insert(argument);
      } else {
        return fail(error, "unsupported argument type");
      }
    }
    std::set<std::string> frontiers{"entry"};
    if (!verifyBlock(function.front(), state, ids, frontiers, false, 0, error))
      return false;
  }
  return true;
}
std::string printModule(mlir::ModuleOp module) {
  std::string text;
  llvm::raw_string_ostream stream(text);
  module.print(stream, mlir::OpPrintingFlags().useLocalScope());
  return text;
}
bool verifyModuleMatchesProgram(const Program &program, mlir::ModuleOp module,
                                std::string &error) {
  if (!verifyModule(module, error))
    return false;
  auto expected = buildModule(program, *module.getContext());
  if (!expected)
    return fail(error, "paired admission record is invalid: " + expected.error);
  if (printModule(*expected.module) != printModule(module))
    return fail(error, "untransformed semantic module does not match admitted source evidence");
  return true;
}
} // namespace matcore::mdslc::closed_region
