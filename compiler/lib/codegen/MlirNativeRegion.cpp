#include "MlirNativeRegion.h"
#include "GeneralTensor.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Verifier.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/Linker/Linker.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <map>
#include <sstream>

namespace matcore::mdslc::codegen {
namespace {
namespace cr = closed_region;
namespace cpu = cpu_candidate;
using Kind = cr::Operation::Kind;
using mlir::Value;
using mlir::Type;
constexpr char entryName[] = "__mdsl_native_control_v1";
constexpr char checkedName[] = "__mdsl_native_checked_apply_v1";
constexpr char gemmName[] = "__mdsl_native_gemm_v1";
constexpr char checkedPairName[] = "__mdsl_native_checked_fused_pair_v1";
constexpr char pairName[] = "__mdsl_native_fused_pair_v1";
constexpr char forwardedName[] = "__mdsl_native_read_forwarded_v1";
constexpr char checkedGemvName[] = "__mdsl_native_checked_gemv_v1";
constexpr char gemvName[] = "__mdsl_native_gemv_v1";

bool scalarOperation(Kind kind) {
  return kind == Kind::Dot || kind == Kind::ScalarMul || kind == Kind::ScalarAdd || kind == Kind::Sum || kind == Kind::Max;
}
// Result transport is independent of calculation. A checked snapshot uses a
// private f32 result slot, never a math outline or an extra candidate.
bool scalarResult(const cr::Operation &op, const cr::RegionValueTypes &types) {
  return op.result && types.at(op.result).kind==cr::ValueKind::Scalar;
}
bool vectorOperation(Kind kind) { return tensor::operation(kind); }
bool valueOperation(Kind kind) {
  return kind == Kind::Read || kind == Kind::Gemm || kind == Kind::Gemv ||
         kind == Kind::ReadScalar || scalarOperation(kind) || vectorOperation(kind);
}
bool contraction(Kind kind) { return kind == Kind::Gemm || kind == Kind::Gemv; }
bool mathematics(Kind kind) { return contraction(kind) || scalarOperation(kind) || vectorOperation(kind); }
using VectorPrimitive = cpu::StrictVectorPrimitiveV1;
llvm::SmallVector<VectorPrimitive> vectorPrimitives(bool rank3, bool matrix, bool dense) {
  llvm::SmallVector<VectorPrimitive> result;
  for (auto kind : cpu::kStrictVectorPrimitivesV1) result.push_back(kind);
  if (rank3 || matrix || dense) for (auto kind : cpu::kStrictRank3PrimitivesV1) result.push_back(kind);
  if (matrix || dense) for (auto kind : cpu::kStrictMatrixPrimitivesV1) result.push_back(kind);
  if (dense) for (auto kind : cpu::kStrictDensePrimitivesV1) result.push_back(kind);
  return result;
}
std::optional<VectorPrimitive> vectorPrimitive(const cr::Operation &op, const cr::RegionValueTypes &types) {
  // The neutral verifier owns type and shape legality. Select a single target
  // recipe from those facts; never infer an overload from a C++ spelling.
  using P = cpu::StrictScalarPrimitiveV1;
  const auto &lhs = types.at(op.lhs);
  if (lhs.kind != cr::ValueKind::Tensor || lhs.element != cr::ElementType::F32)
    return std::nullopt;
  const auto rank = lhs.shape.extents.size();
  const bool reduction = op.kind == Kind::Sum;
  bool scalar = false;
  P arithmetic = P::Add;
  if (!reduction) {
    if (op.kind != Kind::ElementwiseBinary) return std::nullopt;
    if (op.elementwise == cr::ElementwiseKind::Mul) arithmetic = P::Mul;
    else if (op.elementwise != cr::ElementwiseKind::Add) return std::nullopt;
    const auto &rhs = types.at(op.rhs);
    scalar = rhs == cr::ValueType::scalar(cr::ElementType::F32);
    if (!scalar && (rhs.kind != cr::ValueKind::Tensor || rhs.element != cr::ElementType::F32 ||
                    rhs.shape.extents.size() != rank)) return std::nullopt;
  }
  for (std::size_t i = 0; i < cpu::kStrictVectorPrimitiveCountV1; ++i) {
    auto kind = static_cast<VectorPrimitive>(i);
    const auto &recipe = *cpu::strictVectorRecipeV1(kind);
    if (recipe.rank == rank && recipe.reduction == reduction &&
        recipe.arithmetic == arithmetic && recipe.scalar_rhs == scalar) return kind;
  }
  return std::nullopt;
}
std::string vectorChecked(VectorPrimitive p) {
  return std::string("__mdsl_native_checked_") + cpu::strictVectorRecipeV1(p)->bridge + "_v1";
}
std::string vectorBridge(VectorPrimitive p) {
  return std::string("__mdsl_native_") + cpu::strictVectorRecipeV1(p)->bridge + "_v1";
}
cpu::StrictScalarPrimitiveV1 scalarPrimitive(Kind kind) {
  switch (kind) {
  case Kind::Dot: return cpu::StrictScalarPrimitiveV1::Dot;
  case Kind::ScalarMul: return cpu::StrictScalarPrimitiveV1::Mul;
  case Kind::ScalarAdd: return cpu::StrictScalarPrimitiveV1::Add;
  default: llvm_unreachable("verified scalar operation");
  }
}
const char *scalarChecked(Kind kind) {
  switch (kind) {
  case Kind::Dot: return "__mdsl_native_checked_dot_v1";
  case Kind::ScalarMul: return "__mdsl_native_checked_scalar_mul_v1";
  case Kind::ScalarAdd: return "__mdsl_native_checked_scalar_add_v1";
  default: llvm_unreachable("verified scalar operation");
  }
}
const char *scalarBridge(cpu::StrictScalarPrimitiveV1 kind) {
  switch (kind) {
  case cpu::StrictScalarPrimitiveV1::Dot: return "__mdsl_native_dot_v1";
  case cpu::StrictScalarPrimitiveV1::Mul: return "__mdsl_native_scalar_mul_v1";
  case cpu::StrictScalarPrimitiveV1::Add: return "__mdsl_native_scalar_add_v1";
  }
  llvm_unreachable("verified scalar primitive");
}
std::size_t resourceRank(const cr::Region &region, cr::Id id) {
  for (const auto &r : region.resources) if (r.id == id) return r.type.shape.extents.size();
  llvm_unreachable("verified resource");
}
std::string readName(unsigned rank) {
  if(rank==2) return "__mdsl_native_read_v1";
  if(rank==1) return "__mdsl_native_read_vector_v1";
  return "__mdsl_native_read_rank"+std::to_string(rank)+"_v1";
}
bool rankedResource(const cr::Region &region, cr::Id id) {
  for (const auto &r : region.resources) if (r.id == id) return r.type.shape.extents.size() != 2;
  llvm_unreachable("verified resource");
}

// A pointer returned by a checked Read/GEMM denotes an immutable Value only
// on success. It is *not* a tensor data pointer. Its C++ owner is a stack slot
// with out-of-line construction/destruction, never a guessed MLIR record.
constexpr char shims[] = R"cpp(
#include <closed_host_v1.h>
namespace mch = ::matcore::mdslc::runtime::closed_host_v1;
extern "C" {
void *__mdsl_native_read_v1(mch::Session *s, std::uint64_t f, const mch::ResourceView *r,
    std::uint64_t m, std::uint64_t n, mch::Value *out) noexcept {
  return s->read(f, *r, m, n, *out) ? out : nullptr;
}
void *__mdsl_native_gemm_v1(mch::Session *s, std::uint64_t f,
    const mch::Value *a, const mch::Value *b, mch::Value *out) noexcept {
  return s->gemm(f, *a, *b, mch::Numeric::strict_f32, *out) ? out : nullptr;
}
int __mdsl_native_publish_v1(mch::Session *s, std::uint64_t f,
    const mch::Value *v, const mch::ResourceView *r) noexcept {
  return s->publish(f, *v, *r) ? 1 : 0;
}
int __mdsl_native_observe_v1(mch::Session *s, std::uint64_t f, const mch::ResourceView *r) noexcept {
  return s->observe(f, *r) ? 1 : 0;
}
void __mdsl_native_complete_v1(mch::Session *s, std::uint64_t f) noexcept {
  (void)s->complete(f);
}
std::uint64_t __mdsl_native_rows_v1(const mch::Value *v) noexcept { return v->rows(); }
std::uint64_t __mdsl_native_columns_v1(const mch::Value *v) noexcept { return v->columns(); }
std::uint64_t __mdsl_native_extent_v1(const mch::Value *v, std::uint64_t axis) noexcept {
  return v->extent(axis);
}
}
)cpp";

constexpr char rankedShims[] = R"cpp(
extern "C" {
void *__mdsl_native_read_vector_v1(mch::Session *s, std::uint64_t f,
    const mch::RankedResourceView *r, std::uint64_t n, mch::Value *out) noexcept {
  return s->readRanked(f, *r, 1, &n, *out) ? out : nullptr;
}
void *__mdsl_native_gemv_v1(mch::Session *s, std::uint64_t f,
    const mch::Value *a, const mch::Value *x, std::uint64_t orientation, mch::Value *out) noexcept {
  return s->gemv(f, *a, *x, orientation == 0 ? mch::MatrixOrientation::Normal : mch::MatrixOrientation::Transpose,
      mch::Numeric::strict_f32, *out) ? out : nullptr;
}
int __mdsl_native_publish_vector_v1(mch::Session *s, std::uint64_t f,
    const mch::Value *v, const mch::RankedResourceView *r) noexcept {
  return s->publishRanked(f, *v, *r) ? 1 : 0;
}
int __mdsl_native_observe_vector_v1(mch::Session *s, std::uint64_t f,
    const mch::RankedResourceView *r) noexcept { return s->observeRanked(f, *r) ? 1 : 0; }
}
)cpp";

constexpr char scalarShims[] = R"cpp(
extern "C" {
int __mdsl_native_dot_v1(mch::Session *s, std::uint64_t f,
    const mch::Value *x, const mch::Value *y, float *out) noexcept {
  return s->dot(f, *x, *y, mch::Numeric::strict_f32, *out) ? 1 : 0;
}
int __mdsl_native_scalar_mul_v1(mch::Session *s, std::uint64_t f,
    float a, float b, float *out) noexcept {
  return s->scalarMul(f, a, b, mch::Numeric::strict_f32, *out) ? 1 : 0;
}
int __mdsl_native_scalar_add_v1(mch::Session *s, std::uint64_t f,
    float a, float b, float *out) noexcept {
  return s->scalarAdd(f, a, b, mch::Numeric::strict_f32, *out) ? 1 : 0;
}
int __mdsl_native_publish_scalar_v1(mch::Session *s, std::uint64_t f,
    float value, const mch::RankedResourceView *r) noexcept {
  return s->publishScalar(f, value, *r) ? 1 : 0;
}
int __mdsl_native_observe_scalar_v1(mch::Session *s, std::uint64_t f,
    const mch::RankedResourceView *r) noexcept { return s->observeRanked(f, *r) ? 1 : 0; }
}
)cpp";

constexpr char scalarReadShim[] = R"cpp(
extern "C" int __mdsl_native_read_scalar_v1(mch::Session *s, std::uint64_t f,
    const mch::RankedResourceView *r, float *out) noexcept {
  return s->readScalar(f, *r, *out) ? 1 : 0;
}
)cpp";

constexpr char forwardingShim[] = R"cpp(
extern "C" void *__mdsl_native_read_forwarded_v1(mch::Session *s, std::uint64_t f,
    const mch::ResourceView *r, std::uint64_t m, std::uint64_t n,
    const mch::Value *published, mch::Value *out) noexcept {
  return s->readForwarded(f, *r, m, n, *published, *out) ? out : nullptr;
}
)cpp";

std::string vectorShims(bool rank3, bool matrix, bool dense) {
  std::ostringstream out;
  out << "extern \"C\" {\n";
  for (const auto p : vectorPrimitives(rank3,matrix,dense)) {
    const auto &recipe = *cpu::strictVectorRecipeV1(p);
    if (recipe.reduction) continue;
    const bool scalar = recipe.scalar_rhs;
    out << "void *" << vectorBridge(p) << "(mch::Session *s, std::uint64_t f, const mch::Value *a, "
        << (scalar ? "float b" : "const mch::Value *b") << ", mch::Value *out) noexcept { return s->"
        << recipe.method
        << "(f,*a," << (scalar ? "b" : "*b")
        << ",mch::Numeric::strict_f32,*out) ? out : nullptr; }\n";
  }
  for (const auto p : vectorPrimitives(rank3,matrix,dense)) {
    const auto &recipe = *cpu::strictVectorRecipeV1(p);
    if (!recipe.reduction) continue;
    out << "int " << vectorBridge(p)
        << "(mch::Session *s, std::uint64_t f, const mch::Value *a, float *out) noexcept { "
           "return s->" << recipe.method
        << "(f,*a,mch::Numeric::strict_f32,*out) ? 1 : 0; }\n";
  }
  out << "}\n";
  return out.str();
}

constexpr char pairShim[] = R"cpp(
extern "C" void *__mdsl_native_fused_pair_v1(mch::Session *s, std::uint64_t f1, std::uint64_t f2,
    const mch::Value *a, const mch::Value *b, const mch::Value *d, mch::Value *out) noexcept {
  return s->gemmStrictFusedPair(f1, f2, *a, *b, *d, mch::Numeric::strict_f32,
                               mch::Numeric::strict_f32, *out) ? out : nullptr;
}
)cpp";

// (last successful use, materializing producer), one-based source frontiers.
using Retirement = std::pair<std::size_t, std::size_t>;
// One-based source frontiers. These are realization facts, not permissions
// to change the source reads or to assume that any two views are disjoint.
struct LoanPlan {
  std::map<std::size_t, std::size_t> reads; // read -> last realized use
  std::map<std::size_t, unsigned> operands; // x, y, true, false in low bits
  unsigned mask(std::size_t frontier) const {
    auto it = operands.find(frontier);
    return it == operands.end() ? 0U : it->second;
  }
  bool operator==(const LoanPlan &) const = default;
};
std::string loanRead(unsigned rank) {
  return "__mdsl_native_borrow_rank" + std::to_string(rank) + "_v1";
}
std::string loanVariant(llvm::StringRef name, unsigned mask) {
  return mask ? name.str() + "_borrow_" + std::to_string(mask) : name.str();
}

// Opaque MLIR handles cross the private entry as typed stack slots. Delay
// rendering the C++ signature until the actual controlled uses are known.
struct EntryTemplate {
  std::ostringstream proto, setup, args;
  struct Slot {
    cr::Id id;
    std::size_t frontier;
    bool scalar;
  };
  std::vector<Slot> slots;
};

struct RegionGraph {
  LoanPlan loans;
  std::vector<Retirement> retirements;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  cpu::StrictGemmStagesV1 math;
  bool ranked = false;
  bool scalar = false;
  bool vector_math = false;
  bool rank3_math = false;
  bool matrix_math = false;
  bool dense_math = false;
  tensor::Recipes recipes;
  std::string carried, mapped_input;
  bool carry_normal=false, carry_transpose=false, carry_tensor=false;
  cr::RegionValueTypes types;
  std::string declarations, invocation;
};

constexpr char projectionCheck[] = "__mdsl_native_check_broadcast_v1";
constexpr char mapCheck[] = "__mdsl_native_check_map_v1";
constexpr char scalarMapCheck[] = "__mdsl_native_check_scalar_rhs_map_v1";
constexpr char retireName[] = "__mdsl_native_retire_v1";

static_assert(maxMapChainOperations == tensor::maxMapPrefix + 2);

// A run of consecutive virtual producers has exactly one materialized
// consumer. Its first map supplies the full domain. Only the dedicated
// reduction policy crosses a checked broadcast inside a run.
std::uint64_t mapRoot(const TensorFrontiers &sites, std::uint64_t f) {
  while (f > 1 && (sites.fusesMap(f-1) || sites.bridges(f-1))) --f;
  return f;
}

std::uint64_t insideBroadcast(const TensorFrontiers &sites, std::uint64_t first,
                              std::uint64_t terminal) {
  auto it = std::lower_bound(sites.bridged.begin(), sites.bridged.end(), first);
  return it != sites.bridged.end() && *it < terminal ? *it : 0;
}

tensor::Recipe siteRecipe(const cr::Region &region, const cr::RegionValueTypes &types,
                          std::uint64_t frontier, const TensorFrontiers &tensorSites) {
  const auto &op=region.body.at(frontier-1);
  auto dst=tensor::Destination::Fresh;
  if (op.kind==Kind::Iterate) {
    tensor::Recipe recipe{tensor::signature(op,types)};
    if (op.iteration->domain==cr::Iteration::Domain::WholeState) {
      const tensor::abi::TensorSignature sig(recipe.spec);
      if (!sig.contractIterationValid() || tensorSites.unrolled.contains(frontier)) return {0};
      if (llvm::is_contained(tensorSites.sliced,frontier)) {
        recipe.spec=tensor::abi::tensorSpec(tensor::abi::TensorOp::SlicedContractIterate,
                                            sig.rank,sig.rhs_rank,sig.axis,sig.axis2);
        if (!tensor::abi::TensorSignature(recipe.spec).slicedContractIterationValid()) return {0};
      }
      return recipe;
    }
    for (const auto &node : op.iteration->body) {
      auto kind=cr::iterationOperator(node);
      if (!kind) return {0};
      recipe.steps.push_back({*kind,node.lhs,node.rhs});
    }
    if (op.iteration->yield != recipe.steps.size()+2) return {0};
    if (auto selected=tensorSites.unrolled.find(frontier); selected!=tensorSites.unrolled.end()) {
      const auto &count=op.iteration->count;
      if (count.kind!=cr::Dimension::Kind::Literal || count.literal!=selected->second ||
          !selected->second || selected->second>maxUnrolledIterations) return {0};
      recipe.unrolled=selected->second;
    }
    return recipe;
  }
  if (tensorSites.projects(frontier-1))
    return {tensor::projectedSignature(region.body.at(frontier-2),op,types),dst};
  if (tensorSites.fusesMap(frontier-1)) {
    // The last two operations describe the private checked ABI. Distinct
    // prefixes with this same ABI must not share a symbol or an outline.
    const auto first=mapRoot(tensorSites,frontier);
    const auto &root=region.body.at(first-1);
    tensor::Recipe recipe{tensor::fusedMapSignature(root,region.body.at(frontier-2),op,types),dst};
    if (tensorSites.projects(first-1)) {
      const auto &broadcast=region.body.at(first-2);
      recipe.projectedLhs=root.lhs==broadcast.result;
      tensor::abi::TensorSignature projected(
          tensor::projectedSignature(broadcast,root,types,recipe.projectedLhs));
      recipe.spec=projected.projected()
          ? tensor::abi::projectedFusionSpec(recipe.spec,projected.rhs_rank,projected.axis) : 0;
    }
    for (auto f=first; f<frontier; ++f) {
      if (tensorSites.bridges(f)) continue;
      const auto &producer=region.body.at(f-1), &consumer=region.body.at(f);
      if (f+1<frontier)
        recipe.prefix.push_back(tensor::abi::TensorSignature(tensor::signature(producer,types)).op);
      if (tensorSites.bridges(f+1)) {
        tensor::abi::TensorSignature grid(tensor::signature(consumer,types));
        if (!grid.valid() || grid.op!=tensor::abi::TensorOp::Broadcast) return {0};
        recipe.spec=tensor::abi::bridgedFusionSpec(recipe.spec,grid.rank,grid.axis);
        recipe.tail.push_back(tensor::MapInputs::PW);
      } else if (consumer.kind==cr::Operation::Kind::ElementwiseBinary) {
        auto inputs=tensor::mapInputs(root,producer.result,consumer,types);
        if (!inputs) return {0};
        recipe.tail.push_back(*inputs);
      }
    }
    if (llvm::all_of(recipe.tail,[](auto v){return v==tensor::MapInputs::PP;})) recipe.tail.clear();
    return recipe;
  }
  if (tensorSites.consumes(frontier))
    dst = op.lhs==op.rhs ? tensor::Destination::LastSelf : tensor::Destination::LastLhs;
  return {tensor::signature(op,types),dst};
}

void renderEntry(RegionGraph &graph, EntryTemplate &entry) {
  for (const auto &slot : entry.slots) {
    const char *type = slot.scalar ? "float" :
        graph.loans.reads.contains(slot.frontier) ? "mch::ReadLoanV1" : "mch::Value";
    entry.proto << ", " << type << "*";
    entry.setup << "  " << type << " slot_" << slot.id << ";\n";
    entry.args << ", &slot_" << slot.id;
  }
  graph.declarations = entry.proto.str() + ") noexcept;\n" + graph.declarations;
  graph.invocation = "  {\n" + entry.setup.str() + "  " + entry.args.str() +
                     ");\n  }\n  const auto status = session.status();\n";
}

std::string loanReaderShim(unsigned rank) {
  std::ostringstream shim;
  shim << "extern \"C\" void *" << loanRead(rank)
       << "(mch::Session *s, std::uint64_t f, const mch::"
       << (rank == 2 ? "ResourceView" : "RankedResourceView") << " *r";
  for (unsigned i = 0; i != rank; ++i) shim << ",std::uint64_t d" << i;
  shim << ",mch::ReadLoanV1 *out) noexcept {";
  if (rank == 2)
    shim << "return s->borrow(f,*r,d0,d1,*out)";
  else {
    shim << "const std::uint64_t dims[]{";
    for (unsigned i = 0; i != rank; ++i) shim << (i ? ",d" : "d") << i;
    shim << "};return s->borrowRanked(f,*r," << rank << ",dims,*out)";
  }
  shim << " ? out : nullptr;}\n";
  return shim.str();
}

std::string loanGuardShim(llvm::StringRef callee, llvm::StringRef original, unsigned mask) {
  std::ostringstream shim;
  shim << "extern \"C\" int " << callee.str()
       << "(mch::Session *s,std::uint64_t f,std::uint64_t spec,const mch::"
       << (mask & 1 ? "ReadLoanV1" : "Value") << " *x,";
  if (original == scalarMapCheck) {
    if (mask != 1) return {};
    shim << "float) noexcept {return s->checkScalarRhsMapInput(f,spec,mch::TensorInputV1{x}) ? 1 : 0;}\n";
  } else {
    if (original == projectionCheck ? mask != 2 : original != mapCheck || !mask || mask > 3)
      return {};
    shim << "const mch::" << (mask & 2 ? "ReadLoanV1" : "Value") << " *y) noexcept {return s->"
         << (original == projectionCheck ? "checkBroadcastInputs" : "checkMapInputs")
         << "(f,spec,mch::TensorInputV1{x},mch::TensorInputV1{y}) ? 1 : 0;}\n";
  }
  return shim.str();
}

bool buildGraph(mlir::MLIRContext &context, const frontend::AuthenticatedClosedRegionEvidence &e,
                const ClosedHostDerivedPlan &plan, RegionGraph &out, EntryTemplate &signature,
                std::string &error) {
  const auto optimization = plan.optimization();
  const auto &tensorSites = plan.tensorFrontiers();
  const bool generalPlan = isGeneralTensorOptimization(optimization);
  const bool fused = plan.optimization() == ClosedHostOptimization::StrictFusedPair;
  if (!e.entryBinding() || e.program().regions.size() != 1 ||
      (plan.optimization() != ClosedHostOptimization::None &&
       plan.optimization() != ClosedHostOptimization::PublicationReadForwarding &&
       !isSourceMathOptimization(optimization) && !(fused && plan.strictFusedPairs().size() == 1))) {
    error = "MLIR-native v1 requires one named region and a supported source-derived plan";
    return false;
  }
  const auto &region = e.program().regions.front();
  cr::VerifiedProgramTypes facts;
  if (!cr::verifyProgram(e.program(),error,&facts)) return false;
  out.types = std::move(facts.regions.front());
  // A fused map needs a derived two-input recipe even when all its source
  // operations would separately have belonged to an older fixed-rank kit.
  const bool general = !tensorSites.mapped.empty() || tensor::required(region,out.types);
  if (generalPlan && !general) {
    error = "selected optimization requires general tensor math"; return false;
  }
  out.rank3_math = !general && llvm::any_of(region.resources,
      [](const auto &r) { return r.type.shape.extents.size()==3; });
  out.scalar = general || llvm::any_of(region.resources,
      [](const auto &r) {return r.type.shape.extents.size()>3;}) || !region.scalar_parameters.empty() || llvm::any_of(region.resources,
      [](const auto &r) { return r.type == cr::ValueType::tensor(cr::ElementType::F32,0); });
  if (!e.entryBinding()->value_helpers.empty()) {
    error = "MLIR-native v1 does not admit source Value helpers"; return false;
  }
  unsigned products = 0;
  std::uint64_t site=0;
  for (const auto &op : region.body) {
    ++site;
    if (op.kind == Kind::ShapeIf || !op.then_body.empty() || !op.else_body.empty() || !op.helper_calls.empty() ||
        (mathematics(op.kind) && op.numerical_profile != (op.kind==Kind::Exp ?
            cr::NumericalProfile::HostLibmF32 : cr::NumericalProfile::StrictF32))) {
      error = "MLIR-native v1 admits only straight-line strict-f32 mathematical regions"; return false;
    }
    // Neutral semantic validity does not grant a pipeline implementation.
    // A future operation/rank admitted elsewhere must not select an old leaf.
    if (general && tensor::operation(op.kind)) {
      if (!tensorSites.guardOnly(site))
        out.recipes[siteRecipe(region,out.types,site,tensorSites)].push_back(site);
    } else if (vectorOperation(op.kind)) {
      const auto recipe = vectorPrimitive(op,out.types);
      if (!recipe) {
        error = "MLIR-native tensor arithmetic has no qualified typed realization"; return false;
      }
      out.dense_math |= llvm::is_contained(cpu::kStrictDensePrimitivesV1,*recipe);
    }
    products += mathematics(op.kind);
    out.vector_math |= !general && vectorOperation(op.kind);
    out.matrix_math |= !general && vectorOperation(op.kind) && out.types.at(op.lhs).shape.extents.size()==2;
    out.scalar |= scalarResult(op,out.types) || op.kind == Kind::PublishScalar;
    out.ranked |= op.kind == Kind::Gemv;
  }
  out.vector_math |= out.rank3_math;
  out.scalar |= out.vector_math;
  out.ranked |= out.scalar;
  if (!products) { error = "MLIR-native v1 requires at least one supported strict mathematical operation"; return false; }
  if (!out.ranked && llvm::any_of(region.resources, [](const auto &r) {
        return r.type != cr::ValueType::tensor(cr::ElementType::F32, 2);
      })) {
    error = "typed vector descriptors require a source GEMV graph"; return false;
  }
  if (out.ranked && !isSourceMathOptimization(optimization) && plan.optimization() != ClosedHostOptimization::None) {
    error = "ranked native math requires optimization none"; return false;
  }
  // General control follows the complete authenticated source graph. The
  // separately qualified pair rewrite still owns exactly its two source sites;
  // extending ordinary graph cardinality is not general fusion authority.
  if (fused && products != 2) {
    error = "MLIR-native strict-fused-pair requires exactly two strict GEMM sites"; return false;
  }
  out.math = cpu::RegionStrictOutlineV1::seed(context);
  if (!out.math.structured || !out.math.error.empty()) { error = out.math.error; return false; }
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  mlir::OpBuilder b(&context);
  auto loc = b.getUnknownLoc();
  out.module = mlir::ModuleOp::create(loc);
  auto outline = *out.math.structured->getOps<mlir::func::FuncOp>().begin();
  outline->moveBefore(out.module->getBody(), out.module->getBody()->end());
  if (out.ranked) {
    for (auto orientation : {cr::MatrixOrientation::Normal, cr::MatrixOrientation::Transpose}) {
      auto seed = cpu::RegionStrictGemvOutlineV1::seed(context, orientation);
      if (!seed) { error = "failed to seed strict GEMV body"; return false; }
      auto fn = *seed->getOps<mlir::func::FuncOp>().begin();
      fn->moveBefore(out.module->getBody(), out.module->getBody()->end());
    }
  }
  if (out.scalar) {
    for (auto kind : {cpu::StrictScalarPrimitiveV1::Dot,cpu::StrictScalarPrimitiveV1::Mul,cpu::StrictScalarPrimitiveV1::Add}) {
      auto seed = cpu::RegionStrictScalarOutlineV1::seed(context, kind);
      if (!seed) { error = "failed to seed scalar mathematical body"; return false; }
      auto fn = *seed->getOps<mlir::func::FuncOp>().begin();
      fn->moveBefore(out.module->getBody(), out.module->getBody()->end());
    }
  }
  if (general && !tensor::seed(*out.module,out.recipes,error)) return false;
  if (out.vector_math) for (const auto kind : vectorPrimitives(out.rank3_math,out.matrix_math,out.dense_math)) {
    auto seed = cpu::RegionStrictVectorOutlineV1::seed(context, kind);
    if (!seed) { error = "failed to seed vector mathematical body"; return false; }
    auto fn = *seed->getOps<mlir::func::FuncOp>().begin();
    fn->moveBefore(out.module->getBody(), out.module->getBody()->end());
  }
  auto ptr = mlir::LLVM::LLVMPointerType::get(&context);
  auto i64 = b.getI64Type(), i32 = b.getI32Type();
  llvm::SmallVector<Type> argTypes{ptr};
  auto &proto = signature.proto;
  auto &setup = signature.setup;
  auto &args = signature.args;
  proto << shims;
  if (out.ranked) proto << rankedShims;
  if (out.scalar) proto << scalarShims;
  if (llvm::any_of(region.body, [](const auto &op) { return op.kind == Kind::ReadScalar; }))
    proto << scalarReadShim;
  if (out.vector_math) proto << vectorShims(out.rank3_math,out.matrix_math,out.dense_math);
  proto << "extern \"C\" {\n";
  if (!tensorSites.projected.empty())
    proto << "int " << projectionCheck
          << "(mch::Session *s,std::uint64_t f,std::uint64_t spec,const mch::Value *x,"
             "const mch::Value *like) noexcept {return s->checkBroadcast(f,spec,*x,*like)?1:0;}\n";
  if (!tensorSites.mapped.empty())
    proto << "int " << mapCheck
          << "(mch::Session *s,std::uint64_t f,std::uint64_t spec,const mch::Value *x,"
             "const mch::Value *y) noexcept {return s->checkMap(f,spec,*x,*y)?1:0;}\n";
  if (llvm::any_of(tensorSites.mapped,[&](auto frontier){
        return tensor::scalarValue(out.types,region.body.at(frontier-1).rhs);
      }))
    proto << "int " << scalarMapCheck
          << "(mch::Session *s,std::uint64_t f,std::uint64_t spec,const mch::Value *x,"
             "float) noexcept {return s->checkScalarRhsMap(f,spec,*x)?1:0;}\n";
  for (const auto &item : out.recipes) proto << tensor::shim(item.first);
  for (unsigned rank=3;rank<=cr::maxDenseRank;++rank) {
    if (!llvm::any_of(region.resources,[&](const auto &r) {return r.type.shape.extents.size()==rank;})) continue;
    proto << "void *" << readName(rank)
          << "(mch::Session *s,std::uint64_t f,const mch::RankedResourceView *r";
    for (unsigned i=0;i<rank;++i) proto << ",std::uint64_t d" << i;
    proto << ",mch::Value *out) noexcept {const std::uint64_t dims[]{";
    for (unsigned i=0;i<rank;++i) proto << (i ? ",d" : "d") << i;
    proto << "};return s->readRanked(f,*r," << rank << ",dims,*out) ? out : nullptr;}\n";
  }
  proto << "}\n";
  if (!plan.forwardedReads().empty()) proto << forwardingShim;
  if (fused) proto << pairShim;
  proto << "extern \"C\" void " << entryName << "(mch::Session*";
  args << entryName << "(&session";
  using Param = frontend::ClosedRegionParameterBinding;
  const auto &params = e.entryBinding()->parameters;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const auto name = "arg_" + std::to_string(i);
    const bool matrixView = params[i].kind == Param::Kind::TensorView &&
        params[i].type == cr::ValueType::tensor(cr::ElementType::F32, 2);
    if (params[i].kind == Param::Kind::Storage || matrixView) {
      // Both spellings use the existing checked matrix shims. Materialize
      // ResourceView by value; opaque control pointers do not make it layout
      // compatible with RankedResourceView. Do not check extents eagerly.
      argTypes.push_back(ptr);
      proto << ", const mch::ResourceView*";
      setup << "  const mch::ResourceView view_" << i << "{" << name << ".data, "
            << name << (matrixView ? ".extents[0], " : ".rows, ")
            << name << (matrixView ? ".extents[1], " : ".columns, ") << name << ".capacity_elements, "
            << name << ".access};\n";
      args << ", &view_" << i;
    } else if (params[i].kind == Param::Kind::TensorView) {
      const auto rank = params[i].type.shape.extents.size();
      if (rank > cr::maxDenseRank || params[i].type != cr::ValueType::tensor(cr::ElementType::F32,rank)) {
        error = "native typed view requires a qualified dense f32 rank"; return false;
      }
      argTypes.push_back(ptr);
      proto << ", const mch::RankedResourceView*";
      if (rank) {
        setup << "  const std::uint64_t extents_" << i << "[]{";
        for (std::size_t axis=0; axis<rank; ++axis)
          setup << (axis ? "," : "") << name << ".extents[" << axis << "]";
        setup << "};\n";
      }
      setup << "  const mch::RankedResourceView view_" << i << "{" << name << ".data, " << rank << ", "
            << (rank ? "extents_"+std::to_string(i) : "nullptr")
            << ", " << name << ".capacity_elements, " << name << ".access, mch::DType::F32};\n";
      args << ", &view_" << i;
    } else if (params[i].kind == Param::Kind::Scalar) {
      argTypes.push_back(b.getF32Type()); proto << ", float"; args << ", " << name;
    } else {
      argTypes.push_back(i64); proto << ", std::uint64_t"; args << ", " << name;
    }
  }
  std::map<cr::Id, unsigned> slotIndices;
  for (std::size_t i=0;i<region.body.size();++i) {
    const auto &op=region.body[i];
    if (!valueOperation(op.kind) || tensorSites.guardOnly(i+1)) continue;
    slotIndices.emplace(op.result, argTypes.size());
    argTypes.push_back(ptr);
    // The initial checked graph still has C; the derived pair removes its
    // private slot. Only the final control ABI is declared in the C++ shell.
    if (fused && op.result == plan.strictFusedPairs().front().intermediate) continue;
    signature.slots.push_back({op.result, i+1, scalarResult(op,out.types)});
  }
  auto control = mlir::func::FuncOp::create(loc, entryName, b.getFunctionType(argTypes, {}));
  out.module->push_back(control);
  auto *entry = control.addEntryBlock();
  auto *exit = new mlir::Block;
  control.getBody().push_back(exit);
  b.setInsertionPointToStart(exit);
  mlir::func::ReturnOp::create(b, loc);
  b.setInsertionPointToStart(entry);
  auto session = entry->getArgument(0);
  std::map<cr::Id, Value> resources, shapes, values;
  for (const auto &r : region.resources) resources.emplace(r.id, entry->getArgument(1+r.parameter_index));
  for (const auto &s : region.shape_parameters) shapes.emplace(s.id, entry->getArgument(1+s.parameter_index));
  for (const auto &s : region.scalar_parameters) values.emplace(s.id, entry->getArgument(1+s.parameter_index));
  auto call = [&](llvm::StringRef symbol, mlir::ValueRange operands, mlir::TypeRange results) {
    auto fn = out.module->lookupSymbol<mlir::func::FuncOp>(symbol);
    if (!fn) {
      fn = mlir::func::FuncOp::create(loc, symbol,
          b.getFunctionType(operands.getTypes(), results));
      fn.setPrivate(); out.module->push_back(fn);
    }
    return mlir::func::CallOp::create(b, loc, fn, operands);
  };
  auto constant = [&](std::uint64_t v) -> Value {
    return mlir::arith::ConstantOp::create(b, loc, b.getIntegerAttr(i64, llvm::APInt(64,v)));
  };
  auto dimension = [&](const cr::Dimension &d) -> Value {
    switch (d.kind) {
    case cr::Dimension::Kind::Literal: return constant(d.literal);
    case cr::Dimension::Kind::ShapeParameter: return shapes.at(d.reference);
    case cr::Dimension::Kind::ValueRows:
    case cr::Dimension::Kind::ValueColumns:
      return call(d.kind == cr::Dimension::Kind::ValueRows ? "__mdsl_native_rows_v1" :
          "__mdsl_native_columns_v1", {values.at(d.reference)}, {i64}).getResult(0);
    case cr::Dimension::Kind::ValueAxis:
      return call("__mdsl_native_extent_v1", {values.at(d.reference), constant(d.axis)}, {i64}).getResult(0);
    }
    llvm_unreachable("verified dimension");
  };
  std::uint64_t frontier = 0;
  for (const auto &op : region.body) {
    auto at = constant(++frontier);
    Value result;
    switch (op.kind) {
    case Kind::ReadScalar:
      result = call("__mdsl_native_read_scalar_v1",
          {session, at, resources.at(op.resource), entry->getArgument(slotIndices.at(op.result))},
          {i32}).getResult(0);
      break;
    case Kind::Read: {
      llvm::SmallVector<Value> arguments{session, at, resources.at(op.resource)};
      for (const auto &extent : op.read_extents) arguments.push_back(dimension(extent));
      arguments.push_back(entry->getArgument(slotIndices.at(op.result)));
      result = call(readName(resourceRank(region,op.resource)),
                    arguments, {ptr}).getResult(0);
      break;
    }
    case Kind::Gemm: {
      // A real, type-checked symbol use of the tensor body (never an attribute
      // claiming that some other DSO happens to implement the same math).
      auto body = mlir::func::ConstantOp::create(b, loc, outline.getFunctionType(), outline.getName());
      result = call(checkedName, {body, session, at, values.at(op.lhs), values.at(op.rhs),
          entry->getArgument(slotIndices.at(op.result))}, {ptr}).getResult(0);
      break;
    }
    case Kind::Gemv: {
      auto fn = out.module->lookupSymbol<mlir::func::FuncOp>(cpu::strictGemvSymbolV1(op.orientation));
      auto body = mlir::func::ConstantOp::create(b, loc, fn.getFunctionType(), fn.getName());
      result = call(checkedGemvName, {body, session, at, values.at(op.lhs), values.at(op.rhs),
          constant(op.orientation == cr::MatrixOrientation::Normal ? 0 : 1),
          entry->getArgument(slotIndices.at(op.result))}, {ptr}).getResult(0);
      break;
    }
    case Kind::Iterate:
    case Kind::ElementwiseBinary:
    case Kind::ReduceAxis:
    case Kind::Contract:
    case Kind::SelectCmp:
    case Kind::ReshapeLike:
    case Kind::Broadcast:
    case Kind::Exp:
    case Kind::Max:
    case Kind::MaxAxis:
    case Kind::SwapAxes:
    case Kind::Sqrt:
    case Kind::Sum: {
      if (general) {
        // The success edge for the original checks must dominate the
        // consumer. The internal producer has no physical result or slot.
        if (tensorSites.guardOnly(frontier)) {
          bool scalar=tensor::scalarValue(out.types,op.rhs);
          const auto *guard=scalar ? scalarMapCheck : tensorSites.projects(frontier) ? projectionCheck : mapCheck;
          // Subsequent maps use only the previous result and/or x and y.
          // The first successful guard established that all have x's shape.
          // Use x as the shape witness, never as the mathematical result.
          const auto root=mapRoot(tensorSites,frontier);
          const auto &input=region.body.at(root-1);
          // A projected root's broadcast has already checked the smaller
          // axes and proved that its logical shape is exactly like's.
          const bool projected=tensorSites.projects(root-1);
          const auto shape=projected ? region.body.at(root-2).rhs : input.lhs;
          const auto other=root==frontier && !projected ? input.rhs : shape;
          result=call(guard,{session,at,constant(tensor::signature(op,out.types)),
                      values.at(tensorSites.bridges(frontier) ? op.lhs : shape),values.at(scalar ? op.rhs : other)},{i32}).getResult(0);
          break;
        }
        const auto spec=siteRecipe(region,out.types,frontier,tensorSites);
        auto fn=out.module->lookupSymbol<mlir::func::FuncOp>(tensor::name(spec));
        auto body=mlir::func::ConstantOp::create(b,loc,fn.getFunctionType(),fn.getName());
        const auto root=mapRoot(tensorSites,frontier);
        const auto &inputs = region.body.at(root-1);
        const auto *projection=tensorSites.projects(root-1) ? &region.body.at(root-2) : nullptr;
        llvm::SmallVector<Value> operands{body,session,at,values.at(projection ? projection->rhs : inputs.lhs)};
        if (inputs.rhs) operands.push_back(values.at(projection ? projection->lhs : inputs.rhs));
        if (op.kind==Kind::Iterate)
          operands.push_back(dimension(op.iteration->count));
        else if (auto grid=insideBroadcast(tensorSites,root,frontier))
          operands.push_back(values.at(region.body.at(grid-1).lhs));
        if (spec.capturesScalar()) {
          // Pass the original SSA value, not a late load from a resource.
          // Its id is local to each site and never part of a shared kernel key.
          cr::Id parameter=0;
          for (auto f=mapRoot(tensorSites,frontier)+1; f<=frontier; ++f) {
            auto id=region.body.at(f-1).rhs;
            if (!tensor::scalarValue(out.types,id)) continue;
            if (parameter && id!=parameter) { error="distinct scalar map parameters"; return false; }
            parameter=id;
          }
          if (!parameter || !values.contains(parameter)) { error="missing map scalar"; return false; }
          operands.push_back(values.at(parameter));
        }
        if(op.kind==Kind::SelectCmp) {
          operands.push_back(values.at(op.on_true));
          operands.push_back(values.at(op.on_false));
        }
        operands.push_back(entry->getArgument(slotIndices.at(op.result)));
        result=call(tensor::checked(spec),operands,{scalarResult(op,out.types) ? Type(i32) : Type(ptr)}).getResult(0);
        break;
      }
      const auto kind = *vectorPrimitive(op, out.types);
      auto fn = out.module->lookupSymbol<mlir::func::FuncOp>(cpu::strictVectorSymbolV1(kind));
      auto body = mlir::func::ConstantOp::create(b, loc, fn.getFunctionType(), fn.getName());
      llvm::SmallVector<Value> operands{body, session, at, values.at(op.lhs)};
      if (op.kind == Kind::ElementwiseBinary) operands.push_back(values.at(op.rhs));
      operands.push_back(entry->getArgument(slotIndices.at(op.result)));
      result = call(vectorChecked(kind), operands,
                    {op.kind == Kind::Sum ? Type(i32) : Type(ptr)}).getResult(0);
      break;
    }
    case Kind::Dot:
    case Kind::ScalarMul:
    case Kind::ScalarAdd: {
      auto fn = out.module->lookupSymbol<mlir::func::FuncOp>(cpu::strictScalarSymbolV1(scalarPrimitive(op.kind)));
      auto body = mlir::func::ConstantOp::create(b,loc,fn.getFunctionType(),fn.getName());
      result = call(scalarChecked(op.kind), {body,session,at,values.at(op.lhs),values.at(op.rhs),
          entry->getArgument(slotIndices.at(op.result))}, {i32}).getResult(0);
      break;
    }
    case Kind::PublishScalar:
      result = call("__mdsl_native_publish_scalar_v1",{session,at,values.at(op.lhs),resources.at(op.resource)},
          {i32}).getResult(0); break;
    case Kind::Publish:
      result = call(rankedResource(region, op.resource) ? "__mdsl_native_publish_vector_v1" : "__mdsl_native_publish_v1", {session, at, values.at(op.lhs),
          resources.at(op.resource)}, {i32}).getResult(0); break;
    case Kind::Observe:
      result = call(resourceRank(region,op.resource)==0 ? "__mdsl_native_observe_scalar_v1" :
          rankedResource(region, op.resource) ? "__mdsl_native_observe_vector_v1" : "__mdsl_native_observe_v1",
          {session, at, resources.at(op.resource)}, {i32}).getResult(0); break;
    case Kind::ShapeIf: llvm_unreachable("excluded");
    }
    auto *success = new mlir::Block;
    control.getBody().getBlocks().insert(exit->getIterator(), success);
    Value ok;
    if (result.getType() == ptr) {
      auto null = mlir::LLVM::ZeroOp::create(b, loc, ptr);
      ok = mlir::LLVM::ICmpOp::create(b, loc, mlir::LLVM::ICmpPredicate::ne, result, null);
      // The successful edge, not the call/guard attempt, issues the SSA handle.
      values.emplace(op.result, success->addArgument(ptr, loc));
    } else {
      auto zero = mlir::arith::ConstantOp::create(b, loc, b.getI32IntegerAttr(0));
      ok = mlir::arith::CmpIOp::create(b, loc, mlir::arith::CmpIPredicate::ne, result, zero);
    }
    mlir::cf::CondBranchOp::create(b, loc, ok, success,
        result.getType() == ptr ? mlir::ValueRange(result) : mlir::ValueRange{}, exit, mlir::ValueRange{});
    b.setInsertionPointToStart(success);
    // A scalar's mathematical value is not a success sentinel or an owning
    // tensor handle. The adapter writes a private stack slot only on success;
    // this guarded load issues genuine f32 SSA for subsequent operations.
    if (scalarResult(op,out.types))
      values.emplace(op.result, mlir::LLVM::LoadOp::create(b,loc,b.getF32Type(),
          entry->getArgument(slotIndices.at(op.result))).getResult());
  }
  call("__mdsl_native_complete_v1", {session, constant(frontier+1)}, {});
  mlir::func::ReturnOp::create(b, loc);
  if (mlir::failed(mlir::verify(*out.module))) { error = "invalid MLIR-native derived graph"; return false; }
  return true;
}

// Input snapshots can be elided only while the contents cannot change.
// Called on a source-checked, straight-line control graph, both before and
// after rewriting. Neither the order nor the uniqueness of descriptors
// implies anything about the backing ranges.
LoanPlan findLoans(mlir::func::FuncOp control, const cr::Region &region,
                   const cr::RegionValueTypes &types, const TensorFrontiers &sites) {
  LoanPlan plan;
  llvm::SmallVector<mlir::Block *> blocks;
  llvm::DenseMap<mlir::Block *, std::size_t> index;
  std::vector<std::size_t> epoch{0};
  for (auto &block : control.getBody()) {
    index[&block] = blocks.size();
    blocks.push_back(&block);
  }
  for (const auto &op : region.body)
    epoch.push_back(epoch.back() + (op.kind == Kind::Publish || op.kind == Kind::PublishScalar));

  const auto count = region.body.size();
  for (std::size_t p = 1; p <= count; ++p) {
    if (region.body[p-1].kind != Kind::Read) continue;
    auto handle = blocks[p]->getArgument(0);
    if (handle.use_empty()) continue;
    std::size_t last = p;
    llvm::SmallVector<std::pair<std::size_t, unsigned>> uses;
    bool eligible = true;
    for (auto &use : handle.getUses()) {
      auto call = mlir::dyn_cast<mlir::func::CallOp>(use.getOwner());
      if (!call) { eligible = false; break; }
      const std::size_t f = index.lookup(call->getBlock()) + 1;
      if (f <= p || f > count || epoch[f] != epoch[p]) { eligible = false; break; }
      // Both checks and checked math place the tensor arguments at 3.
      // Reject dimension getters, destinations, storage effects, legacy
      // candidates and everything outside these read-only positions.
      const auto &op = region.body[f-1];
      const bool guard = sites.guardOnly(f);
      const auto i = use.getOperandNumber();
      if (!tensor::operation(op.kind) || sites.consumes(f) ||
          i < 3 || i >= 7 || i >= call.getNumOperands() - unsigned(!guard)) {
        eligible = false; break;
      }
      // A loan changes the physical handle for *all* users. Consult
      // the source recipe, not a possibly already specialized callee.
      // A bridged broadcast checks the owned small input against
      // the full lhs shape. The scalar at a scalar guard isn't a tensor.
      const auto bit = 1U << (i - 3);
      const auto allowed = sites.bridges(f) ? 2U : sites.projects(f) ? 0U :
          !guard ? tensor::loanableInputs(siteRecipe(region, types, f, sites)) :
          !tensor::scalarValue(types, op.rhs) ? 3U : sites.bridged.empty() ? 0U : 1U;
      if (!(allowed & bit)) {
        eligible = false; break;
      }
      uses.emplace_back(f, bit);
      last = std::max(last, f);
    }
    if (!eligible) continue;
    plan.reads.emplace(p, last);
    for (auto [frontier, bit] : uses) plan.operands[frontier] |= bit;
  }
  return plan;
}

// Only specialize the read/operand adapters for this physical realization.
// No mathematical function, checked-call operand or CFG edge is replaced.
bool applyLoans(RegionGraph &graph, const cr::Region &region,
                const TensorFrontiers &sites, std::string &error) {
  auto control = graph.module->lookupSymbol<mlir::func::FuncOp>(entryName);
  graph.loans = findLoans(control, region, graph.types, sites);
  if (graph.loans.reads.empty()) {
    error = "--borrow-inputs requires a read-only general tensor input with no intervening publication";
    return false;
  }
  std::map<std::string, mlir::func::FuncOp> original;
  std::size_t f = 0;
  for (auto &block : control.getBody()) {
    ++f;
    const bool read = graph.loans.reads.contains(f);
    const auto mask = graph.loans.mask(f);
    if (!read && !mask) continue;
    const auto &op = region.body[f-1];
    const auto rank = read ? resourceRank(region, op.resource) : 0;
    const bool guard = sites.guardOnly(f);
    const auto spec = read || guard ? tensor::Recipe{} : siteRecipe(region, graph.types, f, sites);
    const std::string from = read ? readName(rank) : !guard ? tensor::checked(spec) :
        sites.projects(f) ? projectionCheck : tensor::scalarValue(graph.types,op.rhs) ? scalarMapCheck : mapCheck;
    const std::string to = read ? loanRead(rank) : loanVariant(from, mask);
    auto target = graph.module->lookupSymbol<mlir::func::FuncOp>(from);
    if (!target || !target.isDeclaration() || (read && (!rank || rank > cr::maxDenseRank))) {
      error = "missing private input adapter"; return false;
    }
    if (!graph.module->lookupSymbol(to)) {
      auto fn = mlir::func::FuncOp::create(target.getLoc(), to, target.getFunctionType());
      fn.setPrivate();
      graph.module->push_back(fn);
      if (read) graph.declarations += loanReaderShim(rank);
      else {
        auto shim = guard ? loanGuardShim(to, from, mask) : tensor::shim(spec, mask);
        if (shim.empty()) { error = "unsupported borrowed tensor operand"; return false; }
        graph.declarations += guard ? shim : "extern \"C\" " + shim;
      }
    }
    original.emplace(from, target);
    for (auto call : block.getOps<mlir::func::CallOp>())
      if (call.getCallee() == from) call.setCallee(to);
  }
  for (auto &[name, fn] : original)
    if (mlir::SymbolTable::symbolKnownUseEmpty(fn, *graph.module)) fn.erase();
  if (mlir::failed(mlir::verify(*graph.module))) {
    error = "invalid borrowed tensor execution graph"; return false;
  }
  return true;
}

// On the checked success chain, block 0 performs the first operation.
// Block p receives a private Value* only if operation p materialized one.
// A checked shim never retains this pointer. A snapshot owns its own bytes;
// a take moves ownership into a different slot. Do not infer any of these
// properties for arbitrary functions, even if they have the same types.
bool retireDeadHandles(RegionGraph &graph, const cr::Region &region,
                       const TensorFrontiers &sites, std::string &error) {
  auto control = graph.module->lookupSymbol<mlir::func::FuncOp>(entryName);
  llvm::SmallVector<mlir::Block *> blocks;
  llvm::DenseMap<mlir::Block *, std::size_t> index;
  for (auto &block : control.getBody()) {
    index[&block] = blocks.size();
    blocks.push_back(&block);
  }
  const auto count = region.body.size();
  for (std::size_t p = 1; p < count; ++p) {
    // Both representations use opaque pointers. Only a Value slot owns a
    // handle the retirement shim may release; a ReadLoanV1 never does.
    if (graph.loans.reads.contains(p) || blocks[p]->getNumArguments() == 0) continue;
    auto handle = blocks[p]->getArgument(0);
    std::size_t last = p;
    // This is the actual issued graph, after operand redirection. Shape
    // getters count, as do both operands of every deferred producer.
    for (auto *user : handle.getUsers()) {
      auto it = index.find(user->getBlock());
      if (it == index.end() || it->second < p || it->second >= count) {
        error = "private tensor handle escapes the success chain"; return false;
      }
      last = std::max(last, it->second + 1);
    }
    if (last == count || (sites.consumes(last) &&
        region.body[last-1].lhs == region.body[p-1].result)) continue;
    graph.retirements.emplace_back(last, p);
  }
  if (graph.retirements.empty()) {
    error = "--retire-temporaries requires a private tensor that dies before the final operation";
    return false;
  }
  llvm::sort(graph.retirements);
  auto loc = control.getLoc();
  mlir::OpBuilder b(control.getContext());
  auto fn = mlir::func::FuncOp::create(loc, retireName,
      b.getFunctionType({mlir::LLVM::LLVMPointerType::get(control.getContext())}, {}));
  fn.setPrivate();
  graph.module->push_back(fn);
  graph.declarations += "extern \"C\" void " + std::string(retireName) +
      "(mch::Value *v) noexcept { *v = mch::Value{}; }\n";
  std::size_t previous = 0;
  for (auto [after, producer] : graph.retirements) {
    if (previous != after) {
      auto *block = blocks[after];
      b.setInsertionPointToStart(block);
      if (mlir::isa<mlir::LLVM::LoadOp>(block->front()))
        b.setInsertionPointAfter(&block->front());
      previous = after;
    }
    mlir::func::CallOp::create(b, loc, fn, mlir::ValueRange{blocks[producer]->getArgument(0)});
  }
  if (mlir::failed(mlir::verify(*graph.module))) {
    error = "invalid private tensor lifetime graph"; return false;
  }
  return true;
}

// Independently check the executable consequences of each admitted operation.
// This walks the SSA/CFG itself, not its printed spelling, plan hash or a list
// of operations saved by the builder. Generic verify() checks dominance/types;
// it does not check these source-specific failure and resource dependencies.
using ReadBindings = llvm::DenseMap<mlir::Operation *, Value>;
bool sourceFrontiers(mlir::ModuleOp module, const cr::Region &region, const cr::RegionValueTypes &types,
                     llvm::ArrayRef<ClosedHostForwardedRead> permissions,
                     std::string &error, ReadBindings *collectForRewrite = nullptr,
                     const ClosedHostStrictFusedPair *pair = nullptr,
                     const TensorFrontiers &tensorSites = {},
                     llvm::ArrayRef<Retirement> retirements = {}, const LoanPlan &loans = {}) {
  const bool general=!tensorSites.mapped.empty() || tensor::required(region,types);
  auto reject = [&](llvm::StringRef reason) {
    error = "MLIR-native source frontier verification failed: " + reason.str();
    return false;
  };
  auto control = module.lookupSymbol<mlir::func::FuncOp>(entryName);
  if (!control || control.isDeclaration() || control.getBody().getBlocks().size() != region.body.size()+2-bool(pair))
    return reject("CFG size/entry");
  auto *entry = &control.front(), *block = entry, *exit = &control.back();
  auto returnOnly = [](mlir::Block &b) {
    return llvm::hasSingleElement(b) && mlir::isa<mlir::func::ReturnOp>(b.back());
  };
  if (!returnOnly(*exit) || exit->getNumArguments() != 0) return reject("sticky failure exit");
  unsigned slot = 1 + region.resources.size() + region.shape_parameters.size() + region.scalar_parameters.size();
  std::size_t valueCount = 0;
  for (std::size_t i=0;i<region.body.size();++i)
    if (valueOperation(region.body[i].kind) && !tensorSites.guardOnly(i+1))
      ++valueCount;
  if (control.getNumArguments() != slot + valueCount - bool(pair) || control.getNumResults() != 0)
    return reject("shell parameter/output-slot ABI");
  std::map<cr::Id, Value> resources, shapes, issued;
  // Every successful Publish replaces this single version, even to a
  // differently named resource: distinct descriptors may overlap. These
  // facts are recovered from the CFG, not read from a callee attribute.
  std::uint64_t latestPublication = 0;
  Value publishedValue, publishedResource;
  mlir::Block *publicationSucceeded = nullptr;
  mlir::DominanceInfo dominance(control);
  for (const auto &r : region.resources) resources.emplace(r.id, entry->getArgument(1+r.parameter_index));
  for (const auto &s : region.shape_parameters) shapes.emplace(s.id, entry->getArgument(1+s.parameter_index));
  for (const auto &s : region.scalar_parameters) {
    auto argument = entry->getArgument(1+s.parameter_index);
    if (!argument.getType().isF32()) return reject("scalar parameter is not f32 SSA");
    issued.emplace(s.id,argument);
  }
  auto literal = [](Value v, std::uint64_t expected, unsigned width = 64) {
    auto c = v.getDefiningOp<mlir::arith::ConstantOp>();
    if (!c) return false;
    auto integer = mlir::dyn_cast<mlir::IntegerAttr>(c.getValue());
    return integer && integer.getType().isInteger(width) && integer.getValue().getZExtValue() == expected;
  };
  auto dimension = [&](Value v, const cr::Dimension &d) {
    if (d.kind == cr::Dimension::Kind::Literal) return literal(v, d.literal);
    if (d.kind == cr::Dimension::Kind::ShapeParameter) return v == shapes.at(d.reference);
    auto getter = v.getDefiningOp<mlir::func::CallOp>();
    if (d.kind == cr::Dimension::Kind::ValueAxis)
      return getter && getter.getNumOperands() == 2 && getter.getOperand(0) == issued.at(d.reference) &&
          getter.getCallee() == "__mdsl_native_extent_v1" && literal(getter.getOperand(1), d.axis);
    return getter && getter.getNumOperands() == 1 && getter.getOperand(0) == issued.at(d.reference) &&
           getter.getCallee() == (d.kind == cr::Dimension::Kind::ValueRows ? "__mdsl_native_rows_v1" :
                                                                          "__mdsl_native_columns_v1");
  };
  std::uint64_t frontier = 0;
  bool consumedPair = false;
  std::optional<mlir::Liveness> liveness;
  llvm::SmallPtrSet<mlir::Operation *, 8> checkedRetirements;
  if (!retirements.empty()) liveness.emplace(control.getOperation());
  // Reconstruct virtual producers in source order, independently of the
  // builder's backward lookup. References here are to immutable Program ops.
  llvm::SmallVector<const cr::Operation *, maxMapChainOperations> pendingMaps;
  const cr::Operation *pendingGrid=nullptr;
  mlir::Operation *incomingScalar = nullptr;
  for (const auto &op : region.body) {
    ++frontier;
    // The compound adapter retires f1's guards first and only issues E on
    // f2 success. There must be no external Value/block/slot for C.
    if (pair && consumedPair && frontier == pair->second_frontier) continue;
    const bool atPair = pair && frontier == pair->first_frontier;
    auto branch = mlir::dyn_cast<mlir::cf::CondBranchOp>(block->getTerminator());
    if (!branch || branch.getFalseDest() != exit || !branch.getFalseDestOperands().empty() ||
        branch.getTrueDest() != block->getNextNode() || branch.getTrueDest() == exit)
      return reject("guard/ordered failure successor");
    mlir::func::CallOp operation;
    unsigned getters = 0;
    for (auto &node : *block)
      if (&node != incomingScalar && !mlir::isa<mlir::func::CallOp, mlir::arith::ConstantOp, mlir::func::ConstantOp,
                     mlir::LLVM::ZeroOp, mlir::LLVM::ICmpOp, mlir::arith::CmpIOp,
                     mlir::cf::CondBranchOp>(node)) return reject("unmodeled effect in checked block");
    for (auto call : block->getOps<mlir::func::CallOp>()) {
      if (checkedRetirements.contains(call.getOperation())) continue;
      if (call.getCallee() == "__mdsl_native_rows_v1" || call.getCallee() == "__mdsl_native_columns_v1" ||
          call.getCallee() == "__mdsl_native_extent_v1") {
        ++getters;
        continue;
      }
      if (operation) return reject("extra checked call within one source frontier");
      operation = call;
    }
    const bool guard = tensorSites.guardOnly(frontier);
    if ((tensorSites.fusesMap(frontier-1) || tensorSites.bridges(frontier-1)) != !pendingMaps.empty())
      return reject("broken map chain");
    if (!pendingMaps.empty()) {
      const auto id=pendingMaps.back()->result;
      if (issued.contains(id)) return reject("a virtual map acquired a handle");
      if (tensorSites.bridges(frontier)) {
        if (pendingGrid || op.kind!=Kind::Broadcast || op.rhs!=id || !guard || issued.contains(op.result))
          return reject("map chain lost its broadcast shape witness");
        pendingGrid=&op;
      } else if (tensorSites.bridges(frontier-1)) {
        if (!pendingGrid || op.kind!=Kind::ElementwiseBinary || op.lhs!=id ||
            op.rhs!=pendingGrid->result || !tensorSites.fusesMap(frontier))
          return reject("broadcast lost its adjacent data consumer");
      } else {
        const bool sum=!guard && (op.kind==Kind::Sum || op.kind==Kind::ReduceAxis) &&
                       op.lhs==id && !op.rhs;
        if ((!sum && !tensor::mapInputs(*pendingMaps.front(),id,op,types)) ||
            tensorSites.projects(frontier))
          return reject("map chain lost its virtual operand");
      }
    }
    const bool returnsScalar = scalarResult(op,types);
    const bool returnsValue = valueOperation(op.kind) && !returnsScalar && !guard;
    const unsigned offset = mathematics(op.kind) && !guard ? 1 : 0;
    if (static_cast<unsigned>(std::distance(block->getOps<mlir::func::ConstantOp>().begin(),
            block->getOps<mlir::func::ConstantOp>().end())) != offset)
      return reject("extra or missing mathematical symbol reference");
    if (!operation || operation.getNumResults() != 1 ||
        (returnsValue ? !mlir::isa<mlir::LLVM::LLVMPointerType>(operation.getResult(0).getType()) :
                        !operation.getResult(0).getType().isInteger(32)) ||
        operation.getNumOperands() < offset+2 ||
        operation.getOperand(offset) != entry->getArgument(0) ||
        !literal(operation.getOperand(offset+1), frontier)) return reject("session/frontier");
    auto args = operation.getOperands().drop_front(offset+2);
    const auto isGetter = [](const cr::Dimension &d) {
      return d.kind == cr::Dimension::Kind::ValueRows || d.kind == cr::Dimension::Kind::ValueColumns ||
             d.kind == cr::Dimension::Kind::ValueAxis;
    };
    const unsigned allowedGetters = op.kind == Kind::Read ? llvm::count_if(op.read_extents, isGetter) : 0;
    if (getters != allowedGetters) return reject("extra or missing checked value dimension");
    for (auto getter : block->getOps<mlir::func::CallOp>()) {
      if (getter.getCallee()!="__mdsl_native_rows_v1" && getter.getCallee()!="__mdsl_native_columns_v1" &&
          getter.getCallee()!="__mdsl_native_extent_v1") continue;
      if (getter.getNumResults()!=1 || !getter.getResult(0).hasOneUse() ||
          *getter.getResult(0).getUsers().begin()!=operation.getOperation())
        return reject("dimension getter is not consumed exactly once by its checked read");
    }
    if (op.kind == Kind::ReadScalar) {
      if (operation.getCallee() != "__mdsl_native_read_scalar_v1" || args.size() != 2 ||
          args[0] != resources.at(op.resource) || resourceRank(region,op.resource) != 0)
        return reject("ordered scalar read identity");
    } else if (op.kind == Kind::Read) {
      const bool selected = !permissions.empty() && permissions.front().read_frontier == frontier;
      const bool rewritten = selected && !collectForRewrite;
      const auto rank = resourceRank(region, op.resource);
      const auto callee = rewritten ? forwardedName :
          loans.reads.contains(frontier) ? loanRead(rank) : readName(rank);
      if (operation.getCallee() != callee || args.size() != op.read_extents.size()+2+unsigned(rewritten) ||
          args[0] != resources.at(op.resource))
        return reject("ordered read identity/dimensions");
      for (std::size_t axis=0; axis<op.read_extents.size(); ++axis)
        if (!dimension(args[axis+1], op.read_extents[axis])) return reject("ordered read extent");
      if (selected) {
        const auto &permission = permissions.front();
        if (!publicationSucceeded || permission.publication_frontier != latestPublication ||
            permission.resource != op.resource || publishedResource != args[0] ||
            issued.find(permission.value) == issued.end() || issued.at(permission.value) != publishedValue ||
            !dominance.dominates(publicationSucceeded, block) || !dominance.dominates(publishedValue, operation))
          return reject("forwarded read lacks its current dominating publication/value");
        if (collectForRewrite)
          collectForRewrite->try_emplace(operation.getOperation(), publishedValue);
        else if (args[3] != publishedValue)
          return reject("forwarded read uses a stale or unissued immutable value");
        permissions = permissions.drop_front();
      }
    } else if (op.kind == Kind::Gemm) {
      auto ref = operation.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      if (atPair) {
        auto readAt = [&](std::uint64_t f, cr::Id id) {
          return f && f < frontier && region.body[f-1].kind == Kind::Read && region.body[f-1].result == id &&
              issued.contains(id) && dominance.dominates(issued.at(id), operation);
        };
        if (frontier >= region.body.size() || pair->second_frontier != frontier+1 ||
            op.lhs != pair->a || op.rhs != pair->b || op.result != pair->intermediate ||
            region.body[frontier].kind != Kind::Gemm || region.body[frontier].lhs != op.result ||
            region.body[frontier].rhs != pair->d || region.body[frontier].result != pair->result ||
            !readAt(pair->a_read_frontier,pair->a) || !readAt(pair->b_read_frontier,pair->b) ||
            !readAt(pair->d_read_frontier,pair->d) || operation.getCallee() != checkedPairName ||
            args.size() != 5 || !literal(args[0],pair->second_frontier) ||
            !ref || !ref->hasOneUse() || ref.getValue() != cpu::kStrictFusedGemmSymbolV1 ||
            args[1] != issued.at(pair->a) || args[2] != issued.at(pair->b) || args[3] != issued.at(pair->d))
          return reject("compound pair source frontiers, checked inputs or mathematical outline");
        consumedPair = true;
      } else if (operation.getCallee() != checkedName || args.size() != 3 || !ref || !ref->hasOneUse() ||
          ref.getValue() != cpu::kStrictGemmSymbolV1 || args[0] != issued.at(op.lhs) || args[1] != issued.at(op.rhs))
        return reject("mathematical operands/outline");
    } else if (op.kind == Kind::Gemv) {
      auto ref = operation.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      if (operation.getCallee() != checkedGemvName || args.size() != 4 || !ref || !ref->hasOneUse() ||
          ref.getValue() != cpu::strictGemvSymbolV1(op.orientation) || args[0] != issued.at(op.lhs) ||
          args[1] != issued.at(op.rhs) || !literal(args[2], op.orientation == cr::MatrixOrientation::Normal ? 0 : 1))
        return reject("GEMV mathematical operands/orientation/outline");
    } else if (guard) {
      auto lhs=op.lhs, rhs=op.rhs;
      if (tensorSites.bridges(frontier)) {
        if (pendingMaps.empty() || pendingGrid!=&op) return reject("missing virtual shape");
        rhs=pendingMaps.front()->lhs;
      } else if (tensorSites.fusesMap(frontier)) {
        if (op.kind!=Kind::ElementwiseBinary || pendingMaps.size()+1 >= maxMapChainOperations)
          return reject("unbounded or non-map guard");
        if (!pendingMaps.empty()) {
          const auto root=frontier-pendingMaps.size()-unsigned(bool(pendingGrid));
          lhs=tensorSites.projects(root-1) ? region.body.at(root-2).rhs : pendingMaps.front()->lhs;
          if (!tensor::scalarValue(types,rhs)) rhs=lhs;
        } else if (tensorSites.projects(frontier-1)) {
          const auto &broadcast=region.body.at(frontier-2);
          if (broadcast.kind!=Kind::Broadcast || issued.contains(broadcast.result) ||
              !((lhs==broadcast.result && rhs==broadcast.rhs) ||
                (rhs==broadcast.result && lhs==broadcast.rhs)))
            return reject("projected chain lost its logical broadcast");
          lhs=rhs=broadcast.rhs;
        }
        pendingMaps.push_back(&op);
      }
      auto *expected=tensor::scalarValue(types,rhs) ? scalarMapCheck :
                     tensorSites.projects(frontier) ? projectionCheck : mapCheck;
      if (operation.getCallee()!=loanVariant(expected, loans.mask(frontier)) ||
          args.size()!=3 ||
          !literal(args[0],tensor::signature(op,types)) ||
          args[1]!=issued.at(lhs) || args[2]!=issued.at(rhs))
        return reject(tensorSites.projects(frontier) ? "broadcast guard signature, source or shape identity"
                                                     : "map guard signature or operand identity");
    } else if (general && tensor::operation(op.kind)) {
      const auto spec=siteRecipe(region,types,frontier,tensorSites);
      auto lhs=op.lhs, rhs=op.rhs;
      cr::Id parameter=0, extra=0;
      if (tensorSites.projects(frontier-1)) {
        const auto &producer=region.body.at(frontier-2);
        if (producer.rhs!=op.lhs || producer.result!=op.rhs || issued.contains(op.rhs))
          return reject("projected map lacks exclusive broadcast source");
        rhs=producer.lhs;
      } else if (!pendingMaps.empty()) {
        // Two chains may have identical ABI fields but distinct arithmetic.
        // Authenticate every earlier opcode against this site's guards.
        auto required=tensor::fusedMapSignature(*pendingMaps.front(),*pendingMaps.back(),op,types);
        const auto root=frontier-pendingMaps.size()-unsigned(bool(pendingGrid));
        const auto logicalLhs=pendingMaps.front()->lhs, logicalRhs=pendingMaps.front()->rhs;
        lhs=logicalLhs;
        rhs=logicalRhs;
        if (pendingGrid) {
          tensor::abi::TensorSignature src(tensor::signature(*pendingGrid,types));
          if (!src.valid() || src.op!=tensor::abi::TensorOp::Broadcast ||
              issued.contains(pendingGrid->result))
            return reject("unverified projection in a reduction");
          required=tensor::abi::bridgedFusionSpec(required,src.rank,src.axis);
          extra=pendingGrid->lhs;
        } else if (tensorSites.projects(root-1)) {
          const auto &broadcast=region.body.at(root-2);
          tensor::abi::TensorSignature src(tensor::signature(broadcast,types));
          if (!src.valid() || src.op!=tensor::abi::TensorOp::Broadcast ||
              issued.contains(broadcast.result) ||
              (spec.projectedLhs ? logicalLhs : logicalRhs)!=broadcast.result ||
              (spec.projectedLhs ? logicalRhs : logicalLhs)!=broadcast.rhs)
            return reject("projected chain lacks checked broadcast source");
          required=tensor::abi::projectedFusionSpec(required,src.rank,src.axis);
          lhs=broadcast.rhs;
          rhs=broadcast.lhs;
        } else if (spec.projectedLhs) return reject("projected left operand without a broadcast");
        if (spec.dst!=tensor::Destination::Fresh || spec.prefix.size()+1!=pendingMaps.size() ||
            !required || spec.spec!=required)
          return reject("map chain recipe or destination");
        for (std::size_t i=0; i<spec.prefix.size(); ++i) {
          tensor::abi::TensorSignature input(tensor::signature(*pendingMaps[i],types));
          if (!input.valid() || input.op!=spec.prefix[i]) return reject("map prefix order");
        }
        // Resolve recipe roles back to actual Program ids independently of
        // the producer-to-role matcher. A reversed sub/div is not equivalent.
        const auto count=spec.prefix.size()+(op.kind==Kind::ElementwiseBinary);
        if (!spec.tail.empty() && spec.tail.size()!=count) return reject("map operand count");
        for (std::size_t i=0; i<count; ++i) {
          auto p=pendingMaps[i]->result;
          const auto &use=i+1<pendingMaps.size() ? *pendingMaps[i+1] : op;
          cr::Id left=p, right=p;
          switch (spec.operands(i)) {
          case tensor::MapInputs::PP: break;
          case tensor::MapInputs::PX: right=logicalLhs; break;
          case tensor::MapInputs::PY: right=logicalRhs; break;
          case tensor::MapInputs::XP: left=logicalLhs; break;
          case tensor::MapInputs::YP: left=logicalRhs; break;
          case tensor::MapInputs::PW:
            if (!pendingGrid || pendingGrid->rhs!=p) return reject("misplaced projected operand");
            right=pendingGrid->result;
            break;
          case tensor::MapInputs::PS:
            if (!tensor::scalarValue(types,use.rhs) || (parameter && use.rhs!=parameter))
              return reject("inconsistent scalar map operand");
            right=parameter=use.rhs;
            break;
          default: return reject("invalid map operand role");
          }
          if (use.lhs!=left || use.rhs!=right) return reject("map operand identity or order");
        }
        pendingMaps.clear();
        pendingGrid=nullptr;
      }
      auto ref=operation.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      if (operation.getCallee()!=loanVariant(tensor::checked(spec), loans.mask(frontier)) || spec.capturesScalar()!=bool(parameter) ||
          args.size()!=(op.kind==Kind::SelectCmp ? 5u : op.kind==Kind::Iterate ? 4u :
                       2u+unsigned(rhs!=0)+unsigned(extra!=0)+unsigned(parameter!=0)) ||
          (op.kind==Kind::Iterate && (!rhs || extra || parameter ||
                                   (loans.mask(frontier) && (loans.mask(frontier)!=1 ||
                                    !tensor::abi::TensorSignature(spec.spec).tensorIterationValid() ||
                                    tensor::loanableInputs(spec)!=1)) ||
                                   !dimension(args[2],op.iteration->count))) ||
          (extra && args[2]!=issued.at(extra)) ||
          (parameter && args[extra ? 3 : 2]!=issued.at(parameter)) ||
          !ref || !ref->hasOneUse() || ref.getValue()!=tensor::name(spec) ||
          args[0]!=issued.at(lhs) || (rhs && args[1]!=issued.at(rhs)) ||
          (op.kind==Kind::SelectCmp &&
           (args[2]!=issued.at(op.on_true) || args[3]!=issued.at(op.on_false))))
        return reject("general tensor signature, axes or operand identity");
      // Independently check the plan against actual SSA uses, including
      // dimension getters. Both operands of a self-map retire together.
      if (spec.dst != tensor::Destination::Fresh)
        for (auto *user : args[0].getUsers())
          if (user != operation.getOperation() &&
              !dominance.properlyDominates(user,operation.getOperation()))
            return reject("tensor still live after consuming map");
    } else if (vectorOperation(op.kind)) {
      const auto kind = vectorPrimitive(op, types);
      if (!kind) return reject("no qualified typed tensor realization");
      const bool sum = op.kind == Kind::Sum;
      auto ref = operation.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      if (operation.getCallee() != vectorChecked(*kind) || args.size() != (sum ? 2u : 3u) ||
          !ref || !ref->hasOneUse() || ref.getValue() != cpu::strictVectorSymbolV1(*kind) ||
          args[0] != issued.at(op.lhs) || (!sum && args[1] != issued.at(op.rhs)))
        return reject("vector mathematical operands, scalar projection or outline");
    } else if (returnsScalar) {
      auto ref = operation.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      if (operation.getCallee() != scalarChecked(op.kind) || args.size()!=3 || !ref || !ref->hasOneUse() ||
          ref.getValue()!=cpu::strictScalarSymbolV1(scalarPrimitive(op.kind)) || args[0]!=issued.at(op.lhs) ||
          args[1]!=issued.at(op.rhs)) return reject("scalar mathematical operands/outline");
    } else if (op.kind == Kind::PublishScalar) {
      if (operation.getCallee()!="__mdsl_native_publish_scalar_v1" || args.size()!=2 ||
          !args[0].getType().isF32() || args[0]!=issued.at(op.lhs) || args[1]!=resources.at(op.resource))
        return reject("scalar publication");
      latestPublication=frontier;
      publishedValue=args[0]; publishedResource=args[1]; publicationSucceeded=branch.getTrueDest();
    } else if (op.kind == Kind::Publish) {
      if (operation.getCallee() != (rankedResource(region,op.resource) ? "__mdsl_native_publish_vector_v1" :
          "__mdsl_native_publish_v1") || args.size() != 2 ||
          args[0] != issued.at(op.lhs) || args[1] != resources.at(op.resource)) return reject("publication");
      latestPublication = frontier;
      publishedValue = args[0];
      publishedResource = args[1];
      publicationSucceeded = branch.getTrueDest();
    } else if (op.kind == Kind::Observe) {
      if (operation.getCallee() != (resourceRank(region,op.resource)==0 ? "__mdsl_native_observe_scalar_v1" :
          rankedResource(region,op.resource) ? "__mdsl_native_observe_vector_v1" :
          "__mdsl_native_observe_v1") || args.size() != 1 ||
          args[0] != resources.at(op.resource)) return reject("observation");
    } else return reject("unsupported source operation");
    incomingScalar = nullptr;
    if (returnsValue) {
      auto condition = branch.getCondition().getDefiningOp<mlir::LLVM::ICmpOp>();
      if (args.back() != entry->getArgument(slot++) || !condition ||
          condition.getPredicate() != mlir::LLVM::ICmpPredicate::ne ||
          condition.getLhs() != operation.getResult(0) || !condition.getRhs().getDefiningOp<mlir::LLVM::ZeroOp>() ||
          branch.getNumTrueOperands() != 1 || branch.getTrueOperand(0) != operation.getResult(0))
        return reject("checked Value success edge/output ownership");
      issued.emplace(atPair ? pair->result : op.result, branch.getTrueDest()->getArgument(0));
    } else {
      auto condition = branch.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
      if (!condition || condition.getPredicate() != mlir::arith::CmpIPredicate::ne ||
          condition.getLhs() != operation.getResult(0) || !literal(condition.getRhs(), 0, 32) ||
          branch.getNumTrueOperands() != 0) return reject("checked effect success edge");
      if (returnsScalar) {
        auto load = mlir::dyn_cast<mlir::LLVM::LoadOp>(branch.getTrueDest()->front());
        if (args.back()!=entry->getArgument(slot++) || !load || load.getAddr()!=args.back() ||
            !load.getResult().getType().isF32() || load.getVolatile_() ||
            load.getOrdering()!=mlir::LLVM::AtomicOrdering::not_atomic ||
            !dominance.dominates(operation,load))
          return reject("scalar is not loaded from its private slot only after checked success");
        // The slot proves only an ordinary f32 load. Added alignment, alias,
        // dereferenceability or invariant facts would change its contract.
        mlir::OpBuilder plainBuilder(load.getContext());
        mlir::OwningOpRef<mlir::LLVM::LoadOp> plain(
            mlir::LLVM::LoadOp::create(plainBuilder, load.getLoc(),
                                     load.getResult().getType(), load.getAddr()));
        if (load.getProperties() != plain->getProperties() ||
            !load->getDiscardableAttrDictionary().empty())
          return reject("scalar success load adds unproven memory properties");
        incomingScalar=load.getOperation();
        issued.emplace(op.result,load.getResult());
      }
    }
    block = branch.getTrueDest();
    auto next = block->begin();
    if (incomingScalar) ++next;
    while (!retirements.empty() && retirements.front().first == frontier) {
      auto producer = retirements.front().second;
      auto id = region.body.at(producer-1).result;
      auto retire = next == block->end() ? mlir::func::CallOp{} : mlir::dyn_cast<mlir::func::CallOp>(*next++);
      if (!retire || retire.getCallee()!=retireName || retire.getNumOperands()!=1 ||
          retire.getNumResults() || loans.reads.contains(producer) ||
          !issued.contains(id) || retire.getOperand(0)!=issued.at(id) ||
          (tensorSites.consumes(frontier) && op.lhs==id) ||
          !liveness->isDeadAfter(issued.at(id), retire.getOperation()))
        return reject("private tensor retirement is missing, misplaced, moved or still live");
      checkedRetirements.insert(retire.getOperation());
      retirements = retirements.drop_front();
    }
  }
  if (!pendingMaps.empty()) return reject("unterminated map chain");
  if (!retirements.empty()) return reject("incomplete private tensor retirements");
  auto calls = block->getOps<mlir::func::CallOp>();
  if (!permissions.empty()) return reject("incomplete planned forwarded reads");
  if (pair && !consumedPair) return reject("missing planned compound pair");
  auto first = block->begin();
  if (incomingScalar) ++first;
  if (block->getOperations().size() != 3+unsigned(incomingScalar!=nullptr) || !llvm::hasSingleElement(calls) ||
      !mlir::isa<mlir::arith::ConstantOp>(*first) ||
      !mlir::isa<mlir::func::ReturnOp>(block->getTerminator()))
    return reject("completion block");
  auto complete = *calls.begin();
  if (complete.getCallee() != "__mdsl_native_complete_v1" || complete.getNumOperands() != 2 ||
      complete.getOperand(0) != entry->getArgument(0) || !literal(complete.getOperand(1), frontier+1))
    return reject("checked completion invocation");
  if (!loans.reads.empty() && findLoans(control, region, types, tensorSites) != loans)
    return reject("borrowed tensor use, destination, or publication epoch");
  return true;
}

class ForwardCheckedRead final : public mlir::OpRewritePattern<mlir::func::CallOp> {
public:
  ForwardCheckedRead(mlir::MLIRContext *context, const ReadBindings &bindings, mlir::func::FuncOp shim)
      : OpRewritePattern(context), bindings_(bindings), shim_(shim) {}
  mlir::LogicalResult matchAndRewrite(mlir::func::CallOp read, mlir::PatternRewriter &rewriter) const override {
    auto selected = bindings_.find(read.getOperation());
    if (selected == bindings_.end() || read.getCallee() != "__mdsl_native_read_v1")
      return mlir::failure();
    // Preserve the original requested extent, descriptor, frontier, out slot
    // and all result uses (including the original success/failure branch).
    // Only the immutable source of the successful read bytes changes.
    llvm::SmallVector<Value> args(read.getOperands().drop_back());
    args.push_back(selected->second);
    args.push_back(read.getOperands().back());
    rewriter.replaceOpWithNewOp<mlir::func::CallOp>(read, shim_, args);
    return mlir::success();
  }
private:
  const ReadBindings &bindings_;
  mlir::func::FuncOp shim_;
};

// Consume the two verified mathematical references at their real source
// applications. Only introduce the private tensor.empty for C; both fills,
// both scalar reduction regions, and their dataflow come from those bodies.
mlir::func::FuncOp composePair(mlir::ModuleOp module, mlir::func::FuncOp first,
                              mlir::func::FuncOp second, std::string &error) {
  mlir::OpBuilder b(module.getContext());
  auto loc = first.getLoc();
  auto type = first.getResultTypes()[0];
  auto fn = mlir::func::FuncOp::create(loc, cpu::kStrictFusedGemmSymbolV1,
      b.getFunctionType({type,type,type,type},{type}));
  module.push_back(fn);
  auto *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  auto zero = b.create<mlir::arith::ConstantIndexOp>(loc, 0);
  auto one = b.create<mlir::arith::ConstantIndexOp>(loc, 1);
  auto floatZero = [](mlir::func::FuncOp f) { return mlir::dyn_cast<mlir::arith::ConstantOp>(f.front().front()); };
  auto z1 = floatZero(first), z2 = floatZero(second);
  if (!z1 || !z2 || z1.getValue() != z2.getValue()) { error = "pair strict initialization differs"; return {}; }
  auto z = b.clone(*z1)->getResult(0);
  auto m = mlir::tensor::DimOp::create(b, loc, entry->getArgument(0), zero);
  auto n = mlir::tensor::DimOp::create(b, loc, entry->getArgument(1), one);
  auto empty = mlir::tensor::EmptyOp::create(b, loc,
      llvm::ArrayRef<std::int64_t>{mlir::ShapedType::kDynamic,mlir::ShapedType::kDynamic}, b.getF32Type(), mlir::ValueRange{m,n});
  auto cloneProduct = [&](mlir::func::FuncOp source, Value lhs, Value rhs, Value dest, bool producer) -> Value {
    auto &block = source.front();
    auto fills = block.getOps<mlir::linalg::FillOp>();
    auto products = block.getOps<mlir::linalg::MatmulOp>();
    auto ret = mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator());
    if (block.getNumArguments() != 3 || !llvm::hasSingleElement(fills) || !llvm::hasSingleElement(products) ||
        !ret || ret.getNumOperands() != 1) return {};
    auto fill = *fills.begin(); auto product = *products.begin();
    if (ret.getOperand(0) != product.getResult(0) || fill.getOperand(0) != floatZero(source).getResult() ||
        fill.getOperand(1) != block.getArgument(2) || product.getOperand(0) != block.getArgument(0) ||
        product.getOperand(1) != block.getArgument(1) || product.getOperand(2) != fill.getResult(0)) return {};
    mlir::IRMapping mapping;
    mapping.map(block.getArgument(0),lhs); mapping.map(block.getArgument(1),rhs);
    mapping.map(block.getArgument(2),dest); mapping.map(floatZero(source).getResult(),z);
    auto *init = b.clone(*fill, mapping);
    if (producer) init->setAttr("matcore.pair.fill", b.getUnitAttr());
    auto *cloned = b.clone(*product, mapping);
    cloned->setAttr(producer ? "matcore.pair.producer" : "matcore.pair.consumer", b.getUnitAttr());
    return cloned->getResult(0);
  };
  auto c = cloneProduct(first, entry->getArgument(0), entry->getArgument(1), empty, true);
  auto e = c ? cloneProduct(second, c, entry->getArgument(2), entry->getArgument(3), false) : Value{};
  if (!e) { error = "pair did not consume original strict fills/recurrences"; return {}; }
  mlir::func::ReturnOp::create(b, loc, mlir::ValueRange{e});
  return fn;
}

bool fuseCheckedSites(RegionGraph &graph, std::string &error) {
  auto module = *graph.module;
  auto control = module.lookupSymbol<mlir::func::FuncOp>(entryName);
  llvm::SmallVector<mlir::func::CallOp> sites;
  control.walk([&](mlir::func::CallOp call) { if (call.getCallee() == checkedName) sites.push_back(call); });
  if (sites.size() != 2) { error = "missing original checked pair sites"; return false; }
  auto first = sites[0], second = sites[1];
  auto aRef = first.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
  auto bRef = second.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
  auto scalar = module.lookupSymbol<mlir::func::FuncOp>(cpu::kStrictGemmSymbolV1);
  auto *f1 = first->getBlock(), *f2 = second->getBlock();
  auto branch = mlir::cast<mlir::cf::CondBranchOp>(f1->getTerminator());
  auto middleSlot = mlir::dyn_cast<mlir::BlockArgument>(first.getOperand(5));
  mlir::DominanceInfo dominance(control);
  if (!aRef || !bRef || !scalar || aRef.getValue() != scalar.getName() || bRef.getValue() != scalar.getName() ||
      aRef.getResult().getType() != scalar.getFunctionType() || bRef.getResult().getType() != scalar.getFunctionType() ||
      !aRef->hasOneUse() || !bRef->hasOneUse() || branch.getTrueDest() != f2 ||
      f2->getSinglePredecessor() != f1 || f2->getNumArguments() != 1 || !f2->getArgument(0).hasOneUse() ||
      second.getOperand(3) != f2->getArgument(0) || !dominance.dominates(second.getOperand(4),first) ||
      !middleSlot || middleSlot.getOwner() != &control.front() || !middleSlot.hasOneUse()) {
    error = "original checked pair is not a private adjacent source-ordered lhs chain"; return false;
  }
  auto paired = composePair(module, module.lookupSymbol<mlir::func::FuncOp>(aRef.getValue()),
                            module.lookupSymbol<mlir::func::FuncOp>(bRef.getValue()), error);
  if (!paired) return false;
  mlir::IRRewriter b(module.getContext());
  b.setInsertionPoint(second);
  auto ref = mlir::func::ConstantOp::create(b, second.getLoc(), paired.getFunctionType(), paired.getName());
  llvm::SmallVector<Value> args{ref, first.getOperand(1), first.getOperand(2), second.getOperand(2),
      first.getOperand(3),first.getOperand(4),second.getOperand(4),second.getOperand(5)};
  auto checked = mlir::func::FuncOp::create(second.getLoc(), checkedPairName,
      b.getFunctionType(mlir::ValueRange(args).getTypes(), second.getResultTypes()));
  checked.setPrivate(); module.push_back(checked);
  b.replaceOpWithNewOp<mlir::func::CallOp>(second, checked, args);
  b.eraseOp(bRef);
  auto ok = branch.getCondition().getDefiningOp<mlir::LLVM::ICmpOp>();
  auto null = ok.getRhs().getDefiningOp<mlir::LLVM::ZeroOp>();
  b.eraseOp(branch); b.eraseOp(ok); b.eraseOp(null);
  b.eraseOp(first); b.eraseOp(aRef);
  f2->eraseArgument(0);
  b.mergeBlocks(f2, f1); // Retain E's original checked success/failure branch.
  if (mlir::failed(control.eraseArgument(middleSlot.getArgNumber()))) { error = "cannot retire private C slot"; return false; }
  module.lookupSymbol<mlir::func::FuncOp>(checkedName).erase(); scalar.erase();
  return true;
}

bool deriveExecutionGraph(mlir::MLIRContext &context, const frontend::AuthenticatedClosedRegionEvidence &e,
                          const ClosedHostDerivedPlan &plan, RegionGraph &graph, std::string &error,
                          TensorLifetime mode, MappedSumOrder order) {
  EntryTemplate entry;
  if (!buildGraph(context, e, plan, graph, entry, error)) return false;
  ReadBindings bindings;
  const auto &region = e.program().regions.front();
  const bool iterative = llvm::any_of(region.body, [](const auto &op) { return op.kind==Kind::Iterate; });
  if (iterative && llvm::any_of(region.body, [&](const auto &op) {
        if (op.kind!=Kind::Iterate) return false;
        if (plan.optimization()==ClosedHostOptimization::CarryReductions ||
            plan.optimization()==ClosedHostOptimization::SliceIterate ||
            plan.optimization()==ClosedHostOptimization::StreamColumns)
          return mode!=TensorLifetime::Standard || order!=MappedSumOrder::Default ||
                 !op.iteration || op.iteration->domain!=cr::Iteration::Domain::WholeState;
        return !tensor::scalarValue(graph.types,op.rhs) &&
               (mode!=TensorLifetime::Standard || order!=MappedSumOrder::Default ||
                plan.optimization()!=ClosedHostOptimization::None);
      })) {
    error = "iterate with a tensor invariant requires owned inputs and an eligible schedule";
    return false;
  }
  if (iterative && (mode != TensorLifetime::Standard || order != MappedSumOrder::Default)) {
    // A dense lift reads its seed only within one checked call. On
    // success it always returns an owner, even for a borrowed seed and
    // zero trips. Do not infer ownership transfer, or combine policies.
    const bool retireLift = mode==TensorLifetime::Retire && plan.optimization()==ClosedHostOptimization::None;
    const bool borrowSeed = mode==TensorLifetime::Borrow &&
        (plan.optimization()==ClosedHostOptimization::None || isCoordinateSchedule(plan.optimization()));
    const bool dense = llvm::any_of(region.body, [&](const auto &op) {
      return op.kind==Kind::Iterate && !scalarResult(op, graph.types);
    });
    if (order!=MappedSumOrder::Default || !dense || (!retireLift && !borrowSeed)) {
      error = "iterate does not admit this lifetime or traversal; use a dense lift with either "
              "borrowed seeds or default-schedule retirement";
      return false;
    }
  }
  const auto &permissions = plan.forwardedReads();
  if (!sourceFrontiers(*graph.module, region, graph.types, permissions, error, &bindings, nullptr,
                       plan.tensorFrontiers())) return false;
  const bool stream = plan.optimization() == ClosedHostOptimization::StreamColumns;
  const bool slice = plan.optimization() == ClosedHostOptimization::SliceIterate;
  if (stream || slice || plan.optimization() == ClosedHostOptimization::VectorizeIterate) {
    // Bodies may be shared by multiple sites. Require exactly the source
    // sites in the plan, not just a recipe with a suitable signature.
    std::vector<std::uint64_t> sites;
    for (const auto &[recipe, users] : graph.recipes) {
      const tensor::abi::TensorSignature sig(recipe.spec);
      if (stream ? tensor::streamEligible(recipe) :
          slice ? sig.slicedContractIterationValid() : sig.tensorIterationValid())
        sites.insert(sites.end(),users.begin(),users.end());
    }
    llvm::sort(sites);
    const auto &planned = plan.tensorFrontiers();
    if (sites.empty() || sites != (stream ? planned.streamed : slice ? planned.sliced : planned.vectorized)) {
      error = stream ? "stream-columns contraction site mismatch" : slice ? "slice-iterate right-edge site mismatch" : "vectorize-iterate dense site mismatch";
      return false;
    }
  }
  if (order != MappedSumOrder::Default) {
    if (order != MappedSumOrder::Input || !fusesTensorMap(plan.optimization())) {
      error = "--mapped-sum-input-order requires fuse-map-sum, fuse-map-chain or fuse-broadcast-reduction";
      return false;
    }
    // Tensor recipes are deduplicated by body, not site. Bind actual
    // consumers and keep the original producer guards at their frontiers.
    std::vector<std::uint64_t> sites;
    for (const auto &[recipe, users] : graph.recipes)
      if (tensor::inputOrderEligible(recipe)) sites.insert(sites.end(),users.begin(),users.end());
    llvm::sort(sites);
    if (sites.empty() || std::adjacent_find(sites.begin(),sites.end()) != sites.end()) {
      error = "--mapped-sum-input-order requires a fused sum over a non-final axis";
      return false;
    }
    for (auto site : sites) {
      if (!graph.mapped_input.empty()) graph.mapped_input+=',';
      graph.mapped_input+=std::to_string(site);
    }
  }
  if (plan.optimization() == ClosedHostOptimization::CarryReductions) {
    // Choose only source-consumed bodies, not every member of a linked kit.
    // deriveExecutionGraph also runs in paired proposal verification.
    std::uint64_t site=0;
    for (const auto &op : region.body) {
      ++site;
      if (op.kind == Kind::Gemv) {
        graph.carry_normal |= op.orientation == cr::MatrixOrientation::Normal;
        graph.carry_transpose |= op.orientation == cr::MatrixOrientation::Transpose;
      } else if (!graph.recipes.empty() && tensor::operation(op.kind) &&
                 tensor::carryEligible(siteRecipe(region,graph.types,site,plan.tensorFrontiers()))) {
        graph.carry_tensor=true;
      } else continue;
      if (!graph.carried.empty()) graph.carried+=',';
      graph.carried+=std::to_string(site);
    }
    if (mode != TensorLifetime::Standard || graph.carried.empty()) {
      error = "carry-reductions requires GEMV or eligible general tensor reductions without retirement";
      return false;
    }
  }
  // First settle every read on the original checked graph. Releasing
  // owned handles cannot turn an ineligible reader into a loan.
  if (borrowsInputs(mode)) {
    if (graph.recipes.empty() || !bindings.empty() || !permissions.empty() ||
        !supportsReadLoans(plan.optimization())) {
      error = "--borrow-inputs requires general math with none, fuse-map-sum, fuse-map-chain, fuse-broadcast-reduction, unroll-iterate or vectorize-iterate"; return false;
    }
    if (!applyLoans(graph, region, plan.tensorFrontiers(), error) ||
        !sourceFrontiers(*graph.module, region, graph.types, {}, error, nullptr, nullptr,
                         plan.tensorFrontiers(), {}, graph.loans)) return false;
    if (iterative && !llvm::any_of(graph.loans.operands, [&](const auto &item) {
          return item.second == 1 && region.body.at(item.first-1).kind == Kind::Iterate;
        })) {
      error = "--borrow-inputs requires an eligible dense seed in an iterative program";
      return false;
    }
  }
  renderEntry(graph, entry);
  if (retiresTemporaries(mode)) {
    if (graph.recipes.empty() || !bindings.empty() || !permissions.empty() ||
        (plan.optimization() != ClosedHostOptimization::None &&
         !isGeneralTensorOptimization(plan.optimization()))) {
      error = "--retire-temporaries requires MLIR-native general tensor math"; return false;
    }
    return retireDeadHandles(graph, region, plan.tensorFrontiers(), error) &&
           sourceFrontiers(*graph.module, region, graph.types, {}, error, nullptr, nullptr,
                           plan.tensorFrontiers(), graph.retirements, graph.loans);
  }
  if (borrowsInputs(mode)) return true;
  if (!validLifetime(mode)) { error = "unknown tensor lifetime"; return false; }
  if (plan.optimization() == ClosedHostOptimization::StrictFusedPair) {
    if (!fuseCheckedSites(graph, error)) return false;
    if (mlir::failed(mlir::verify(*graph.module))) { error = "invalid fused execution graph"; return false; }
    return sourceFrontiers(*graph.module, region, graph.types, {}, error, nullptr, &plan.strictFusedPairs().front());
  }
  if (bindings.empty()) return true;
  mlir::OpBuilder b(&context);
  auto nativeRead = graph.module->lookupSymbol<mlir::func::FuncOp>("__mdsl_native_read_v1");
  auto types = llvm::to_vector(nativeRead.getArgumentTypes());
  types.insert(types.end()-1, mlir::LLVM::LLVMPointerType::get(&context));
  auto shim = mlir::func::FuncOp::create(nativeRead.getLoc(), forwardedName,
                                        b.getFunctionType(types, nativeRead.getResultTypes()));
  shim.setPrivate(); graph.module->push_back(shim);
  mlir::RewritePatternSet patterns(&context);
  patterns.add<ForwardCheckedRead>(&context, bindings, shim);
  mlir::FrozenRewritePatternSet frozen(std::move(patterns));
  // Walk only the control definition; the math body is neither visited nor
  // optimized. No generic folding, dead-effect deletion or fixpoint iteration.
  mlir::walkAndApplyPatterns(graph.module->lookupSymbol<mlir::func::FuncOp>(entryName), frozen);
  if (mlir::failed(mlir::verify(*graph.module))) { error = "invalid forwarded execution graph"; return false; }
  return sourceFrontiers(*graph.module, region, graph.types, permissions, error);
}
} // namespace

MlirNativeRegion::MlirNativeRegion(frontend::AuthenticatedClosedRegionEvidence e)
    : evidence_(std::move(e)) {}

std::shared_ptr<const MlirNativeRegion> MlirNativeRegion::issue(
    const frontend::AuthenticatedClosedRegionEvidence &evidence, ClosedHostOptimization optimization,
    bool sanitized, std::string &error, cpu::StrictGemmScheduleV1 schedule,
    gemm_pattern::OutputTilePatternV1 tiles, ClosedCpuPolicy policy, TensorLifetime mode, MappedSumOrder order) {
  error.clear();
#if !defined(__linux__) || !defined(__x86_64__)
  error = "MLIR-native v1 requires native Linux x64"; return {};
#endif
  const bool avx2 = policy == ClosedCpuPolicy::GeneratedStrictAvx2;
  if (avx2 && (schedule != cpu::StrictGemmScheduleV1::RowContiguousMKN ||
      tiles.tile_m || tiles.tile_n || optimization != ClosedHostOptimization::None)) {
    error = "MLIR-native forced AVX2 requires its untiled row-contiguous schedule and optimization none"; return {};
  }
  if (!avx2 && policy != ClosedCpuPolicy::GeneratedStrict) {
    error = "unsupported MLIR-native strict candidate"; return {};
  }
  if (!avx2 && schedule != cpu::StrictGemmScheduleV1::ScalarMNK &&
      schedule != cpu::StrictGemmScheduleV1::OutputTiledMKN &&
      schedule != cpu::StrictGemmScheduleV1::OutputTiledPeelNMKN) {
    error = "MLIR-native strict outline requires a supported baseline schedule"; return {};
  }
  const bool fused = optimization == ClosedHostOptimization::StrictFusedPair;
  if (fused && (schedule != cpu::StrictGemmScheduleV1::ScalarMNK || tiles.tile_m || tiles.tile_n)) {
    error = "MLIR-native strict-fused-pair cannot combine with a single-GEMM schedule request"; return {};
  }
  auto plan = deriveClosedHostPlan(evidence, optimization, mode);
  if (!plan) { error = plan.error; return {}; }
  mlir::MLIRContext context;
  RegionGraph graph;
  if (!deriveExecutionGraph(context, evidence, *plan.plan, graph, error, mode, order)) return {};
  const auto sourceProducts = static_cast<std::size_t>(llvm::count_if(evidence.program().regions.front().body,
      [](const auto &op) { return op.kind == Kind::Gemm; }));
  if ((sourceProducts != 2 || graph.ranked || evidence.hasMatrixViewParameter()) &&
      (policy != ClosedCpuPolicy::GeneratedStrict ||
      schedule != cpu::StrictGemmScheduleV1::ScalarMNK || tiles.tile_m || tiles.tile_n ||
      (optimization != ClosedHostOptimization::None && !isSourceMathOptimization(optimization)))) {
    error = "expanded native graph requires baseline scalar generated-strict and optimization none"; return {};
  }
  auto result = std::shared_ptr<MlirNativeRegion>(new MlirNativeRegion(evidence));
  result->optimization_ = optimization;
  result->sanitized_ = sanitized;
  result->policy_ = policy;
  result->scalar_math_ = graph.scalar;
  result->vector_math_ = graph.vector_math;
  result->rank3_math_ = graph.rank3_math;
  result->matrix_math_ = graph.matrix_math;
  result->dense_math_ = graph.dense_math;
  result->plan_ = plan.plan->identity();
  result->carried_reductions_ = graph.carried;
  result->mapped_input_sites_ = graph.mapped_input;
  for (auto [after, producer] : graph.retirements) {
    if (!result->retired_handles_.empty()) result->retired_handles_ += ',';
    result->retired_handles_ += std::to_string(after) + ":" + std::to_string(producer);
  }
  for (auto [read, last] : graph.loans.reads) {
    if (!result->borrowed_reads_.empty()) result->borrowed_reads_ += ',';
    result->borrowed_reads_ += std::to_string(read) + ":" + std::to_string(last);
  }
  result->structured_ = cr::printModule(*graph.module);
  result->declarations_ = std::move(graph.declarations);
  result->invocation_ = std::move(graph.invocation);

  const auto *checked = fused ? checkedPairName : checkedName;
  auto body = graph.module->lookupSymbol<mlir::func::FuncOp>(fused ? cpu::kStrictFusedGemmSymbolV1 : cpu::kStrictGemmSymbolV1);
  auto apply = graph.module->lookupSymbol<mlir::func::FuncOp>(checked);
  llvm::SmallVector<mlir::func::CallOp> sites;
  graph.module->walk([&](mlir::func::CallOp op) { if (op.getCallee() == checked) sites.push_back(op); });
  if (sites.size() != (fused ? 1U : sourceProducts) || !body ||
      (!sites.empty() && (!apply || !apply.isDeclaration())) || (sites.empty() && apply)) {
    error = "MLIR-native checked strict applications/outline missing"; return {};
  }
  mlir::OpBuilder b(&context);
  mlir::func::FuncOp bridge;
  if (apply) {
    llvm::SmallVector<Type> abiTypes(apply.getArgumentTypes().drop_front());
    bridge = mlir::func::FuncOp::create(apply.getLoc(), fused ? pairName : gemmName,
        b.getFunctionType(abiTypes, apply.getResultTypes()));
    bridge.setPrivate(); graph.module->push_back(bridge);
  }
  for (auto site : sites) {
    auto ref = site.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
    if (!ref || !ref->hasOneUse() || ref.getValue() != body.getName() ||
        ref.getResult().getType() != body.getFunctionType()) {
      error = "checked GEMM did not consume the compiler-issued structured body"; return {};
    }
    b.setInsertionPoint(site);
    auto lowered = mlir::func::CallOp::create(b, site.getLoc(), bridge, site.getOperands().drop_front());
    site->replaceAllUsesWith(lowered.getResults());
    site.erase(); ref.erase();
  }
  if (apply) apply.erase();
  // Move, not rebuild: this exact reachable function becomes the checked
  // leaf in the source-private DSO selected by the authenticated driver.
  body->moveBefore(graph.math.structured->getBody(), graph.math.structured->getBody()->end());
  if (fused) {
#if defined(__linux__) && defined(__x86_64__)
    result->fused_leaf_ = cpu::RegionStrictFusedOutlineV1::lower(context, std::move(graph.math.structured), sanitized);
    if (!result->fused_leaf_) { error = result->fused_leaf_.error; return {}; }
#else
    error = "MLIR-native strict-fused-pair requires native Linux x64"; return {};
#endif
  } else {
    result->leaf_ = cpu::RegionStrictOutlineV1::lower(context, std::move(graph.math), sanitized, schedule, tiles,
        avx2 ? cpu::StrictCpuIsaV1::AVX2 : cpu::StrictCpuIsaV1::Baseline);
    if (!result->leaf_) { error = result->leaf_.error; return {}; }
  }
  if (graph.ranked) {
    auto gemvApply = graph.module->lookupSymbol<mlir::func::FuncOp>(checkedGemvName);
    llvm::SmallVector<mlir::func::CallOp> gemvSites;
    graph.module->walk([&](mlir::func::CallOp op) { if (op.getCallee() == checkedGemvName) gemvSites.push_back(op); });
    const auto expectedSites = llvm::count_if(evidence.program().regions.front().body,
        [](const auto &op) { return op.kind == Kind::Gemv; });
    if (gemvSites.size() != static_cast<std::size_t>(expectedSites) ||
        (!gemvSites.empty() && (!gemvApply || !gemvApply.isDeclaration())) || (gemvSites.empty() && gemvApply)) {
      error = "source GEMV applications missing"; return {};
    }
    mlir::func::FuncOp gemvBridge;
    if (gemvApply) {
      gemvBridge = mlir::func::FuncOp::create(gemvApply.getLoc(), gemvName,
          b.getFunctionType(gemvApply.getArgumentTypes().drop_front(), gemvApply.getResultTypes()));
      gemvBridge.setPrivate(); graph.module->push_back(gemvBridge);
    }
    for (auto site : gemvSites) {
      auto ref = site.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
      auto fn = ref ? graph.module->lookupSymbol<mlir::func::FuncOp>(ref.getValue()) : mlir::func::FuncOp{};
      if (!ref || !ref->hasOneUse() || !fn || ref.getResult().getType() != fn.getFunctionType() ||
          (fn.getName() != cpu::strictGemvSymbolV1(cr::MatrixOrientation::Normal) &&
           fn.getName() != cpu::strictGemvSymbolV1(cr::MatrixOrientation::Transpose))) {
        error = "GEMV did not consume its typed compiler-issued body"; return {};
      }
      b.setInsertionPoint(site);
      auto lowered = mlir::func::CallOp::create(b, site.getLoc(), gemvBridge, site.getOperands().drop_front());
      site->replaceAllUsesWith(lowered.getResults()); site.erase(); ref.erase();
    }
    if (gemvApply) gemvApply.erase();
    for (auto orientation : {cr::MatrixOrientation::Normal, cr::MatrixOrientation::Transpose}) {
      auto fn = graph.module->lookupSymbol<mlir::func::FuncOp>(cpu::strictGemvSymbolV1(orientation));
      if (!fn || !mlir::SymbolTable::symbolKnownUseEmpty(fn, *graph.module)) {
        error = "unconsumed GEMV mathematical references"; return {};
      }
      mlir::OwningOpRef<mlir::ModuleOp> transported = mlir::ModuleOp::create(fn.getLoc());
      fn->moveBefore(transported->getBody(), transported->getBody()->end());
      auto &artifact = orientation == cr::MatrixOrientation::Normal ? result->gemv_normal_ : result->gemv_transpose_;
      const bool carry = orientation == cr::MatrixOrientation::Normal ? graph.carry_normal : graph.carry_transpose;
      artifact = cpu::RegionStrictGemvOutlineV1::lower(context, std::move(transported), orientation, sanitized, carry);
      if (!artifact) { error = artifact.error; return {}; }
    }
    // Strip only the checked application's body reference. The exact function
    // it names is moved into the issuer, never recreated from an op label.
    auto takeOutline = [&](llvm::StringRef symbol, llvm::StringRef checkedSymbol,
                           llvm::StringRef bridgeSymbol, std::size_t expected,
                           llvm::ArrayRef<std::uint64_t> frontiers = {})
        -> mlir::OwningOpRef<mlir::ModuleOp> {
      auto fn = graph.module->lookupSymbol<mlir::func::FuncOp>(symbol);
      // A single outline may be called with different storage bindings.
      // Specialize only the checked-to-private C++ bridge, not the math.
      std::map<unsigned, mlir::func::FuncOp> declarations;
      if (frontiers.empty()) declarations.try_emplace(0);
      for (auto f : frontiers) declarations.try_emplace(graph.loans.mask(f));
      llvm::SmallVector<std::pair<mlir::func::CallOp, unsigned>> mathSites;
      for (auto &[mask, decl] : declarations) {
        decl = graph.module->lookupSymbol<mlir::func::FuncOp>(loanVariant(checkedSymbol, mask));
        if (expected ? (!decl || !decl.isDeclaration()) : bool(decl)) {
          error="source mathematical declaration mismatch"; return {};
        }
      }
      graph.module->walk([&](mlir::func::CallOp call) {
        for (auto &[mask, decl] : declarations)
          if (decl && call.getCallee() == decl.getName()) mathSites.emplace_back(call, mask);
      });
      if (!fn || mathSites.size()!=expected ||
          (!frontiers.empty() && frontiers.size()!=mathSites.size())) {
        error="source mathematical applications missing"; return {};
      }
      std::map<unsigned, mlir::func::FuncOp> bridges;
      for (auto [index,item] : llvm::enumerate(mathSites)) {
        auto [site, mask] = item;
        if (!frontiers.empty()) {
          const auto f = frontiers[index];
          auto c=site.getOperand(2).getDefiningOp<mlir::arith::ConstantIntOp>();
          if (!c || !f || (index && f <= frontiers[index-1]) ||
              c.value()!=static_cast<int64_t>(f) || graph.loans.mask(f)!=mask) {
            error="source tensor application frontier mismatch"; return {};
          }
        }
        auto ref = site.getOperand(0).getDefiningOp<mlir::func::ConstantOp>();
        if (!ref || !ref->hasOneUse() || ref.getValue()!=fn.getName() || ref.getResult().getType()!=fn.getFunctionType()) {
          error="mathematical application did not consume its source-issued body"; return {};
        }
        auto &shim = bridges[mask];
        if (!shim) {
          auto checked = declarations.at(mask);
          shim = mlir::func::FuncOp::create(checked.getLoc(),loanVariant(bridgeSymbol,mask),
              b.getFunctionType(checked.getArgumentTypes().drop_front(),checked.getResultTypes()));
          shim.setPrivate(); graph.module->push_back(shim);
        }
        b.setInsertionPoint(site);
        auto lowered=mlir::func::CallOp::create(b,site.getLoc(),shim,site.getOperands().drop_front());
        site->replaceAllUsesWith(lowered.getResults()); site.erase(); ref.erase();
      }
      for (auto &[mask, decl] : declarations)
        if (decl) decl.erase();
      if (!mlir::SymbolTable::symbolKnownUseEmpty(fn,*graph.module)) {
        error="unconsumed mathematical reference"; return {};
      }
      mlir::OwningOpRef<mlir::ModuleOp> transported=mlir::ModuleOp::create(fn.getLoc());
      fn->moveBefore(transported->getBody(),transported->getBody()->end());
      return transported;
    };
    const auto &region = evidence.program().regions.front();
    if (graph.scalar) for (auto sourceKind : {Kind::Dot,Kind::ScalarMul,Kind::ScalarAdd}) {
      const auto kind = scalarPrimitive(sourceKind);
      const auto expected = llvm::count_if(region.body, [&](const auto &op) { return op.kind==sourceKind; });
      auto transported = takeOutline(cpu::strictScalarSymbolV1(kind), scalarChecked(sourceKind),
          scalarBridge(kind), expected);
      if (!transported) return {};
      auto &artifact=result->scalar_leaves_.at(static_cast<std::size_t>(kind));
      artifact=cpu::RegionStrictScalarOutlineV1::lower(context,std::move(transported),kind,sanitized);
      if (!artifact) { error=artifact.error; return {}; }
    }
    if (graph.vector_math) {
      for (const auto kind : vectorPrimitives(graph.rank3_math,graph.matrix_math,graph.dense_math)) {
        const auto expected = llvm::count_if(region.body, [&](const auto &op) {
          return vectorOperation(op.kind) && vectorPrimitive(op,graph.types)==kind;
        });
        auto transported = takeOutline(cpu::strictVectorSymbolV1(kind), vectorChecked(kind),
            vectorBridge(kind), expected);
        if (!transported) return {};
        auto &artifact = result->vector_leaves_.at(static_cast<std::size_t>(kind));
        artifact = cpu::RegionStrictVectorOutlineV1::lower(context,std::move(transported),kind,sanitized);
        if (!artifact) { error=artifact.error; return {}; }
      }
    }
    if (!graph.recipes.empty()) {
      mlir::OwningOpRef<mlir::ModuleOp> kernels=mlir::ModuleOp::create(graph.module->getLoc());
      for(const auto &[spec,frontiers]:graph.recipes) {
        auto transported=takeOutline(tensor::name(spec),tensor::checked(spec),
                                     tensor::bridge(spec),frontiers.size(),frontiers);
        if(!transported) return {};
        auto fn=*transported->getOps<mlir::func::FuncOp>().begin();
        fn->moveBefore(kernels->getBody(),kernels->getBody()->end());
      }
      using Schedule = tensor::OutlineSchedule;
      const auto traversal = optimization == ClosedHostOptimization::StreamColumns ? Schedule::StreamColumns :
          optimization == ClosedHostOptimization::SliceIterate ? Schedule::SliceIterate :
          optimization == ClosedHostOptimization::VectorizeIterate ?
          Schedule::VectorizeIterate : graph.carry_tensor ? Schedule::Carry :
          graph.mapped_input.empty() ? Schedule::Default : Schedule::Input;
      result->general_leaf_=tensor::lower(*kernels,graph.recipes,sanitized,traversal);
      if(!result->general_leaf_) {error=result->general_leaf_.error; return {};}
    }
    // The source-private adapter imports the compiler-owned primitive slots.
    // LLVM links their independently issued modules; it does not read a
    // submitted executable module. Actual source uses were checked above.
    llvm::LLVMContext leafContext;
    llvm::SMDiagnostic diagnostic;
    auto combined = llvm::parseAssemblyString(result->leaf_.llvm_ir, diagnostic, leafContext);
    if (!combined) { error = "invalid internally issued GEMM LLVM"; return {}; }
    std::vector<const cpu::GemmArtifactV1 *> companions{&result->gemv_normal_,&result->gemv_transpose_};
    if (graph.scalar) for (const auto &artifact : result->scalar_leaves_) companions.push_back(&artifact);
    if (graph.vector_math) for (const auto kind : vectorPrimitives(graph.rank3_math,graph.matrix_math,graph.dense_math))
      companions.push_back(&result->vectorLeaf(kind));
    if(result->general_leaf_) companions.push_back(&result->general_leaf_);
    for (const auto *artifact : companions) {
      auto part = llvm::parseAssemblyString(artifact->llvm_ir, diagnostic, leafContext);
      if (!part || part->getTargetTriple() != combined->getTargetTriple() ||
          part->getDataLayout() != combined->getDataLayout() || llvm::Linker::linkModules(*combined, std::move(part))) {
        error = "incompatible internally issued ranked math modules"; return {};
      }
    }
    if (llvm::verifyModule(*combined)) { error = "invalid linked ranked math"; return {}; }
    { llvm::raw_string_ostream out(result->math_llvm_); combined->print(out, nullptr); }
    result->math_manifests_ = result->leaf_.manifest + "\n" + result->gemv_normal_.manifest + "\n" + result->gemv_transpose_.manifest;
    if(result->general_leaf_) result->math_manifests_ += "\n"+result->general_leaf_.manifest;
    if (graph.scalar) for (const auto &artifact : result->scalar_leaves_) result->math_manifests_ += "\n"+artifact.manifest;
    if (graph.vector_math) for (const auto kind : vectorPrimitives(graph.rank3_math,graph.matrix_math,graph.dense_math))
      result->math_manifests_ += "\n"+result->vectorLeaf(kind).manifest;
  }
  (*graph.module)->setAttr("llvm.target_triple", b.getStringAttr(cpu::kCpuTargetV1));
  mlir::PassManager pm(&context);
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm.run(*graph.module))) { error = "MLIR-native control LLVM lowering failed"; return {}; }
  mlir::registerBuiltinDialectTranslation(context);
  mlir::registerLLVMDialectTranslation(context);
  llvm::LLVMContext llvmContext;
  auto llvm = mlir::translateModuleToLLVMIR(*graph.module, llvmContext);
  if (!llvm || llvm::verifyModule(*llvm)) { error = "invalid MLIR-native translated control LLVM"; return {}; }
  { llvm::raw_string_ostream out(result->llvm_); llvm->print(out, nullptr); }
  // Unit-N tiling and peeling can produce identical code. A scheduled
  // derivation therefore binds the issuer's exact recipe/parameters as well
  // as the moved body; leave the original scalar domain unchanged.
  const auto domain = result->general_leaf_ ? "mdsl-native-general-tensor-v1:" + result->math_manifests_ + ":" :
      graph.dense_math ? "mdsl-native-dense-math-v1:" + result->math_manifests_ + ":" :
      graph.matrix_math ? "mdsl-native-matrix-math-v1:" + result->math_manifests_ + ":" :
      graph.rank3_math ? "mdsl-native-rank3-math-v1:" + result->math_manifests_ + ":" :
      graph.vector_math ? "mdsl-native-vector-math-v1:" + result->math_manifests_ + ":" :
      graph.scalar ? "mdsl-native-scalar-math-v1:" + result->math_manifests_ + ":" :
      graph.ranked ? "mdsl-native-ranked-math-v1:" + result->math_manifests_ + ":" :
      fused ? "mdsl-native-strict-fused-pair-v1:" + result->fused_leaf_.manifest + ":" :
      avx2 ? "mdsl-native-generated-strict-avx2-v1:" + result->leaf_.manifest + ":" :
      schedule == cpu::StrictGemmScheduleV1::ScalarMNK ? std::string("mdsl-native-scalar-v1:") :
      "mdsl-native-output-schedule-v1:" + result->leaf_.manifest + ":";
  std::string lifetime;
  if (borrowsInputs(mode)) lifetime += "borrow-inputs-v1:" + result->borrowed_reads_ + ":";
  if (retiresTemporaries(mode)) lifetime += "retire-temporaries-v1:" + result->retired_handles_ + ":";
  const auto carried = graph.carried.empty() ? "" : "carry-reductions-v1:" + graph.carried + ":";
  const auto mapped = graph.mapped_input.empty() ? "" : "mapped-sum-input-order-v1:" + graph.mapped_input + ":";
  const auto binding = domain + lifetime + carried + mapped + result->plan_ + ":" + evidence.entryBinding()->signature_sha256
      + ":" + result->structured_ + ":" + result->llvm_ + ":" + (graph.ranked ? result->math_llvm_ :
          fused ? result->fused_leaf_.llvm_ir : result->leaf_.llvm_ir);
  result->identity_ = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(binding)), true);
  return result;
}

bool MlirNativeRegion::matches(const frontend::AuthenticatedClosedRegionEvidence &e,
    ClosedHostOptimization optimization, bool sanitized, std::string &error, ClosedCpuPolicy policy,
    MappedSumOrder order) const {
  error.clear();
  auto plan = deriveClosedHostPlan(e, optimization, tensorLifetime());
  if (!plan) { error = plan.error; return false; }
  if (&evidence_.program() != &e.program() || plan_ != plan.plan->identity() ||
      optimization_ != optimization || sanitized_ != sanitized || policy_ != policy ||
      order != (mapped_input_sites_.empty() ? MappedSumOrder::Default : MappedSumOrder::Input)) {
    error = "MLIR-native issuance differs from authenticated source/plan/controls"; return false;
  }
  return true;
}

bool verifyMlirNativeRegionProposal(const frontend::AuthenticatedClosedRegionEvidence &e,
    ClosedHostOptimization optimization, const std::string &proposal, std::string &error, TensorLifetime mode,
    MappedSumOrder order) {
  error.clear();
  auto plan = deriveClosedHostPlan(e, optimization, mode);
  if (!plan) { error = plan.error; return false; }
  mlir::MLIRContext context;
  RegionGraph expected;
  if (!deriveExecutionGraph(context, e, *plan.plan, expected, error, mode, order)) return false;
  auto supplied = mlir::parseSourceString<mlir::ModuleOp>(proposal, &context);
  if (!supplied || mlir::failed(mlir::verify(*supplied))) {
    error = "invalid MLIR-native proposal"; return false;
  }
  const auto &pairs = plan.plan->strictFusedPairs();
  if (!sourceFrontiers(*supplied, e.program().regions.front(), expected.types, plan.plan->forwardedReads(), error,
                       nullptr, pairs.empty() ? nullptr : &pairs.front(), plan.plan->tensorFrontiers(),
                       expected.retirements, expected.loans)) return false;
  if (cr::printModule(*supplied) != cr::printModule(*expected.module)) {
    error = "proposal differs from source-bound checked operations, branches, operands or strict payload";
    return false;
  }
  return true;
}
} // namespace matcore::mdslc::codegen
