#include "MlirNativeRegion.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SHA256.h"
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
constexpr char forwardedName[] = "__mdsl_native_read_forwarded_v1";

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
}
)cpp";

constexpr char forwardingShim[] = R"cpp(
extern "C" void *__mdsl_native_read_forwarded_v1(mch::Session *s, std::uint64_t f,
    const mch::ResourceView *r, std::uint64_t m, std::uint64_t n,
    const mch::Value *published, mch::Value *out) noexcept {
  return s->readForwarded(f, *r, m, n, *published, *out) ? out : nullptr;
}
)cpp";

struct RegionGraph {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  cpu::StrictGemmStagesV1 math;
  std::string declarations, invocation;
};

bool buildGraph(mlir::MLIRContext &context, const frontend::AuthenticatedClosedRegionEvidence &e,
                const ClosedHostDerivedPlan &plan, RegionGraph &out, std::string &error) {
  if (!e.entryBinding() || e.program().regions.size() != 1 ||
      (plan.optimization() != ClosedHostOptimization::None &&
       plan.optimization() != ClosedHostOptimization::PublicationReadForwarding)) {
    error = "MLIR-native v1 requires one named region and optimization none or publication-read-forwarding";
    return false;
  }
  const auto &region = e.program().regions.front();
  if (!e.entryBinding()->value_helpers.empty()) {
    error = "MLIR-native v1 does not admit source Value helpers"; return false;
  }
  unsigned products = 0;
  for (const auto &op : region.body) {
    if (op.kind == Kind::ShapeIf || !op.then_body.empty() || !op.else_body.empty() || !op.helper_calls.empty() ||
        (op.kind == Kind::Gemm && op.numerical_profile != cr::NumericalProfile::StrictF32)) {
      error = "MLIR-native v1 admits only straight-line strict-f32 two-GEMM regions"; return false;
    }
    products += op.kind == Kind::Gemm;
  }
  if (products != 2) { error = "MLIR-native v1 requires exactly two strict GEMM sites"; return false; }
  out.math = cpu::RegionStrictOutlineV1::seed(context);
  if (!out.math.structured || !out.math.error.empty()) { error = out.math.error; return false; }
  context.getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context.getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  mlir::OpBuilder b(&context);
  auto loc = b.getUnknownLoc();
  out.module = mlir::ModuleOp::create(loc);
  auto outline = *out.math.structured->getOps<mlir::func::FuncOp>().begin();
  outline->moveBefore(out.module->getBody(), out.module->getBody()->end());
  auto ptr = mlir::LLVM::LLVMPointerType::get(&context);
  auto i64 = b.getI64Type(), i32 = b.getI32Type();
  llvm::SmallVector<Type> argTypes{ptr};
  std::ostringstream proto, setup, args;
  proto << shims;
  if (!plan.forwardedReads().empty()) proto << forwardingShim;
  proto << "extern \"C\" void " << entryName << "(mch::Session*";
  args << entryName << "(&session";
  using Param = frontend::ClosedRegionParameterBinding;
  const auto &params = e.entryBinding()->parameters;
  for (std::size_t i = 0; i < params.size(); ++i) {
    const auto name = "arg_" + std::to_string(i);
    if (params[i].kind == Param::Kind::Storage) {
      argTypes.push_back(ptr);
      proto << ", const mch::ResourceView*";
      setup << "  const mch::ResourceView view_" << i << "{" << name << ".data, " << name
            << ".rows, " << name << ".columns, " << name << ".capacity_elements, "
            << name << ".access};\n";
      args << ", &view_" << i;
    } else {
      argTypes.push_back(i64); proto << ", std::uint64_t"; args << ", " << name;
    }
  }
  std::map<cr::Id, unsigned> slotIndices;
  for (const auto &op : region.body) if (op.kind == Kind::Read || op.kind == Kind::Gemm) {
    slotIndices.emplace(op.result, argTypes.size());
    argTypes.push_back(ptr); proto << ", mch::Value*";
    setup << "  mch::Value slot_" << op.result << ";\n";
    args << ", &slot_" << op.result;
  }
  out.declarations = proto.str() + ") noexcept;\n";
  out.invocation = "  {\n" + setup.str() + "  " + args.str() + ");\n  }\n  const auto status = session.status();\n";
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
    }
    llvm_unreachable("verified dimension");
  };
  std::uint64_t frontier = 0;
  for (const auto &op : region.body) {
    auto at = constant(++frontier);
    Value result;
    switch (op.kind) {
    case Kind::Read: {
      auto m = dimension(op.rows);
      auto n = dimension(op.columns);
      result = call("__mdsl_native_read_v1", {session, at, resources.at(op.resource), m, n,
          entry->getArgument(slotIndices.at(op.result))}, {ptr}).getResult(0);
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
    case Kind::Publish:
      result = call("__mdsl_native_publish_v1", {session, at, values.at(op.lhs),
          resources.at(op.resource)}, {i32}).getResult(0); break;
    case Kind::Observe:
      result = call("__mdsl_native_observe_v1", {session, at, resources.at(op.resource)}, {i32}).getResult(0); break;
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
  }
  call("__mdsl_native_complete_v1", {session, constant(frontier+1)}, {});
  mlir::func::ReturnOp::create(b, loc);
  if (mlir::failed(mlir::verify(*out.module))) { error = "invalid MLIR-native derived graph"; return false; }
  return true;
}

// Independently check the executable consequences of each admitted operation.
// This walks the SSA/CFG itself, not its printed spelling, plan hash or a list
// of operations saved by the builder. Generic verify() checks dominance/types;
// it does not check these source-specific failure and resource dependencies.
using ReadBindings = llvm::DenseMap<mlir::Operation *, Value>;
bool sourceFrontiers(mlir::ModuleOp module, const cr::Region &region,
                     llvm::ArrayRef<ClosedHostForwardedRead> permissions,
                     std::string &error, ReadBindings *collectForRewrite = nullptr) {
  auto reject = [&](llvm::StringRef reason) {
    error = "MLIR-native source frontier verification failed: " + reason.str();
    return false;
  };
  auto control = module.lookupSymbol<mlir::func::FuncOp>(entryName);
  if (!control || control.isDeclaration() || control.getBody().getBlocks().size() != region.body.size()+2)
    return reject("CFG size/entry");
  auto *entry = &control.front(), *block = entry, *exit = &control.back();
  auto returnOnly = [](mlir::Block &b) {
    return llvm::hasSingleElement(b) && mlir::isa<mlir::func::ReturnOp>(b.back());
  };
  if (!returnOnly(*exit) || exit->getNumArguments() != 0) return reject("sticky failure exit");
  unsigned slot = 1 + region.resources.size() + region.shape_parameters.size();
  const auto valueCount = llvm::count_if(region.body, [](const cr::Operation &op) {
    return op.kind == Kind::Read || op.kind == Kind::Gemm;
  });
  if (control.getNumArguments() != slot + valueCount || control.getNumResults() != 0)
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
    return getter && getter.getNumOperands() == 1 && getter.getOperand(0) == issued.at(d.reference) &&
           getter.getCallee() == (d.kind == cr::Dimension::Kind::ValueRows ? "__mdsl_native_rows_v1" :
                                                                          "__mdsl_native_columns_v1");
  };
  std::uint64_t frontier = 0;
  for (const auto &op : region.body) {
    ++frontier;
    auto branch = mlir::dyn_cast<mlir::cf::CondBranchOp>(block->getTerminator());
    if (!branch || branch.getFalseDest() != exit || !branch.getFalseDestOperands().empty() ||
        branch.getTrueDest() != block->getNextNode() || branch.getTrueDest() == exit)
      return reject("guard/ordered failure successor");
    mlir::func::CallOp operation;
    unsigned getters = 0;
    for (auto &node : *block)
      if (!mlir::isa<mlir::func::CallOp, mlir::arith::ConstantOp, mlir::func::ConstantOp,
                     mlir::LLVM::ZeroOp, mlir::LLVM::ICmpOp, mlir::arith::CmpIOp,
                     mlir::cf::CondBranchOp>(node)) return reject("unmodeled effect in checked block");
    for (auto call : block->getOps<mlir::func::CallOp>()) {
      if (call.getCallee() == "__mdsl_native_rows_v1" || call.getCallee() == "__mdsl_native_columns_v1") {
        ++getters;
        continue;
      }
      if (operation) return reject("extra checked call within one source frontier");
      operation = call;
    }
    const bool returnsValue = op.kind == Kind::Read || op.kind == Kind::Gemm;
    const unsigned offset = op.kind == Kind::Gemm ? 1 : 0;
    if (!operation || operation.getNumResults() != 1 ||
        (returnsValue ? !mlir::isa<mlir::LLVM::LLVMPointerType>(operation.getResult(0).getType()) :
                        !operation.getResult(0).getType().isInteger(32)) ||
        operation.getNumOperands() < offset+2 ||
        operation.getOperand(offset) != entry->getArgument(0) ||
        !literal(operation.getOperand(offset+1), frontier)) return reject("session/frontier");
    auto args = operation.getOperands().drop_front(offset+2);
    const auto isGetter = [](const cr::Dimension &d) {
      return d.kind == cr::Dimension::Kind::ValueRows || d.kind == cr::Dimension::Kind::ValueColumns;
    };
    const unsigned allowedGetters = op.kind == Kind::Read ? isGetter(op.rows)+isGetter(op.columns) : 0;
    if (getters != allowedGetters) return reject("extra or missing checked value dimension");
    if (op.kind == Kind::Read) {
      const bool selected = !permissions.empty() && permissions.front().read_frontier == frontier;
      const bool rewritten = selected && !collectForRewrite;
      if (operation.getCallee() != (rewritten ? forwardedName : "__mdsl_native_read_v1") ||
          args.size() != (rewritten ? 5U : 4U) ||
          args[0] != resources.at(op.resource) || !dimension(args[1], op.rows) || !dimension(args[2], op.columns))
        return reject("ordered read identity/dimensions");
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
      if (operation.getCallee() != checkedName || args.size() != 3 || !ref || !ref->hasOneUse() ||
          ref.getValue() != cpu::kStrictGemmSymbolV1 || args[0] != issued.at(op.lhs) || args[1] != issued.at(op.rhs))
        return reject("mathematical operands/outline");
    } else if (op.kind == Kind::Publish) {
      if (operation.getCallee() != "__mdsl_native_publish_v1" || args.size() != 2 ||
          args[0] != issued.at(op.lhs) || args[1] != resources.at(op.resource)) return reject("publication");
      latestPublication = frontier;
      publishedValue = args[0];
      publishedResource = args[1];
      publicationSucceeded = branch.getTrueDest();
    } else if (op.kind == Kind::Observe) {
      if (operation.getCallee() != "__mdsl_native_observe_v1" || args.size() != 1 ||
          args[0] != resources.at(op.resource)) return reject("observation");
    } else return reject("unsupported source operation");
    if (returnsValue) {
      auto condition = branch.getCondition().getDefiningOp<mlir::LLVM::ICmpOp>();
      if (args.back() != entry->getArgument(slot++) || !condition ||
          condition.getPredicate() != mlir::LLVM::ICmpPredicate::ne ||
          condition.getLhs() != operation.getResult(0) || !condition.getRhs().getDefiningOp<mlir::LLVM::ZeroOp>() ||
          branch.getNumTrueOperands() != 1 || branch.getTrueOperand(0) != operation.getResult(0))
        return reject("checked Value success edge/output ownership");
      issued.emplace(op.result, branch.getTrueDest()->getArgument(0));
    } else {
      auto condition = branch.getCondition().getDefiningOp<mlir::arith::CmpIOp>();
      if (!condition || condition.getPredicate() != mlir::arith::CmpIPredicate::ne ||
          condition.getLhs() != operation.getResult(0) || !literal(condition.getRhs(), 0, 32) ||
          branch.getNumTrueOperands() != 0) return reject("checked effect success edge");
    }
    block = branch.getTrueDest();
  }
  auto calls = block->getOps<mlir::func::CallOp>();
  if (!permissions.empty()) return reject("incomplete planned forwarded reads");
  if (block->getOperations().size() != 3 || !llvm::hasSingleElement(calls) ||
      !mlir::isa<mlir::arith::ConstantOp>(block->front()) ||
      !mlir::isa<mlir::func::ReturnOp>(block->getTerminator()))
    return reject("completion block");
  auto complete = *calls.begin();
  if (complete.getCallee() != "__mdsl_native_complete_v1" || complete.getNumOperands() != 2 ||
      complete.getOperand(0) != entry->getArgument(0) || !literal(complete.getOperand(1), frontier+1))
    return reject("checked completion invocation");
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

bool deriveExecutionGraph(mlir::MLIRContext &context, const frontend::AuthenticatedClosedRegionEvidence &e,
                          const ClosedHostDerivedPlan &plan, RegionGraph &graph, std::string &error) {
  if (!buildGraph(context, e, plan, graph, error)) return false;
  ReadBindings bindings;
  const auto &region = e.program().regions.front();
  const auto &permissions = plan.forwardedReads();
  if (!sourceFrontiers(*graph.module, region, permissions, error, &bindings)) return false;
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
  return sourceFrontiers(*graph.module, region, permissions, error);
}
} // namespace

MlirNativeRegion::MlirNativeRegion(frontend::AuthenticatedClosedRegionEvidence e)
    : evidence_(std::move(e)) {}

std::shared_ptr<const MlirNativeRegion> MlirNativeRegion::issue(
    const frontend::AuthenticatedClosedRegionEvidence &evidence, ClosedHostOptimization optimization,
    bool sanitized, std::string &error, cpu::StrictGemmScheduleV1 schedule,
    gemm_pattern::OutputTilePatternV1 tiles) {
  error.clear();
#if !defined(__linux__) || !defined(__x86_64__)
  error = "MLIR-native v1 requires native Linux x64"; return {};
#endif
  if (schedule != cpu::StrictGemmScheduleV1::ScalarMNK &&
      schedule != cpu::StrictGemmScheduleV1::OutputTiledMKN &&
      schedule != cpu::StrictGemmScheduleV1::OutputTiledPeelNMKN) {
    error = "MLIR-native strict outline requires a supported baseline schedule"; return {};
  }
  auto plan = deriveClosedHostPlan(evidence, optimization);
  if (!plan) { error = plan.error; return {}; }
  mlir::MLIRContext context;
  RegionGraph graph;
  if (!deriveExecutionGraph(context, evidence, *plan.plan, graph, error)) return {};
  auto result = std::shared_ptr<MlirNativeRegion>(new MlirNativeRegion(evidence));
  result->optimization_ = optimization;
  result->sanitized_ = sanitized;
  result->plan_ = plan.plan->identity();
  result->structured_ = cr::printModule(*graph.module);
  result->declarations_ = std::move(graph.declarations);
  result->invocation_ = std::move(graph.invocation);

  auto body = graph.module->lookupSymbol<mlir::func::FuncOp>(cpu::kStrictGemmSymbolV1);
  auto apply = graph.module->lookupSymbol<mlir::func::FuncOp>(checkedName);
  llvm::SmallVector<mlir::func::CallOp> sites;
  graph.module->walk([&](mlir::func::CallOp op) { if (op.getCallee() == checkedName) sites.push_back(op); });
  if (sites.size() != 2 || !body || !apply || !apply.isDeclaration()) {
    error = "MLIR-native checked strict applications/outline missing"; return {};
  }
  mlir::OpBuilder b(&context);
  llvm::SmallVector<Type> abiTypes(apply.getArgumentTypes().drop_front());
  auto bridge = mlir::func::FuncOp::create(apply.getLoc(), gemmName,
      b.getFunctionType(abiTypes, apply.getResultTypes()));
  bridge.setPrivate(); graph.module->push_back(bridge);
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
  apply.erase();
  // Move, not rebuild: this exact reachable function becomes the checked
  // leaf in the source-private DSO selected by the authenticated driver.
  body->moveBefore(graph.math.structured->getBody(), graph.math.structured->getBody()->end());
  result->leaf_ = cpu::RegionStrictOutlineV1::lower(context, std::move(graph.math), sanitized,
      schedule, tiles);
  if (!result->leaf_) { error = result->leaf_.error; return {}; }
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
  const auto domain = schedule == cpu::StrictGemmScheduleV1::ScalarMNK ? std::string("mdsl-native-scalar-v1:") :
      "mdsl-native-output-schedule-v1:" + result->leaf_.manifest + ":";
  const auto binding = domain + result->plan_ + ":" + evidence.entryBinding()->signature_sha256
      + ":" + result->structured_ + ":" + result->llvm_ + ":" + result->leaf_.llvm_ir;
  result->identity_ = llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(binding)), true);
  return result;
}

bool MlirNativeRegion::matches(const frontend::AuthenticatedClosedRegionEvidence &e,
    ClosedHostOptimization optimization, bool sanitized, std::string &error) const {
  error.clear();
  auto plan = deriveClosedHostPlan(e, optimization);
  if (!plan) { error = plan.error; return false; }
  if (&evidence_.program() != &e.program() || plan_ != plan.plan->identity() ||
      optimization_ != optimization || sanitized_ != sanitized) {
    error = "MLIR-native issuance differs from authenticated source/plan/controls"; return false;
  }
  return true;
}

bool verifyMlirNativeRegionProposal(const frontend::AuthenticatedClosedRegionEvidence &e,
    ClosedHostOptimization optimization, const std::string &proposal, std::string &error) {
  error.clear();
  auto plan = deriveClosedHostPlan(e, optimization);
  if (!plan) { error = plan.error; return false; }
  mlir::MLIRContext context;
  RegionGraph expected;
  if (!deriveExecutionGraph(context, e, *plan.plan, expected, error)) return false;
  auto supplied = mlir::parseSourceString<mlir::ModuleOp>(proposal, &context);
  if (!supplied || mlir::failed(mlir::verify(*supplied))) {
    error = "invalid MLIR-native proposal"; return false;
  }
  if (!sourceFrontiers(*supplied, e.program().regions.front(), plan.plan->forwardedReads(), error)) return false;
  if (cr::printModule(*supplied) != cr::printModule(*expected.module)) {
    error = "proposal differs from source-bound checked operations, branches, operands or strict payload";
    return false;
  }
  return true;
}
} // namespace matcore::mdslc::codegen
