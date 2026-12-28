#include "StrictReductionCarry.h"
#include "../ir/ClosedRegionProgram.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

namespace matcore::mdslc::cpu_candidate {
namespace {
using namespace mlir;
using Map = llvm::ArrayRef<unsigned>;

struct Axis {
  Value source;
  int64_t index;
};

struct Fold {
  Operation *fill = nullptr;
  Value seed;
  scf::ForOp reduction;
  memref::LoadOp accumulator;
  memref::StoreOp write;
};

// Free axes must concatenate left-to-right; K occurs once on each input.
// The pinned lowering takes its shared extent from the first input.
bool bounds(func::FuncOp fn, Map lhs, Map rhs, SmallVectorImpl<Axis> &axes) {
  const unsigned inputs = rhs.empty() ? 1 : 2;
  constexpr unsigned limit = closed_region::maxDenseRank;
  if (fn.getNumArguments() != inputs + 1 || fn.getNumResults() || lhs.empty() ||
      lhs.size() > limit || rhs.size() > limit)
    return false;
  const unsigned rank = lhs.size() + rhs.size() - inputs;
  if (rank > limit || (!rank && !rhs.empty())) return false;
  auto dense = [&](unsigned arg, unsigned n) {
    SmallVector<int64_t> shape(n, ShapedType::kDynamic);
    return fn.getArgument(arg).getType() ==
           MemRefType::get(shape, Float32Type::get(fn.getContext()));
  };
  if (!dense(inputs, rank)) return false;
  Axis reduction{};
  for (unsigned arg = 0; arg < inputs; ++arg) {
    Map map = arg ? rhs : lhs;
    if (!dense(arg, map.size()) || llvm::count(map, rank) != 1) return false;
    for (auto [i, id] : llvm::enumerate(map)) {
      Axis axis{fn.getArgument(arg), static_cast<int64_t>(i)};
      if (id == rank) {
        if (!arg) reduction = axis;
      } else {
        if (id != axes.size()) return false;
        axes.push_back(axis);
      }
    }
  }
  axes.push_back(reduction);
  return true;
}

// Consume the entire block in order, including the terminator. Upstream
// verification establishes dominance, region/operand counts and SSA typing.
template <class Op> Op take(Operation *&next) {
  auto op = dyn_cast_or_null<Op>(next);
  if (op) next = next->getNextNode();
  return op;
}

bool endsWithYield(Operation *next, Value result = {}) {
  auto yield = take<scf::YieldOp>(next);
  return yield && !next && yield->getNumOperands() == unsigned(bool(result)) &&
         (!result || yield->getOperand(0) == result);
}

bool loopBounds(scf::ForOp loop, Axis axis, Value seed = {}) {
  if (!loop || loop.getInitArgs().size() != unsigned(bool(seed)) ||
      (seed && loop.getInitArgs().front() != seed))
    return false;
  auto start = loop.getLowerBound().getDefiningOp<arith::ConstantIndexOp>();
  auto step = loop.getStep().getDefiningOp<arith::ConstantIndexOp>();
  auto end = loop.getUpperBound().getDefiningOp<memref::DimOp>();
  return start && start.value() == 0 && step && step.value() == 1 && end &&
         end.getSource() == axis.source && end.getConstantIndex() == axis.index;
}

bool outputNest(Operation *&next, ArrayRef<Axis> axes, SmallVectorImpl<Value> &ivs) {
  for (Axis axis : axes) {
    auto loop = take<scf::ForOp>(next);
    if (!loopBounds(loop, axis) || (!ivs.empty() && !endsWithYield(next))) return false;
    ivs.push_back(loop.getInductionVar());
    next = &loop.getBody()->front();
  }
  return true;
}

template <class Op>
bool accesses(Op op, Value buffer, ArrayRef<Value> indices) {
  return op && !op.getNontemporal() && op.getMemRef() == buffer &&
         llvm::equal(op.getIndices(), indices);
}

Value input(Operation *&next, Value buffer, Map map, ArrayRef<Value> ivs) {
  SmallVector<Value> indices;
  for (unsigned axis : map) indices.push_back(ivs[axis]);
  auto load = take<memref::LoadOp>(next);
  if (!accesses(load, buffer, indices)) return {};
  return load.getResult();
}

bool recurrence(Operation *next, func::FuncOp fn, Map lhs, Map rhs,
                SmallVector<Value> ivs, Fold &fold, bool carried) {
  Value dst = fn.getArguments().back();
  ivs.push_back(fold.reduction.getInductionVar());
  Value term = input(next, fn.getArgument(0), lhs, ivs);
  Value y;
  if (!rhs.empty()) y = input(next, fn.getArgument(1), rhs, ivs);
  if (!term || (!rhs.empty() && !y)) return false;
  ivs.pop_back();

  Value acc;
  if (carried) {
    acc = fold.reduction.getRegionIterArgs().front();
  } else {
    fold.accumulator = take<memref::LoadOp>(next);
    if (!accesses(fold.accumulator, dst, ivs)) return false;
    acc = fold.accumulator.getResult();
  }
  if (y) {
    auto mul = take<arith::MulFOp>(next);
    if (!mul || mul.getFastmath() != arith::FastMathFlags::none ||
        mul.getLhs() != term || mul.getRhs() != y)
      return false;
    term = mul.getResult();
  }
  auto add = take<arith::AddFOp>(next);
  if (!add || add.getFastmath() != arith::FastMathFlags::none ||
      add.getLhs() != acc || add.getRhs() != term)
    return false;
  if (carried) return endsWithYield(next, add.getResult());
  fold.write = take<memref::StoreOp>(next);
  return accesses(fold.write, dst, ivs) && fold.write.getValue() == add.getResult() &&
         endsWithYield(next);
}

// The only operations outside the two nests (one after carrying) are live
// constants, a single-use query per loop bound, the return, and, for rank
// zero, the destination stores. Each dim is accounted for by loopBounds.
bool entry(func::FuncOp fn, unsigned numBounds, Fold &fold,
           SmallVectorImpl<Operation *> &body) {
  if (fn.getArgAttrsAttr() || fn.getResAttrsAttr() ||
      !isa<func::ReturnOp>(fn.front().back()))
    return false;
  for (auto attr : fn->getDiscardableAttrs())
    if (attr.getName().getValue() != "llvm.emit_c_interface" || !isa<UnitAttr>(attr.getValue()))
      return false;
  auto attrs = fn.walk([&](Operation *op) {
    return op == fn.getOperation() || op->getDiscardableAttrDictionary().empty()
               ? WalkResult::advance() : WalkResult::interrupt();
  });
  if (attrs.wasInterrupted()) return false;
  unsigned dims = 0;
  for (Operation &op : fn.front().without_terminator()) {
    if (isa<arith::ConstantIndexOp>(op)) {
      if (op.use_empty()) return false;
    } else if (auto zero = dyn_cast<arith::ConstantFloatOp>(op)) {
      if (fold.seed || !zero.getResult().getType().isF32() || !zero.value().isPosZero())
        return false;
      fold.seed = zero.getResult();
    } else if (auto dim = dyn_cast<memref::DimOp>(op)) {
      if (!dim.getResult().hasOneUse()) return false;
      ++dims;
    } else {
      body.push_back(&op);
    }
  }
  return fold.seed && dims == numBounds;
}

bool match(func::FuncOp fn, Map lhs, Map rhs, Fold &fold, bool carried) {
  SmallVector<Axis> axes;
  if (!fn || failed(verify(fn)) || !llvm::hasSingleElement(fn.getBody()) ||
      !bounds(fn, lhs, rhs, axes))
    return false;
  const unsigned rank = axes.size() - 1;
  SmallVector<Operation *> body;
  if (!entry(fn, axes.size() + (carried ? 0 : rank), fold, body) ||
      body.size() != (carried && rank ? 1u : 2u))
    return false;
  Value dst = fn.getArguments().back();
  if (!carried) {
    fold.fill = body.front();
    Operation *next = fold.fill;
    SmallVector<Axis> output;
    for (unsigned i = 0; i < rank; ++i) output.push_back({dst, i});
    SmallVector<Value> ivs;
    if (!outputNest(next, output, ivs)) return false;
    auto store = take<memref::StoreOp>(next);
    if (!accesses(store, dst, ivs) || store.getValue() != fold.seed ||
        (rank && !endsWithYield(next)))
      return false;
  }

  Operation *next = carried ? body.front() : body.back();
  SmallVector<Value> ivs;
  if (!outputNest(next, ArrayRef<Axis>(axes).drop_back(), ivs)) return false;
  fold.reduction = take<scf::ForOp>(next);
  if (!loopBounds(fold.reduction, axes.back(), carried ? fold.seed : Value{})) return false;
  if (carried) {
    auto store = take<memref::StoreOp>(next);
    if (!accesses(store, dst, ivs) || store.getValue() != fold.reduction.getResult(0))
      return false;
  }
  if (rank && !endsWithYield(next)) return false;
  return recurrence(&fold.reduction.getBody()->front(), fn, lhs, rhs, ivs, fold, carried);
}
} // namespace

bool verifyCarriedReduction(mlir::func::FuncOp fn, Map lhs, Map rhs, std::string &error) {
  error.clear();
  Fold fold;
  if (match(fn, lhs, rhs, fold, /*carried=*/true)) return true;
  error = "strict reduction: expected a single ordered f32 carry and final destination store";
  return false;
}

bool carryStrictReduction(mlir::func::FuncOp fn, Map lhs, Map rhs, std::string &error) {
  Fold fold;
  if (!match(fn, lhs, rhs, fold, /*carried=*/false)) {
    error = "strict reduction: unexpected fill, bounds, indexing or f32 memory recurrence";
    return false;
  }

  // SCF moves the actual body. Yield precisely what it stored, and replace
  // the destination load with the new block argument. Even with zero trips
  // the one final store writes the original +0 to this output coordinate.
  mlir::IRRewriter rewriter(fn.getContext());
  rewriter.setInsertionPoint(fold.reduction);
  auto result = fold.reduction.replaceWithAdditionalYields(
      rewriter, fold.seed, /*replaceInitOperandUsesInLoop=*/false,
      [&](mlir::OpBuilder &, mlir::Location, llvm::ArrayRef<mlir::BlockArgument>) {
        return llvm::SmallVector<mlir::Value>{fold.write.getValue()};
      });
  if (mlir::failed(result)) {
    error = "strict reduction: SCF failed to add the accumulator";
    return false;
  }
  auto loop = mlir::cast<mlir::scf::ForOp>(result->getOperation());
  rewriter.replaceOp(fold.accumulator, loop.getRegionIterArgs().front());
  rewriter.moveOpAfter(fold.write, loop);
  rewriter.modifyOpInPlace(fold.write, [&] { fold.write->setOperand(0, loop.getResult(0)); });
  rewriter.eraseOp(fold.fill);
  // Remove only the now-unused fill bounds and their index constants.
  for (auto &op : llvm::make_early_inc_range(llvm::reverse(fn.front())))
    if (mlir::isa<mlir::memref::DimOp, mlir::arith::ConstantIndexOp>(op) && op.use_empty())
      rewriter.eraseOp(&op);
  return verifyCarriedReduction(fn, lhs, rhs, error);
}

} // namespace matcore::mdslc::cpu_candidate
