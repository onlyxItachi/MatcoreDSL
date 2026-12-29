#include "GeneralTensor.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace matcore::mdslc::codegen::tensor {
using namespace mlir;
namespace {
using For = affine::AffineForOp;
constexpr int64_t width = 4;

// Keep the replayed SCF loop in the residual row. On the full prefix
// represent its trip domain in Affine so upstream can lift the carry.
// The target uses 64-bit indices. The Session checked the signed bound
// and the authenticated step cannot inspect its temporal induction var.
bool affineTime(IRRewriter &b, For full, Value count, Value steps) {
  auto loops=full.getBody()->getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(loops)) return false;
  auto loop=*loops.begin();
  if (!matchPattern(loop.getLowerBound(),m_Zero()) || !matchPattern(loop.getStep(),m_One()) ||
      loop.getUpperBound()!=count || !loop.getInductionVar().use_empty() ||
      loop.getNumRegionIterArgs()!=1) return false;
  b.setInsertionPoint(loop);
  auto time=For::create(b,loop.getLoc(),ValueRange{},b.getConstantAffineMap(0),
      ValueRange{steps},b.getSymbolIdentityMap(),1,loop.getInitArgs(),
      [&](OpBuilder &at,Location loc,Value,ValueRange state) {
        IRMapping m;
        m.map(loop.getRegionIterArgs().front(),state.front());
        for (auto &op:loop.getBody()->without_terminator()) at.clone(op,m);
        const auto result=loop.getBody()->getTerminator()->getOperand(0);
        affine::AffineYieldOp::create(at,loc,ValueRange{m.lookup(result)});
      });
  b.replaceOp(loop,time.getResults());
  return true;
}

// Establish bounds before giving a transfer the in_bounds promise. The
// existing checked DPS frame supplies equal contiguous shapes and fresh
// output. Test all spatial indices, not just the last one.
template<class Transfer>
bool contiguous(Transfer op,Value base,ValueRange coordinates) {
  return op.getBase()==base && op.getPermutationMap().isMinorIdentity() &&
         !op.getMask() && llvm::equal(op.getIndices(),coordinates);
}

// Compare the vector carry to the unmodified scalar time body. In
// particular, repeating an operand, swapping operands of sub/div, dropping
// a rounded intermediate or changing fast-math flags is not a legal lift.
bool sameStep(scf::ForOp scalar,For vectorTime,Value invariant,VectorType type) {
  IRMapping m;
  m.map(scalar.getRegionIterArgs().front(),vectorTime.getRegionIterArgs().front());
  auto src=scalar.getBody()->without_terminator();
  auto dst=vectorTime.getBody()->without_terminator();
  if (llvm::range_size(src)!=llvm::range_size(dst)) return false;
  for (auto [s,v]:llvm::zip(src,dst)) {
    if (s.getName()!=v.getName() || s.getAttrDictionary()!=v.getAttrDictionary() ||
        v.getNumResults()!=1 || v.getResult(0).getType()!=type || v.getNumOperands()!=2)
      return false;
    for (auto [a,b]:llvm::zip(s.getOperands(),v.getOperands())) {
      if (a==invariant) {
        auto splat=b.getDefiningOp<vector::BroadcastOp>();
        if (!splat || splat.getSource()!=invariant) return false;
      } else if (m.lookupOrNull(a)!=b) return false;
    }
    m.map(s.getResult(0),v.getResult(0));
  }
  return m.lookupOrNull(scalar.getBody()->getTerminator()->getOperand(0))==
         vectorTime.getBody()->getTerminator()->getOperand(0);
}

bool bound(For loop, Value n, AffineMap map) {
  return loop.hasConstantLowerBound() && loop.getConstantLowerBound()==0 &&
         loop.getUpperBoundMap()==map && llvm::hasSingleElement(loop.getUpperBoundOperands()) &&
         loop.getUpperBoundOperands().front()==n;
}
} // namespace

bool vectorizeCoordinates(func::FuncOp fn,const Recipe &recipe,std::string &error) {
  auto fail=[&](const char *why){error="vectorize-iterate: "; error+=why; return false;};
  const unsigned rank=abi::TensorSignature(recipe.spec).rank;
  auto *ctx=fn.getContext();
  ctx->getOrLoadDialect<affine::AffineDialect>();
  ctx->getOrLoadDialect<ub::UBDialect>();
  ctx->getOrLoadDialect<vector::VectorDialect>();
  auto maps=fn.front().getOps<linalg::GenericOp>();
  if (!rank || !llvm::hasSingleElement(maps)) return fail("expected the dense step map");
  // Use the pass (including folding the identity affine.apply indices
  // and dead output load), not just the raw loop construction helper.
  auto pm=PassManager::on<func::FuncOp>(ctx);
  pm.addPass(createConvertLinalgToAffineLoopsPass());
  if (failed(pm.run(fn))) return fail("cannot expose spatial axes");
  SmallVector<For> loops;
  fn.walk<WalkOrder::PreOrder>([&](For loop){loops.push_back(loop);});
  if (loops.size()!=rank) return fail("expected one spatial loop per axis");
  IRRewriter b(ctx);
  auto loc=fn.getLoc();
  SmallVector<Value> coords;
  For tail;
  Value n;
  for (auto [axis, loop]:llvm::enumerate(loops)) {
    tail=loop;
    if (!tail || tail.getStepAsInt()!=1 || !llvm::hasSingleElement(tail.getUpperBoundOperands()))
      return fail("expected one unit-stride axis");
    n=tail.getUpperBoundOperands().front();
    auto dim=n.getDefiningOp<memref::DimOp>();
    if (!dim || dim.getSource()!=fn.getArgument(0) ||
        dim.getConstantIndex()!=static_cast<int64_t>(axis) || !bound(tail,n,b.getSymbolIdentityMap()))
      return fail("iteration extent differs from the seed");
    coords.push_back(tail.getInductionVar());
  }

  // Do not vectorize a partial row or speculate arithmetic on padding.
  // The two intervals [0, N-N%4) and [N-N%4, N) partition each row,
  // including sub-vector widths. Time remains nested, never a reduction.
  auto count=fn.getArgument(3);
  b.setInsertionPointToStart(&fn.front());
  auto steps=arith::IndexCastOp::create(b,loc,b.getIndexType(),count);
  auto sym=b.getAffineSymbolExpr(0);
  auto prefix=AffineMap::get(0,1,sym - sym%width,ctx);
  b.setInsertionPoint(tail);
  auto full=cast<For>(b.clone(*tail.getOperation()));
  full.setUpperBound({n},prefix);
  tail.setLowerBound({n},prefix);
  if (!affineTime(b,full,count,steps) || failed(verify(fn))) return fail("invalid time carry");
  std::vector<SmallVector<For,2>> nest{{full}};
  affine::VectorizationStrategy strategy;
  strategy.vectorSizes={width};
  strategy.loopToVectorDim[full.getOperation()]=0;
  if (failed(affine::vectorizeAffineLoopNest(nest,strategy)) || failed(verify(fn)))
    return fail("upstream affine vectorization failed");

  auto wide=dyn_cast_or_null<For>(tail->getPrevNode());
  if (!wide || !bound(wide,n,prefix) || wide.getStepAsInt()!=width ||
      tail.getLowerBoundMap()!=prefix || tail.getLowerBoundOperands().front()!=n)
    return fail("invalid full row or residual bounds");
  coords.back()=wide.getInductionVar();
  auto reads=wide.getBody()->getOps<vector::TransferReadOp>();
  auto writes=wide.getBody()->getOps<vector::TransferWriteOp>();
  auto nested=wide.getBody()->getOps<For>();
  if (!llvm::hasSingleElement(reads) || !llvm::hasSingleElement(writes) || !llvm::hasSingleElement(nested))
    return fail("expected one packed carry");
  auto read=*reads.begin();
  auto write=*writes.begin();
  auto time=*nested.begin();
  auto scalar=tail.getBody()->getOps<scf::ForOp>();
  auto type=VectorType::get({width},b.getF32Type());
  if (!contiguous(read,fn.getArgument(0),coords) || !contiguous(write,fn.getArgument(1),coords) ||
      read.getType()!=type || !bound(time,steps,b.getSymbolIdentityMap()) || time.getStepAsInt()!=1 ||
      !llvm::hasSingleElement(time.getInits()) || time.getInits().front()!=read.getResult() ||
      write.getVector()!=time.getResult(0) || !llvm::hasSingleElement(scalar) ||
      !sameStep(*scalar.begin(),time,fn.getArgument(2),type))
    return fail("vector access, trip count or strict dependence changed");

  read.setInBoundsAttr(b.getBoolArrayAttr({true}));
  write.setInBoundsAttr(b.getBoolArrayAttr({true}));
  RewritePatternSet patterns(ctx);
  vector::populateVectorTransferLoweringPatterns(patterns);
  if (failed(applyPatternsGreedily(fn,std::move(patterns)))) return fail("cannot lower packed transfers");
  return true;
}
} // namespace matcore::mdslc::codegen::tensor
