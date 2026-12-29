#include "GeneralTensor.h"
#include "ClosedHostDerivedPlan.h"
#include "../mlir/StrictReductionCarry.h"
#include "../mlir/MatcoreBufferizedGemmHandoff.h"
#include "../mlir/MatcoreClosedRegion.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/SHA256.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <limits>
#include <set>

namespace matcore::mdslc::codegen::tensor {
using K = cr::Operation::Kind;
using T = abi::TensorOp;
using Sig = abi::TensorSignature;
static_assert(cr::maxDenseRank == abi::maxTensorRank);

bool operation(K k) {
  return k == K::Iterate || k == K::ElementwiseBinary || k == K::Sum || k == K::ReduceAxis ||
         k == K::Max || k == K::MaxAxis || k == K::Exp || k == K::Sqrt || k == K::Broadcast ||
         k == K::SelectCmp || k == K::SwapAxes || k == K::ReshapeLike || k == K::Contract;
}

bool required(const cr::Region &region, const cr::RegionValueTypes &types) {
  return llvm::any_of(region.body, [&](const auto &op) {
    if (!operation(op.kind)) return false;
    if (op.kind != K::Sum && op.kind != K::ElementwiseBinary) return true;
    return types.at(op.lhs).shape.extents.size() > 3 ||
           (op.elementwise != cr::ElementwiseKind::Add && op.elementwise != cr::ElementwiseKind::Mul);
  });
}

static std::optional<T> binaryMap(cr::ElementwiseKind op) {
  switch (op) {
  case cr::ElementwiseKind::Add: return T::Add;
  case cr::ElementwiseKind::Mul: return T::Mul;
  case cr::ElementwiseKind::Sub: return T::Sub;
  case cr::ElementwiseKind::Div: return T::Div;
  }
  return std::nullopt;
}

std::uint64_t signature(const cr::Operation &op, const cr::RegionValueTypes &types) {
  if (types.at(op.lhs).kind==cr::ValueKind::Scalar) {
    if (op.kind==K::Iterate) return abi::tensorSpec(T::ScalarIterate,0);
    if (op.kind==K::Sqrt) return abi::tensorSpec(T::ScalarSqrt,0);
    if (op.kind==K::Exp) return abi::tensorSpec(T::ScalarExp,0);
    if (op.kind!=K::ElementwiseBinary) return 0;
    if (op.elementwise==cr::ElementwiseKind::Sub) return abi::tensorSpec(T::ScalarSub,0);
    if (op.elementwise==cr::ElementwiseKind::Div) return abi::tensorSpec(T::ScalarDiv,0);
    return 0;
  }
  if (op.kind==K::Iterate) {
    const auto rank=types.at(op.lhs).shape.extents.size();
    const auto rhs=types.at(op.rhs).shape.extents.size();
    if (!op.iteration) return 0;
    if (op.iteration->domain==cr::Iteration::Domain::WholeState) {
      if (op.iteration->body.size()!=1 || op.iteration->yield!=3 || !rank || rhs!=2) return 0;
      const auto &step=op.iteration->body.front();
      if (step.kind!=K::Contract || step.result!=3 ||
          step.numerical_profile!=cr::NumericalProfile::StrictF32) return 0;
      if (step.lhs==2 && step.rhs==1 && step.axis2==0 && step.axis<2)
        return abi::tensorSpec(T::ContractIterate,rank,rhs,0,step.axis);
      if (step.lhs==1 && step.rhs==2 && step.axis==rank-1 && step.axis2<2)
        return abi::tensorSpec(T::ContractIterate,rank,rhs,1,step.axis2);
      return 0;
    }
    return abi::tensorSpec(T::TensorIterate,rank,rhs);
  }
  T kind;
  switch (op.kind) {
  case K::SelectCmp: {
    // The semantic comparison does not depend on upstream enum values.
    unsigned predicate;
    switch (op.comparison) {
    case cr::Comparison::Less: predicate=0; break;
    case cr::Comparison::LessEqual: predicate=1; break;
    case cr::Comparison::Equal: predicate=2; break;
    case cr::Comparison::NotEqual: predicate=3; break;
    case cr::Comparison::Greater: predicate=4; break;
    case cr::Comparison::GreaterEqual: predicate=5; break;
    default: return 0;
    }
    return abi::tensorSpec(T::SelectCmp, types.at(op.lhs).shape.extents.size(),
                           types.at(op.rhs).shape.extents.size(), predicate);
  }
  case K::SwapAxes: kind=T::SwapAxes; break;
  case K::ReshapeLike: kind=T::ReshapeLike; break;
  case K::Exp: kind=T::Exp; break;
  case K::Max: kind=T::Max; break;
  case K::MaxAxis: kind=T::MaxAxis; break;
  case K::Sum: kind=T::Sum; break;
  case K::ReduceAxis: kind=T::SumAxis; break;
  case K::Sqrt: kind=T::Sqrt; break;
  case K::Broadcast: kind=T::Broadcast; break;
  case K::Contract: kind=T::Contract; break;
  case K::ElementwiseBinary: {
    auto map=binaryMap(op.elementwise);
    if (!map) return 0;
    kind=*map;
    break;
  }
  default: return 0;
  }
  return abi::tensorSpec(kind,types.at(op.lhs).shape.extents.size(),
      op.rhs ? types.at(op.rhs).shape.extents.size() : 0,op.axis,op.axis2);
}

static bool binary(Sig s) {
  return s.op == T::Add || s.op == T::Sub || s.op == T::Mul || s.op == T::Div;
}
// Project the second physical descriptor: the source operand position
// is a separate recipe property, not a permission to commute arithmetic.
std::uint64_t projectedSignature(const cr::Operation &broadcast, const cr::Operation &map,
                                 const cr::RegionValueTypes &types, bool projectedLhs) {
  Sig base(signature(map,types)), producer(signature(broadcast,types));
  if (!base.valid() || !binary(base) || !producer.valid() || producer.op!=T::Broadcast ||
      base.rank!=producer.rhs_rank || base.rhs_rank!=base.rank ||
      (projectedLhs ? map.rhs : map.lhs)!=broadcast.rhs ||
      (projectedLhs ? map.lhs : map.rhs)!=broadcast.result) return 0;
  return abi::tensorSpec(base.op,base.rank,producer.rank,producer.axis,128);
}

std::uint64_t fusedMapSignature(const cr::Operation &root, const cr::Operation &map,
                                const cr::Operation &consumer, const cr::RegionValueTypes &types) {
  const bool pair=mapInputs(root,map.result,consumer,types).has_value();
  const bool sum=(consumer.kind==K::Sum || consumer.kind==K::ReduceAxis) &&
                 map.result==consumer.lhs && !consumer.rhs;
  if (map.kind!=K::ElementwiseBinary || (!sum && !pair) ||
      map.numerical_profile!=cr::NumericalProfile::StrictF32 ||
      consumer.numerical_profile!=cr::NumericalProfile::StrictF32) return 0;
  const bool scalarMap = scalarValue(types,map.rhs);
  const bool scalarSink = pair && scalarValue(types,consumer.rhs);
  if (scalarValue(types,root.rhs)) return 0; // the two physical roots are dense
  for (auto id : {map.lhs,map.rhs,map.result}) {
    if (id==map.rhs && scalarMap) continue;
    auto it=types.find(id);
    if (!id || it==types.end() || it->second.kind!=cr::ValueKind::Tensor ||
        it->second.element!=cr::ElementType::F32) return 0;
  }
  Sig producer(signature(map,types)), next(signature(consumer,types));
  if (!producer.valid() || !binary(producer) || producer.rhs_rank!=(scalarMap ? 0 : producer.rank) ||
      !next.valid() || next.rank!=producer.rank) return 0;
  if (pair) {
    if (!binary(next) || next.rhs_rank!=(scalarSink ? 0 : producer.rank)) return 0;
    return abi::tensorSpec(T::MapPair,producer.rank,producer.rank,
                           static_cast<std::uint64_t>(next.op),
                           static_cast<std::uint64_t>(producer.op));
  }
  return abi::tensorSpec(consumer.kind==K::Sum ? T::MappedSum : T::MappedSumAxis,
                         producer.rank,producer.rank,next.axis,
                         static_cast<std::uint64_t>(producer.op));
}

static bool scalarBinary(Sig s) { return s.op==T::ScalarSub || s.op==T::ScalarDiv; }
static bool hostExp(Sig s) { return s.op==T::Exp || s.op==T::ScalarExp; }
static bool full(Sig s) {
  return s.op==T::Sum || s.op==T::Max || s.op==T::MappedSum ||
         s.op==T::ProjectedMappedSum || s.op==T::BridgedMappedSum;
}
static bool maximum(Sig s) { return s.op==T::MaxAxis || s.op==T::Max; }
static bool reduction(Sig s) {
  return s.op==T::Contract || maximum(s) || s.op==T::Sum || s.op==T::SumAxis || s.mappedSum();
}
static unsigned outputRank(Sig s) {
  switch (s.op) {
  case T::Contract: return s.rank + s.rhs_rank - 2;
  case T::Max:
  case T::MappedSum:
  case T::ProjectedMappedSum:
  case T::BridgedMappedSum:
  case T::Sum: return 0;
  case T::MaxAxis:
  case T::MappedSumAxis:
  case T::ProjectedMappedSumAxis:
  case T::BridgedMappedSumAxis:
  case T::SumAxis: return s.rank-1;
  case T::ReshapeLike:
  case T::Broadcast: return s.rhs_rank;
  default: return s.rank;
  }
}

// The shim knows only its private calling convention. No data pointer,
// indirect callee, mutable shape or operation program crosses from the host.
std::string shim(const Recipe &recipe, unsigned mask) {
  const auto spec=recipe.spec;
  const bool take=recipe.dst!=Destination::Fresh;
  Sig s(spec);
  if (mask && (mask & ~loanableInputs(recipe))) return {};
  if ((s.tensorIterationValid() && s.rhs_rank) || s.contractIterationValid()) {
    const auto method=s.contractIterationValid() ? "strictIterateContract" : "strictIterateTensorField";
    return "void *"+bridge(recipe)+"(mch::Session *session,std::uint64_t f,const mch::Value *x,"
           "const mch::Value *field,std::uint64_t count,mch::Value *out) noexcept {return session->"+
           method+"(f,"+std::to_string(spec)+"ULL,*x,*field,count,*out)?out:nullptr;}\n";
  }
  if (s.tensorIterationValid() && mask)
    return "void *"+bridge(recipe)+"_borrow_1(mch::Session *session,std::uint64_t f,const mch::ReadLoanV1 *x,"
           "float invariant,std::uint64_t count,mch::Value *out) noexcept {return session->strictIterateTensorInput(f,"+
           std::to_string(spec)+"ULL,mch::TensorInputV1{x},invariant,count,*out)?out:nullptr;}\n";
  if (s.tensorIterationValid())
    return "void *"+bridge(recipe)+"(mch::Session *session,std::uint64_t f,const mch::Value *x,"
           "float invariant,std::uint64_t count,mch::Value *out) noexcept {return session->strictIterateTensor(f,"+
           std::to_string(spec)+"ULL,*x,invariant,count,*out)?out:nullptr;}\n";
  if (s.iterationValid())
    return "int "+bridge(recipe)+"(mch::Session *session,std::uint64_t f,float x,float y,"
           "std::uint64_t count,float *out) noexcept {return session->strictIterate(f,x,y,count,*out)?1:0;}\n";
  if (s.scalarValid()) {
    const bool pair=scalarBinary(s);
    return "int "+bridge(recipe)+"(mch::Session *session,std::uint64_t f,float x,"+
           (pair ? "float y," : "")+"float *out) noexcept {return session->strictScalarMap(f,"+
           std::to_string(spec)+"ULL,x,"+(pair ? "y" : "0.0F")+",*out)?1:0;}\n";
  }
  const bool scalar = full(s), select = s.op==T::SelectCmp;
  auto param = [&](unsigned bit, const char *v) {
    return std::string(mask & bit ? "const mch::ReadLoanV1 *" : "const mch::Value *") + v + ",";
  };
  auto input = [&](const char *v) {
    return mask ? std::string("mch::TensorInputV1{") + v + "}" : std::string(v);
  };
  std::string text = scalar ? "int " : "void *";
  text += bridge(recipe);
  if (mask) text += "_borrow_" + std::to_string(mask);
  text += "(mch::Session *session,std::uint64_t f,";
  text += take ? "mch::Value *x," : param(1,"x");
  if (s.rhs_rank) text += param(2,"y");
  else if (binary(s)) text += "float y,";
  if (s.bridged()) text += "const mch::Value *w,";
  if (recipe.capturesScalar()) text += "float parameter,";
  if (select) text += param(4,"t")+param(8,"n");
  text += scalar ? "float *out)" : "mch::Value *out)";
  text += " noexcept {return session->";
  text += mask ? "strictTensorInputs(" : take ? "consumeTensor(" : "strictTensor(";
  text += "f," + std::to_string(spec) + "ULL," + (mask ? input("x") : "*x") + ",";
  text += s.rhs_rank ? input("y") : mask ? "{}" : "nullptr";
  text += recipe.capturesScalar() ? ",parameter," : !s.rhs_rank && binary(s) ? ",y," : ",0.0F,";
  if (s.bridged()) {
    text += scalar ? "nullptr,out," : "out,nullptr,";
    return text + input("w") + (scalar ? ")?1:0;}\n" : ")?out:nullptr;}\n");
  }
  if (select) return text+"out,nullptr,"+input("t")+","+input("n")+")?out:nullptr;}\n";
  text += take ? "*out)?out:nullptr;}\n" : scalar ? "nullptr,out)?1:0;}\n" : "out,nullptr)?out:nullptr;}\n";
  return text;
}

static mlir::Value mapElement(T op, mlir::OpBuilder &b, mlir::Location l,
                              mlir::Value x, mlir::Value y) {
  switch (op) {
  case T::Add: return mlir::arith::AddFOp::create(b,l,x,y);
  case T::Sub: return mlir::arith::SubFOp::create(b,l,x,y);
  case T::Mul: return mlir::arith::MulFOp::create(b,l,x,y);
  case T::Div: return mlir::arith::DivFOp::create(b,l,x,y);
  default: llvm_unreachable("invalid checked map");
  }
}

// No ambiguous all-self suffix, missing operands or non-map recipes.
static bool validOperands(const Recipe &r) {
  Sig s(r.spec);
  if (r.projectedLhs && (!s.projectedFusion() || r.dst!=Destination::Fresh)) return false;
  if (s.bridged())
    return s.mappedSum() && r.dst==Destination::Fresh && r.tail.size()==r.prefix.size() &&
           llvm::count(r.tail,MapInputs::PW)==1 &&
           llvm::all_of(r.tail,[](auto v){
             return v==MapInputs::PP || v==MapInputs::PS || v==MapInputs::PW;
           });
  if (r.tail.empty()) return true;
  return s.fusedMap() && r.dst==Destination::Fresh &&
         (!s.projectedFusion() || llvm::none_of(r.tail,[&](auto v){
           // The projected value has one use, by the root. Further maps
           // may refer to the full input, never another projection.
           return r.projectedLhs ? v==MapInputs::PX || v==MapInputs::XP
                                 : v==MapInputs::PY || v==MapInputs::YP;
         })) &&
         r.tail.size()==r.prefix.size()+s.mapPair() &&
         llvm::all_of(r.tail,[](auto v){return v<=MapInputs::PS;}) &&
         llvm::any_of(r.tail,[](auto v){return v!=MapInputs::PP;});
}

static bool validPrefix(const Recipe &r) {
  return r.prefix.empty() || (Sig(r.spec).fusedMap() && r.dst==Destination::Fresh &&
      r.prefix.size()<=maxMapPrefix &&
      llvm::all_of(r.prefix,[](T op){return Sig::mapCode(static_cast<unsigned>(op));}));
}

static bool validIterationStep(const Recipe &recipe) {
  if (recipe.projectedLhs || recipe.dst!=Destination::Fresh || !recipe.prefix.empty() || !recipe.tail.empty() ||
      recipe.unrolled>maxUnrolledIterations || (recipe.unrolled && Sig(recipe.spec).rhs_rank) ||
      recipe.steps.empty() || recipe.steps.size()>cr::maxIterationBodyOps) return false;
  std::array<bool,cr::maxIterationBodyOps+3> live{};
  unsigned result=recipe.steps.size()+2;
  live[result]=true;
  for (const auto &s : llvm::reverse(recipe.steps)) {
    if (!live[result] || !s.lhs || !s.rhs || s.lhs>=result || s.rhs>=result ||
        !binaryMap(s.kind)) return false;
    live[s.lhs]=live[s.rhs]=true;
    --result;
  }
  return live[1];
}

unsigned loanableInputs(const Recipe &recipe) {
  Sig s(recipe.spec);
  // Only the scalar-invariant lift has a checked seed loan adapter.
  if (s.tensorIterationValid()) return !s.rhs_rank && validIterationStep(recipe) ? 1U : 0U;
  if (!recipe.steps.empty() || recipe.unrolled) return 0;
  // A bridge has distinct shape adapters. Its two dense roots
  // can be borrowed, never the aligned tensor or the scalar.
  if (s.bridged())
    return s.valid() && validPrefix(recipe) && validOperands(recipe) ? 3U : 0U;
  // Ordinary projected and scalar-capture runs retain owned inputs.
  if (!s.valid() || recipe.dst != Destination::Fresh || s.projected() ||
      s.projectedFusion() || recipe.capturesScalar() ||
      !validPrefix(recipe) || !validOperands(recipe)) return 0;
  return s.op == T::SelectCmp ? 15U : s.rhs_rank ? 3U : 1U;
}

// Read the source positions back against real SSA at each postcondition.
template<typename V>
static std::pair<V,V> sourceOperands(const Recipe &r, unsigned i, V x, V y, V prev, V acc, V scalar, V w) {
  if (r.projectedLhs) std::swap(x,y);
  if (!i) return {x,y};
  if (acc) return {acc,prev};
  switch (r.operands(i-1)) {
  case MapInputs::PP: return {prev,prev};
  case MapInputs::PX: return {prev,x};
  case MapInputs::PY: return {prev,y};
  case MapInputs::XP: return {x,prev};
  case MapInputs::YP: return {y,prev};
  case MapInputs::PS: return {prev,scalar};
  case MapInputs::PW: return {prev,w};
  }
  llvm_unreachable("invalid map inputs");
}

// The terminal add of a fold takes the accumulator on the left.
static auto fusedArithmetic(const Recipe &recipe) {
  Sig s(recipe.spec);
  llvm::SmallVector<T,maxMapPrefix+2> codes(recipe.prefix.begin(),recipe.prefix.end());
  codes.push_back(static_cast<T>(s.axis2));
  codes.push_back(s.mapPair() ? static_cast<T>(s.axis) : T::Add);
  return codes;
}

// The RHS names consecutive axes of x, not necessarily consecutive loops:
// a single-axis fold moves its reduction loop to the innermost position.
static mlir::AffineMap fusedRhsMap(Sig s, mlir::AffineMap x) {
  return s.projectedFusion() ? x.getSliceMap(s.projection_axis,s.rhs_rank) : x;
}

static auto fusedMaps(Sig s, mlir::AffineMap x, mlir::AffineMap dst) {
  llvm::SmallVector<mlir::AffineMap> maps{x,fusedRhsMap(s,x)};
  if (s.bridged()) maps.push_back(x.getSliceMap(s.projection_axis,s.extra_rank));
  maps.push_back(dst);
  return maps;
}

// Keep exactly one tensor use of each intermediate. Every producer uses
// the original x for its DPS shape, never the preceding virtual tensor.
// Its init is not read and grants no writable or disjoint input.
static mlir::Value mapProducer(mlir::OpBuilder &b, mlir::Location loc, Sig s, bool root,
                               T op, mlir::Value x, mlir::ValueRange inputs, bool reverse,
                               mlir::Value scalar, bool readsGrid) {
  llvm::SmallVector<mlir::AffineMap> maps(inputs.size()+1,b.getMultiDimIdentityMap(s.rank));
  // Only the first map reads the physical Y. Extra X operands of
  // subsequent maps retain the full indexing domain.
  if (root) maps[1]=fusedRhsMap(s,maps[0]);
  if (readsGrid) maps[1]=maps[0].getSliceMap(s.projection_axis,s.extra_rank);
  llvm::SmallVector<mlir::utils::IteratorType> parallel(s.rank,mlir::utils::IteratorType::parallel);
  auto map=mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange{x.getType()},
      inputs,mlir::ValueRange{x},maps,parallel,"","",
      [&](mlir::OpBuilder &at, mlir::Location l, mlir::ValueRange args) {
        auto other=scalar ? scalar : inputs.size()==1 ? args[0] : args[1];
        auto z=reverse ? mapElement(op,at,l,other,args[0]) : mapElement(op,at,l,args[0],other);
        mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{z});
      });
  return map->getResult(0);
}

// A standalone contraction and a whole-state step share this strict
// destination-passing operation. Each invocation starts at +0. In particular,
// an old state retained in a recycled destination is never an accumulator.
static void emitContract(mlir::OpBuilder &b, mlir::Location loc, Sig s,
                         mlir::Value lhs, mlir::Value rhs, mlir::Value dst) {
  assert(s.valid() && s.op==T::Contract);
  const auto rank=outputRank(s);
  auto zero=mlir::arith::ConstantOp::create(b,loc,b.getF32FloatAttr(0.0F));
  mlir::linalg::FillOp::create(b,loc,mlir::ValueRange{zero},mlir::ValueRange{dst});
  // Surviving lhs axes precede surviving rhs axes. Both selected
  // input axes use the one innermost, increasing reduction dimension.
  unsigned free=0;
  auto input=[&](unsigned n,unsigned axis) {
    llvm::SmallVector<mlir::AffineExpr> indices;
    for (unsigned i=0;i<n;++i)
      indices.push_back(b.getAffineDimExpr(i==axis ? rank : free++));
    return mlir::AffineMap::get(rank+1,0,indices,b.getContext());
  };
  llvm::SmallVector<mlir::AffineMap> maps{input(s.rank,s.axis),input(s.rhs_rank,s.axis2),
      b.getMultiDimIdentityMap(rank+1).getSliceMap(0,rank)};
  using It=mlir::utils::IteratorType;
  llvm::SmallVector<It> iters(rank,It::parallel);
  iters.push_back(It::reduction);
  mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange{},mlir::ValueRange{lhs,rhs},
      mlir::ValueRange{dst},maps,iters,"","",
      [](mlir::OpBuilder &at,mlir::Location l,mlir::ValueRange args) {
        auto p=mlir::arith::MulFOp::create(at,l,args[0],args[1]);
        auto a=mlir::arith::AddFOp::create(at,l,args[2],p);
        mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{a});
      });
}

static Sig transitionSignature(Sig s) {
  assert(s.contractIterationValid());
  return Sig(s.axis ? abi::tensorSpec(T::Contract,s.rank,2,s.rank-1,s.axis2)
                    : abi::tensorSpec(T::Contract,2,s.rank,s.axis2,0));
}

// The previous state is a whole tensor, not the scalar at one coordinate.
// Select which of the two fresh destinations receives the FIRST update by
// parity. Swap the roles on every edge; the last update always lands in out.
static bool seedContractIteration(mlir::ModuleOp module,const Recipe &recipe) {
  const Sig s(recipe.spec);
  if (!s.contractIterationValid() || recipe.unrolled || recipe.projectedLhs ||
      !recipe.steps.empty() || !recipe.prefix.empty() || !recipe.tail.empty() ||
      recipe.dst!=Destination::Fresh) return false;
  auto *ctx=module.getContext();
  ctx->getOrLoadDialect<mlir::scf::SCFDialect>();
  mlir::OpBuilder b(ctx);
  auto loc=b.getUnknownLoc();
  auto storage=[&](unsigned rank) {
    return mlir::MemRefType::get(llvm::SmallVector<int64_t>(rank,mlir::ShapedType::kDynamic),
                                b.getF32Type());
  };
  const auto state=storage(s.rank);
  auto fn=mlir::func::FuncOp::create(loc,name(recipe),
      b.getFunctionType({state,storage(2),state,state,b.getI64Type()},{}));
  module.push_back(fn);
  auto *entry=fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  auto seed=entry->getArgument(0), matrix=entry->getArgument(1);
  auto out=entry->getArgument(2), scratch=entry->getArgument(3), count=entry->getArgument(4);
  auto zero=mlir::arith::ConstantOp::create(b,loc,b.getI64IntegerAttr(0));
  auto one=mlir::arith::ConstantOp::create(b,loc,b.getI64IntegerAttr(1));
  auto bit=mlir::arith::AndIOp::create(b,loc,count,one);
  auto odd=mlir::arith::CmpIOp::create(b,loc,mlir::arith::CmpIPredicate::ne,bit,zero);
  auto first=mlir::arith::SelectOp::create(b,loc,odd,out,scratch);
  auto second=mlir::arith::SelectOp::create(b,loc,odd,scratch,out);
  mlir::scf::ForOp::create(b,loc,zero,count,one,mlir::ValueRange{seed,first,second},
      [&](mlir::OpBuilder &body,mlir::Location l,mlir::Value,mlir::ValueRange args) {
        auto prev=args[0], dst=args[1], next=args[2];
        emitContract(body,l,transitionSignature(s),s.axis ? prev : matrix,s.axis ? matrix : prev,dst);
        mlir::scf::YieldOp::create(body,l,mlir::ValueRange{dst,next,dst});
      });
  mlir::func::ReturnOp::create(b,loc);
  return true;
}

// Single operations use memory DPS. A fused chain stays tensor-typed
// through fusion; only its final checked destination is materialized.
// Only compiler-issued, pure step arithmetic lives inside the loop. No
// session call, allocation, hidden initial value or effect token per trip.
static bool seedIteration(mlir::ModuleOp module, const Recipe &recipe) {
  if (!validIterationStep(recipe)) return false;
  auto *ctx=module.getContext();
  ctx->getOrLoadDialect<mlir::scf::SCFDialect>();
  mlir::OpBuilder b(ctx);
  auto loc=b.getUnknownLoc();
  auto f32=b.getF32Type();
  const Sig sig(recipe.spec);
  const auto rank=sig.rank;
  const bool field=sig.rhs_rank!=0;
  auto memref=mlir::MemRefType::get(
      llvm::SmallVector<int64_t>(rank,mlir::ShapedType::kDynamic),f32);
  auto type=field ? b.getFunctionType({memref,memref,memref,b.getI64Type()},{})
           : rank ? b.getFunctionType({memref,memref,f32,b.getI64Type()},{})
                 : b.getFunctionType({f32,f32,b.getI64Type()},{f32});
  auto fn=mlir::func::FuncOp::create(loc,name(recipe),type);
  module.push_back(fn);
  auto *entry=fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  auto zero=mlir::arith::ConstantOp::create(b,loc,b.getI64IntegerAttr(0));
  auto one=mlir::arith::ConstantOp::create(b,loc,b.getI64IntegerAttr(1));
  auto count=entry->getArgument(rank ? 3 : 2);
  auto recur=[&](mlir::OpBuilder &at,mlir::Value seed,mlir::Value invariant) {
    auto loop=mlir::scf::ForOp::create(at,loc,zero,count,one,mlir::ValueRange{seed},
        [&](mlir::OpBuilder &body,mlir::Location l,mlir::Value,mlir::ValueRange carried) {
          llvm::SmallVector<mlir::Value> values{mlir::Value{},carried.front(),invariant};
          for (const auto &s : recipe.steps)
            values.push_back(mapElement(*binaryMap(s.kind),body,l,values[s.lhs],values[s.rhs]));
          mlir::scf::YieldOp::create(body,l,mlir::ValueRange{values.back()});
        });
    return loop.getResult(0);
  };
  if (rank) {
    // Each state element depends on its own predecessor only. Keep time
    // inside a parallel identity map, not a tensor allocation per trip.
    auto identity=b.getMultiDimIdentityMap(rank);
    llvm::SmallVector<mlir::utils::IteratorType> axes(rank,mlir::utils::IteratorType::parallel);
    const unsigned inputs=field ? 2 : 1;
    llvm::SmallVector<mlir::AffineMap> maps(inputs+1,identity);
    mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange{},
        entry->getArguments().take_front(inputs),mlir::ValueRange{entry->getArgument(inputs)},
        maps,axes,"","",
        [&](mlir::OpBuilder &at,mlir::Location l,mlir::ValueRange args) {
          auto fixed=field ? args[1] : mlir::Value(entry->getArgument(2));
          mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{recur(at,args.front(),fixed)});
        });
    mlir::func::ReturnOp::create(b,loc);
  } else {
    mlir::func::ReturnOp::create(b,loc,mlir::ValueRange{recur(b,entry->getArgument(0),entry->getArgument(1))});
  }
  return true;
}

bool seed(mlir::ModuleOp module, const Recipes &recipes, std::string &error) {
  auto *ctx=module.getContext();
  ctx->getOrLoadDialect<mlir::math::MathDialect>();
  ctx->getOrLoadDialect<mlir::memref::MemRefDialect>();
  ctx->getOrLoadDialect<mlir::linalg::LinalgDialect>();
  mlir::OpBuilder b(ctx);
  auto loc=b.getUnknownLoc();
  using It=mlir::utils::IteratorType;
  std::set<std::uint64_t> frontiers;
  for (const auto &[spec,sites] : recipes) {
    Sig s(spec.spec);
    // The same ABI signature can now select several different bodies.
    // Each one-based site must still identify exactly one dispatch case.
    for (auto site:sites)
      if (!site || !frontiers.insert(site).second) {
        error="invalid or duplicate tensor frontier"; return false;
      }
    if (s.contractIterationValid()) {
      if (sites.empty() || !seedContractIteration(module,spec)) {
        error="invalid whole-state contraction recipe"; return false;
      }
      continue;
    }
    if (s.iterationValid() || s.tensorIterationValid()) {
      if (sites.empty() || !seedIteration(module,spec)) {
        error="invalid recurrence signature or step"; return false;
      }
      continue;
    }
    if (!spec.steps.empty() || spec.unrolled) { error="recurrence attached to non-iterate body"; return false; }
    if (!validOperands(spec)) { error="invalid strict map chain operands"; return false; }
    if (!validPrefix(spec)) {
      error="invalid strict map chain prefix"; return false;
    }
    if (s.scalarValid() && !sites.empty() && spec.dst==Destination::Fresh) {
      llvm::SmallVector<mlir::Type> params(scalarBinary(s) ? 2 : 1,b.getF32Type());
      auto fn=mlir::func::FuncOp::create(loc,name(spec),b.getFunctionType(params,{b.getF32Type()}));
      module.push_back(fn);
      auto *entry=fn.addEntryBlock();
      b.setInsertionPointToStart(entry);
      auto x=entry->getArgument(0);
      mlir::Value z;
      switch (s.op) {
      case T::ScalarSub: z=mlir::arith::SubFOp::create(b,loc,x,entry->getArgument(1)); break;
      case T::ScalarDiv: z=mlir::arith::DivFOp::create(b,loc,x,entry->getArgument(1)); break;
      case T::ScalarSqrt: z=mlir::math::SqrtOp::create(b,loc,x); break;
      case T::ScalarExp: z=mlir::math::ExpOp::create(b,loc,x); break;
      default: error="unsupported scalar signature"; return false;
      }
      mlir::func::ReturnOp::create(b,loc,mlir::ValueRange{z});
      continue;
    }
    if (!s.valid() || sites.empty()) { error="invalid source tensor signature"; return false; }
    const bool pair=s.fusedMap();
    auto shaped=[&](unsigned rank) -> mlir::Type {
      llvm::SmallVector<int64_t> shape(rank,mlir::ShapedType::kDynamic);
      if (pair) return mlir::RankedTensorType::get(shape,b.getF32Type());
      return mlir::MemRefType::get(shape,b.getF32Type());
    };
    auto rank=outputRank(s);
    const bool take=spec.dst!=Destination::Fresh;
    const bool self=spec.dst==Destination::LastSelf;
    if (take && (s.projected() || !binary(s) || (self && !s.rhs_rank))) {
      error="invalid consumption recipe"; return false;
    }
    const bool choose=s.op==T::SelectCmp;
    bool second = (choose || s.op==T::Contract || binary(s) || pair) && !self;
    llvm::SmallVector<mlir::Type> params,results;
    if (!take) params.push_back(shaped(s.rank));
    if (second) params.push_back(s.rhs_rank ? shaped(s.rhs_rank) : b.getF32Type());
    if (s.bridged()) params.push_back(shaped(s.extra_rank));
    if (choose) params.append(2,shaped(rank));
    params.push_back(shaped(rank));
    if (pair) results.push_back(params.back());
    // An immutable f32 SSA capture is neither an indexed tensor nor a
    // storage-backed scalar. Keep all descriptor positions unchanged.
    if (spec.capturesScalar()) params.push_back(b.getF32Type());
    auto fn=mlir::func::FuncOp::create(loc,name(spec),b.getFunctionType(params,results));
    module.push_back(fn);
    auto *block=fn.addEntryBlock();
    b.setInsertionPointToStart(block);
    auto paramsIn=block->getArguments();
    mlir::Value parameter;
    if (spec.capturesScalar()) {
      parameter=paramsIn.back();
      paramsIn=paramsIn.drop_back();
    }
    mlir::Value dst=paramsIn.back();
    if (s.op==T::Contract) {
      emitContract(b,loc,s,paramsIn[0],paramsIn[1],dst);
      mlir::func::ReturnOp::create(b,loc);
      continue;
    }
    if (s.op==T::SwapAxes) {
      llvm::SmallVector<int64_t> perm;
      for (unsigned i=0;i<rank;++i) perm.push_back(i);
      std::swap(perm[s.axis],perm[s.axis2]);
      mlir::linalg::TransposeOp::create(b,loc,block->getArgument(0),dst,perm);
      mlir::func::ReturnOp::create(b,loc);
      continue;
    }
    if (s.op==T::ReshapeLike) {
      // Both checked allocations are contiguous, with equal cardinality.
      // Only their temporary descriptors collapse; the result keeps Y's axes.
      auto flatten=[&](mlir::Value value, unsigned n) -> mlir::Value {
        if (n==1) return value;
        mlir::ReassociationIndices group;
        for (unsigned i=0;i<n;++i) group.push_back(i);
        return mlir::memref::CollapseShapeOp::create(b,loc,value,
            llvm::ArrayRef<mlir::ReassociationIndices>(group)).getResult();
      };
      auto input=flatten(block->getArgument(0),s.rank);
      auto output=flatten(dst,rank);
      mlir::linalg::CopyOp::create(b,loc,mlir::ValueRange{input},mlir::ValueRange{output});
      mlir::func::ReturnOp::create(b,loc);
      continue;
    }
    const auto args=paramsIn.drop_back();
    llvm::SmallVector<mlir::Value> inputs(args.begin(),args.end());
    bool reverse=spec.projectedLhs;
    mlir::Value gain;
    if (pair) {
      if (s.bridged()) inputs.pop_back(); // W is first used inside the run.
      auto producers=fusedArithmetic(spec);
      producers.pop_back(); // The sink below owns the final map or reduction.
      for (auto [i,op]:llvm::enumerate(producers)) {
        // Keep the virtual edge at DPS input 0 even for X-P or Y/P.
        // Arithmetic order lives in the scalar region, not the map list.
        auto p=mapProducer(b,loc,s,i==0,op,args.front(),inputs,reverse,gain,
                           i && spec.operands(i-1)==MapInputs::PW);
        inputs={p};
        if (s.mappedSum() && i+1==producers.size()) break;
        auto order=spec.operands(i);
        reverse=order==MapInputs::XP || order==MapInputs::YP;
        gain=order==MapInputs::PS ? parameter : mlir::Value{};
        if (order==MapInputs::PW)
          inputs.push_back(args[2]);
        else if (!gain && order!=MapInputs::PP) {
          const bool rhs=order==MapInputs::PY || order==MapInputs::YP;
          inputs.push_back(args[rhs!=spec.projectedLhs ? 1 : 0]);
        }
      }
    }
    if (reduction(s)) {
      auto identity=mlir::arith::ConstantOp::create(
          b,loc,b.getF32FloatAttr(maximum(s) ? -std::numeric_limits<float>::infinity() : 0.0F));
      auto fill=mlir::linalg::FillOp::create(b,loc,mlir::ValueRange{identity},mlir::ValueRange{dst});
      if (pair) dst=fill->getResult(0);
    }
    // A full sum visits input axes in row-major order.
    unsigned loops=rank+(reduction(s) ? (full(s) ? s.rank : 1) : 0);
    llvm::SmallVector<It> iters(loops,It::parallel);
    for (unsigned i=rank;i<loops;++i) iters[i]=It::reduction;
    llvm::SmallVector<mlir::AffineMap> maps;
    auto map=[&](unsigned n,auto index) {
      llvm::SmallVector<mlir::AffineExpr> exprs;
      for(unsigned i=0;i<n;++i) exprs.push_back(b.getAffineDimExpr(index(i)));
      maps.push_back(mlir::AffineMap::get(loops,0,exprs,ctx));
    };
    unsigned free=0;
    if (!take) map(s.rank,[&](unsigned i) -> unsigned {
      if(s.op==T::Broadcast) return i+s.axis;
      if(reduction(s) && !full(s) && i==s.axis) return rank;
      return free++;
    });
    if (pair && inputs.size()==2) maps.push_back(maps.front());
    if (second && !pair) map(s.rhs_rank,[&](unsigned i) -> unsigned {
      if (s.projected()) return i+s.axis;
      return i;
    });
    // True/false operands and output have the same identity maps.
    for (unsigned i=0;i<(choose ? 3u : 1u);++i)
      map(rank,[](unsigned axis) {return axis;});
    auto generic=mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange(results),
        mlir::ValueRange(inputs),mlir::ValueRange{dst},maps,iters,"","",
        [&](mlir::OpBuilder &at,mlir::Location l,mlir::ValueRange args) {
          // A consumed value appears exactly once: the old element of outs.
          // For x*x both inputs are that element, never a second alias.
          mlir::Value z=take ? args.back() : args.front();
          auto rhs=[&] { return self ? args.back() : args[take ? 0 : 1]; };
          switch(s.op) {
          case T::ScalarSub:
          case T::ScalarDiv:
          case T::ScalarSqrt:
          case T::Contract:
          case T::ContractIterate:
          case T::SlicedContractIterate:
          case T::TensorIterate:
          case T::ScalarIterate:
          case T::ScalarExp: llvm_unreachable("scalar arithmetic is not a tensor indexing map");
          case T::SelectCmp: {
            using P=mlir::arith::CmpFPredicate;
            constexpr P predicates[]{P::OLT,P::OLE,P::OEQ,P::UNE,P::OGT,P::OGE};
            auto pred=mlir::arith::CmpFOp::create(at,l,predicates[s.axis],z,rhs());
            z=mlir::arith::SelectOp::create(at,l,pred,args[2],args[3]);
            break;
          }
          case T::Add:
          case T::Sub:
          case T::Div:
          case T::Mul: z=mapElement(s.op,at,l,z,rhs()); break;
          case T::MapPair:
          case T::ProjectedMapPair: {
            auto other=gain ? gain : inputs.size()==1 ? z : args[1];
            auto op=static_cast<T>(s.axis);
            z=reverse ? mapElement(op,at,l,other,z) : mapElement(op,at,l,z,other);
            break;
          }
          case T::Exp: z=mlir::math::ExpOp::create(at,l,z); break;
          case T::Max:
          case T::MaxAxis:
            z=mlir::arith::MaximumFOp::create(at,l,args.back(),z);
            break;
          case T::Sqrt: z=mlir::math::SqrtOp::create(at,l,z); break;
          case T::Sum:
          case T::SumAxis:
          case T::MappedSum:
          case T::MappedSumAxis:
          case T::ProjectedMappedSum:
          case T::BridgedMappedSum:
          case T::ProjectedMappedSumAxis:
          case T::BridgedMappedSumAxis:
          case T::SwapAxes:
          case T::ReshapeLike:
          case T::Broadcast: break;
          }
          if (reduction(s) && !maximum(s)) z=mlir::arith::AddFOp::create(at,l,args.back(),z);
          mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{z});
        });
    mlir::func::ReturnOp::create(b,loc,generic->getResults());
  }
  return true;
}

namespace {
bool strictBinary(mlir::Operation *op,T code) {
  namespace ar=mlir::arith;
  if (auto add=mlir::dyn_cast<ar::AddFOp>(op))
    return code==T::Add && add.getFastmath()==ar::FastMathFlags::none;
  if (auto sub=mlir::dyn_cast<ar::SubFOp>(op))
    return code==T::Sub && sub.getFastmath()==ar::FastMathFlags::none;
  if (auto mul=mlir::dyn_cast<ar::MulFOp>(op))
    return code==T::Mul && mul.getFastmath()==ar::FastMathFlags::none;
  if (auto div=mlir::dyn_cast<ar::DivFOp>(op))
    return code==T::Div && div.getFastmath()==ar::FastMathFlags::none;
  return false;
}

// The checked source operand still reaches the leaf. Only the selected
// private copy may see a constant; the ABI prologue checks it before use.
// At this point replay has proved exactly one carried loop, no implicit
// outer state and (for dense values) the identity-indexed Linalg domain.
static bool unrollIteration(mlir::func::FuncOp fn,const Recipe &r) {
  using namespace mlir;
  SmallVector<scf::ForOp> loops;
  fn.walk([&](scf::ForOp loop){loops.push_back(loop);});
  if (loops.size()!=1 || r.steps.empty() || !r.unrolled ||
      r.unrolled>maxUnrolledIterations) return false;
  auto loop=loops.front();
  auto *scope=loop->getBlock();
  const bool dense=Sig(r.spec).tensorIterationValid();
  auto invariant=fn.getArgument(dense ? 2 : 1);
  if (loop.getUpperBound()!=fn.getArgument(dense ? 3 : 2) || loop.getInitArgs().size()!=1)
    return false;
  Value state=loop.getInitArgs().front();
  OpBuilder b(loop);
  loop.getUpperBoundMutable().set(
      arith::ConstantOp::create(b,loop.getLoc(),b.getI64IntegerAttr(r.unrolled)).getResult());
  if (failed(loopUnrollFull(loop))) return false;

  // Check every use, not just the number of cloned operations. The same
  // invariant and the previous rounded yield are the only two live-ins.
  SmallVector<Operation *> ops;
  for (auto &op:scope->without_terminator()) {
    if (isa<arith::ConstantOp>(op) && op.getResult(0).getType().isInteger(64)) continue;
    ops.push_back(&op);
  }
  if (ops.size()!=r.unrolled*r.steps.size()) return false;
  auto *yield=scope->getTerminator();
  if (yield->getNumOperands()!=1 || !(dense ? isa<linalg::YieldOp>(yield) : isa<func::ReturnOp>(yield)))
    return false;
  unsigned next=0;
  for (unsigned i=0;i<r.unrolled;++i) {
    SmallVector<Value> values{Value{},state,invariant};
    for (const auto &s:r.steps) {
      auto *op=ops[next++];
      if (!strictBinary(op,*binaryMap(s.kind)) ||
          op->getOperand(0)!=values[s.lhs] || op->getOperand(1)!=values[s.rhs]) return false;
      values.push_back(op->getResult(0));
    }
    state=values.back();
  }
  return yield->getOperand(0)==state;
}

// Check the exact f32 dataflow both in the bufferized Linalg payload and
// again against actual loads/stores in SCF. Counting operations alone would
// miss skipped rounded values, reordered x/y or a wrong fold recurrence.
bool orderedArithmetic(const Recipe &recipe, llvm::ArrayRef<mlir::Operation *> ops,
                       mlir::Value x, mlir::Value y, mlir::Value acc, mlir::Value result,
                       mlir::Value scalar, mlir::Value w) {
  auto codes=fusedArithmetic(recipe);
  if (!validOperands(recipe) || ops.size()!=codes.size()) return false;
  mlir::Value prev;
  for (auto [i,op]:llvm::enumerate(ops)) {
    auto [left,right]=sourceOperands(recipe,i,x,y,prev,i+1==codes.size() ? acc : mlir::Value{},scalar,w);
    if (!strictBinary(op,codes[i]) || !op->getResult(0).getType().isF32() ||
        op->getOperand(0)!=left || op->getOperand(1)!=right) return false;
    prev=op->getResult(0);
  }
  return prev==result;
}

// Keep all source-bound generics until outline transport and exact replay.
// Fuse sink-first; no intermediate result may survive as a second output.
bool fuseAdjacentMap(mlir::ModuleOp module, const Recipe &recipe) {
  using Generic=mlir::linalg::GenericOp;
  Sig s(recipe.spec);
  auto fn=module.lookupSymbol<mlir::func::FuncOp>(name(recipe));
  if (!fn || !llvm::hasSingleElement(fn.getBody())) return false;
  auto ops=llvm::to_vector(fn.front().getOps<Generic>());
  if (ops.size()!=recipe.prefix.size()+2) return false;
  auto consumer=ops.pop_back_val();
  auto maps=consumer.getIndexingMapsArray();
  auto iters=consumer.getIteratorTypesArray();
  if (maps.size()<2 || maps.size()>3 || (maps.size()==3 && maps[0]!=maps[1])) return false;
  const auto projected=fusedMaps(s,maps[0],maps.back());
  mlir::IRRewriter rewriter(fn.getContext());
  while (!ops.empty()) {
    auto producer=ops.pop_back_val();
    if (consumer.getInputs().empty() || consumer->getNumResults()!=1) return false;
    // The first edge remains virtual until the final fusion. All other
    // operands must propagate in order with the same dense indexing.
    auto expected=llvm::to_vector(producer.getInputs());
    for (auto extra:consumer.getInputs().drop_front()) expected.push_back(extra);
    llvm::SmallVector<mlir::AffineMap> expectedMaps(expected.size(),maps.front());
    // Y is physically smaller only on the last (root) fusion, not
    // on intervening edges which may repeat the original X.
    if (s.projectedFusion() && ops.empty()) {
      if (expected.size()<2 || expected[1]!=fn.getArgument(1)) return false;
      expectedMaps[1]=projected[1];
    }
    // W enters at one interior producer. Every later composition
    // must keep its slice of the original (not the folded) axes.
    if (s.bridged())
      for (auto [i,arg]:llvm::enumerate(expected))
        if (arg==fn.getArgument(2)) expectedMaps[i]=projected[2];
    expectedMaps.push_back(maps.back());
    auto *edge=consumer.getDpsInputOperand(0);
    if (edge->get().getDefiningOp()!=producer || !edge->get().hasOneUse() ||
        !mlir::linalg::areElementwiseOpsFusable(edge)) return false;
    rewriter.setInsertionPoint(consumer);
    auto result=mlir::linalg::fuseElementwiseOps(rewriter,edge);
    if (mlir::failed(result) || !result->fusedOp || result->replacements.size()!=1) return false;
    auto next=mlir::dyn_cast<Generic>(result->fusedOp);
    if (!next || next->getNumResults()!=1 ||
        result->replacements.lookup(consumer->getResult(0))!=next->getResult(0) ||
        !llvm::equal(next.getInputs(),expected) ||
        !llvm::equal(next.getOutputs(),consumer.getOutputs()) ||
        next.getIteratorTypesArray()!=iters ||
        next.getIndexingMapsArray()!=expectedMaps) return false;
    rewriter.replaceOp(consumer,next->getResults());
    if (!producer->use_empty()) return false;
    rewriter.eraseOp(producer);
    consumer=next;
  }

  if (!recipe.tail.empty() && !s.bridged()) {
    // A repeated root operand is the same immutable SSA value and map,
    // not a noalias assertion. Let Linalg coalesce those inputs before
    // One-Shot; require exactly one load per formal root input.
    // replaceOp erased the previous insertion anchor. Attach to the new sink.
    rewriter.setInsertionPoint(consumer);
    auto unique=mlir::linalg::deduplicateOperandsAndRemoveDeadResults(
        rewriter,consumer,/*removeOutputs=*/false);
    if (mlir::failed(unique) || unique->getInputs().size()!=2 ||
        unique->getInputs()[0]!=fn.getArgument(0) || unique->getInputs()[1]!=fn.getArgument(1) ||
        unique->getIndexingMapsArray()!=projected || unique->getIteratorTypesArray()!=iters)
      return false;
  }

  // One-Shot sees only this isolated tensor function. No alias promises
  // between read arguments (x*x is valid); only the destination argument is written.
  auto next=std::next(fn->getIterator());
  mlir::OwningOpRef<mlir::ModuleOp> island=mlir::ModuleOp::create(fn.getLoc());
  fn->moveBefore(island->getBody(),island->getBody()->end());
  if (mlir::failed(mlir::verify(*island))) return false;
  mlir::bufferization::OneShotBufferizationOptions opts;
  opts.allowUnknownOps=false;
  opts.bufferizeFunctionBoundaries=true;
  opts.setFunctionBoundaryTypeConversion(mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
  mlir::bufferization::BufferizationState state;
  mlir::bufferization::BufferizationStatistics stats;
  if (mlir::failed(mlir::bufferization::runOneShotModuleBufferize(*island,opts,state,&stats)) ||
      stats.numBufferAlloc || stats.numBufferDealloc || stats.numTensorOutOfPlace ||
      mlir::failed(mlir::verify(*island)) || !llvm::hasSingleElement(*island->getBody())) return false;
  fn=island->lookupSymbol<mlir::func::FuncOp>(name(recipe));
  const unsigned n=s.bridged() ? 3 : 2;
  if (!fn || !llvm::hasSingleElement(fn.getBody()) || fn.getNumArguments()!=n+1+recipe.capturesScalar() ||
      (recipe.capturesScalar() && !fn.getArgument(n+1).getType().isF32())) return false;
  mlir::OpBuilder b(fn.getContext());
  for (unsigned i=0;i<=n;++i) {
    const auto rank=i==0 ? s.rank : i==1 ? s.rhs_rank : i==n ? outputRank(s) : s.extra_rank;
    llvm::SmallVector<int64_t> shape(rank,mlir::ShapedType::kDynamic);
    auto attrs=fn.getArgAttrDict(i);
    if (fn.getArgument(i).getType()!=mlir::MemRefType::get(shape,b.getF32Type()) ||
        (attrs && !attrs.empty())) return false;
  }
  // Only a reduction may initialize and read dst.
  auto &entry=fn.front();
  auto dst=fn.getArgument(n);
  if (std::distance(entry.begin(),entry.end())!=(s.mappedSum() ? 4 : 2)) return false;
  auto candidate=entry.begin();
  if (s.mappedSum()) {
    auto zero=mlir::dyn_cast<mlir::arith::ConstantOp>(*candidate++);
    auto attr=zero ? mlir::dyn_cast<mlir::FloatAttr>(zero.getValue()) : mlir::FloatAttr{};
    auto fill=mlir::dyn_cast<mlir::linalg::FillOp>(*candidate++);
    if (!attr || !attr.getValue().isZero() || attr.getValue().isNegative() ||
        !fill || fill->getOperand(0)!=zero.getResult() || fill->getOperand(1)!=dst)
      return false;
  }
  auto fused=mlir::dyn_cast<Generic>(*candidate);
  auto *ret=entry.getTerminator();
  if (!fused || fused.getInputs().size()!=n || fused.getOutputs().size()!=1 ||
      !llvm::equal(fused.getInputs(),fn.front().getArguments().take_front(n)) ||
      fused->getOperand(n)!=dst || fused.getIteratorTypesArray()!=iters ||
      fused.getIndexingMapsArray()!=projected ||
      !mlir::isa<mlir::func::ReturnOp>(ret) || ret->getNumOperands()!=1 || ret->getOperand(0)!=dst)
    return false;
  auto &bb=fused.getRegion().front();
  llvm::SmallVector<mlir::Operation *> body;
  for (auto &op:bb.without_terminator()) body.push_back(&op);
  if (bb.getNumArguments()!=n+1 || bb.getTerminator()->getNumOperands()!=1 ||
      !orderedArithmetic(recipe,body,bb.getArgument(0),bb.getArgument(1),
                         s.mappedSum() ? bb.getArgument(n) : mlir::Value{},
                         bb.getTerminator()->getOperand(0),
                         recipe.capturesScalar() ? fn.getArgument(n+1) : mlir::Value{},
                         s.bridged() ? bb.getArgument(2) : mlir::Value{}))
    return false;
  ret->setOperands({});
  fn.setType(b.getFunctionType(fn.getArgumentTypes(),{}));
  fn->moveBefore(module.getBody(),next);
  return true;
}

// The issuer already proved a unique direct buffer destination and strict
// scalar SSA. On that body alone, move K back to its input position: each
// output still visits +0, k=0, ..., k=K-1. The separate fill does not move.
bool interchangeMappedAxis(mlir::func::FuncOp fn,const Recipe &recipe) {
  if (!inputOrderEligible(recipe)) return false;
  Sig s(recipe.spec);
  auto generics=fn.front().getOps<mlir::linalg::GenericOp>();
  if (!llvm::hasSingleElement(generics)) return false;
  auto *ctx=fn.getContext();
  mlir::IRRewriter b(ctx);
  llvm::SmallVector<unsigned> permutation;
  llvm::SmallVector<mlir::AffineExpr> output;
  llvm::SmallVector<mlir::Attribute> iters;
  using It=mlir::utils::IteratorType;
  for (unsigned i=0;i<s.rank;++i) {
    permutation.push_back(i==s.axis ? s.rank-1 : i-unsigned(i>s.axis));
    if (i!=s.axis) output.push_back(b.getAffineDimExpr(i));
    iters.push_back(mlir::linalg::IteratorTypeAttr::get(ctx,i==s.axis ? It::reduction : It::parallel));
  }
  // Specify postconditions separately from the upstream permutation. Y may
  // cover just a slice of X's dimensions. The scalar stays a capture.
  mlir::OwningOpRef<mlir::func::FuncOp> reference=fn.clone();
  auto expected=*reference->front().getOps<mlir::linalg::GenericOp>().begin();
  auto x=b.getMultiDimIdentityMap(s.rank);
  expected.setIndexingMapsAttr(b.getAffineMapArrayAttr(
      fusedMaps(s,x,mlir::AffineMap::get(s.rank,0,output,ctx))));
  expected.setIteratorTypesAttr(b.getArrayAttr(iters));
  return mlir::succeeded(mlir::linalg::interchangeGenericOp(b,*generics.begin(),permutation)) &&
         mlir::OperationEquivalence::isEquivalentTo(fn,*reference,mlir::OperationEquivalence::IgnoreLocations);
}

} // namespace

// Recover the fused computation from the actual memory accesses after
// Linalg lowering. A pointwise chain must not read its fresh destination.
// A fold must initialize and visit it in the original per-output order.
bool detail::orderedMappedLoops(mlir::func::FuncOp fn, const Recipe &recipe, bool inputOrder) {
  namespace mem=mlir::memref;
  namespace ar=mlir::arith;
  Sig s(recipe.spec);
  if (!s.fusedMap() || (inputOrder && !inputOrderEligible(recipe))) return false;
  llvm::SmallVector<mem::LoadOp> loads;
  llvm::SmallVector<mem::StoreOp> stores;
  llvm::SmallVector<mlir::Operation *> body;
  auto walked=fn.walk([&](mlir::Operation *op){
    if (auto load=mlir::dyn_cast<mem::LoadOp>(op)) loads.push_back(load);
    else if (auto store=mlir::dyn_cast<mem::StoreOp>(op)) stores.push_back(store);
    else if (mlir::isa<ar::AddFOp,ar::SubFOp,ar::MulFOp,ar::DivFOp>(op)) body.push_back(op);
    // The walk checks nested effects individually, not via their containers.
    else if (!mlir::isa<mlir::func::FuncOp,mlir::scf::ForOp>(op) && !mlir::isMemoryEffectFree(op))
      return mlir::WalkResult::interrupt();
    return mlir::WalkResult::advance();
  });
  const unsigned n=s.bridged() ? 3 : 2;
  if (walked.wasInterrupted() || fn.getNumArguments()!=n+1+recipe.capturesScalar() ||
      (recipe.capturesScalar() && !fn.getArgument(n+1).getType().isF32()) ||
      stores.size()!=(s.mapPair() ? 1u : 2u) || loads.size()!=n+s.mappedSum()) return false;
  auto write=stores.back();
  auto dst=fn.getArgument(n);
  auto x=loads[0], y=loads[1];
  const unsigned offset=s.projectedFusion() ? s.projection_axis : 0;
  if (write.getMemRef()!=dst || x.getMemRef()!=fn.getArgument(0) ||
      y.getMemRef()!=fn.getArgument(1) || x.getIndices().size()!=s.rank ||
      y.getIndices()!=x.getIndices().slice(offset,s.rhs_rank) ||
      (s.bridged() && (loads[2].getMemRef()!=fn.getArgument(2) ||
        loads[2].getIndices()!=x.getIndices().slice(s.projection_axis,s.extra_rank))) ||
      !orderedArithmetic(recipe,body,x.getResult(),y.getResult(),
                         s.mappedSum() ? loads.back().getResult() : mlir::Value{},
                         write.getValue(),recipe.capturesScalar() ? fn.getArgument(n+1) : mlir::Value{},
                         s.bridged() ? loads[2].getResult() : mlir::Value{}))
    return false;
  const unsigned rank=outputRank(s);
  if (write.getIndices().size()!=rank) return false;
  mlir::Operation *fillRoot=nullptr;
  if (s.mappedSum()) {
    auto init=stores.front();
    auto acc=loads.back();
    if (init.getMemRef()!=dst || acc.getMemRef()!=dst || acc.getIndices()!=write.getIndices() ||
        acc->getParentOp()!=write->getParentOp()) return false;
    // A second store is not sufficient: resetting the accumulator INSIDE
    // the reduction produces the last element, not the ordered sum. Require
    // the separate positive-zero fill of the entire checked destination.
    auto zero=init.getValue().getDefiningOp<ar::ConstantFloatOp>();
    if (!zero || !zero.value().isPosZero() || init.getIndices().size()!=rank) return false;
    fillRoot=init.getOperation();
    mlir::Operation *fillParent=fn;
    for (auto [i,index]:llvm::enumerate(init.getIndices())) {
      auto iv=mlir::dyn_cast<mlir::BlockArgument>(index);
      auto loop=iv ? mlir::dyn_cast<mlir::scf::ForOp>(iv.getOwner()->getParentOp()) : mlir::scf::ForOp{};
      if (!loop || loop->getParentOp()!=fillParent || loop.getInductionVar()!=iv) return false;
      auto start=loop.getLowerBound().getDefiningOp<ar::ConstantIndexOp>();
      auto step=loop.getStep().getDefiningOp<ar::ConstantIndexOp>();
      auto end=loop.getUpperBound().getDefiningOp<mem::DimOp>();
      if (!start || start.value()!=0 || !step || step.value()!=1 || !end ||
          end.getSource()!=dst || end.getConstantIndex()!=int64_t(i)) return false;
      if (!i) fillRoot=loop;
      fillParent=loop;
    }
    if (init->getParentOp()!=fillParent) return false;
  }
  mlir::Operation *parent=fn;
  for (unsigned i=0;i<s.rank;++i) {
    const unsigned axis=(inputOrder || s.mapPair() || full(s)) ? i :
        i==rank ? s.axis : i+unsigned(i>=s.axis);
    // Input order removes physical K from the output coordinates. A full
    // fold has rank 0 and no output IV. Default order still uses free IVs first.
    const unsigned out=inputOrder ? (axis==s.axis ? rank : axis-unsigned(axis>s.axis)) : i;
    auto iv=mlir::dyn_cast<mlir::BlockArgument>(x.getIndices()[axis]);
    auto loop=iv ? mlir::dyn_cast<mlir::scf::ForOp>(iv.getOwner()->getParentOp()) : mlir::scf::ForOp{};
    if (!loop || loop->getParentOp()!=parent || loop.getInductionVar()!=iv ||
        (out<rank && write.getIndices()[out]!=iv)) return false;
    if (!i && fillRoot && (fillRoot->getBlock()!=loop->getBlock() || fillRoot==loop.getOperation() ||
               !fillRoot->isBeforeInBlock(loop.getOperation()))) return false;
    auto start=loop.getLowerBound().getDefiningOp<ar::ConstantIndexOp>();
    auto step=loop.getStep().getDefiningOp<ar::ConstantIndexOp>();
    auto end=loop.getUpperBound().getDefiningOp<mem::DimOp>();
    if (!start || start.value()!=0 || !step || step.value()!=1 || !end) return false;
    // Linalg can pick any operand that carries this loop dimension. The
    // smaller descriptor only supplies axes inside the checked projection.
    auto bound=[&](mlir::Value source,unsigned dim) {
      return end.getSource()==source && end.getConstantIndex()==int64_t(dim);
    };
    if (!bound(x.getMemRef(),axis) && !(out<rank && bound(dst,out)) &&
        !(axis>=offset && axis-offset<s.rhs_rank && bound(y.getMemRef(),axis-offset)) &&
        !(s.bridged() && axis>=s.projection_axis && axis-s.projection_axis<s.extra_rank &&
          bound(loads[2].getMemRef(),axis-s.projection_axis)))
      return false;
    parent=loop;
  }
  return llvm::all_of(loads,[&](auto op){return op->getParentOp()==parent;}) &&
         write->getParentOp()==parent &&
         llvm::all_of(body,[&](auto *op){return op->getParentOp()==parent;});
}

namespace {
using List=llvm::SmallVector<llvm::Value *>;
// The checked session passes contiguous, nonempty storage. Materialize
// upstream's expanded identity-memref ABI. No LLVM noalias or alignment
// promise is inferred from different source descriptor identities.
void expand(llvm::IRBuilder<> &b, List &args, llvm::Value *ptr, const List &dims) {
  args.append({ptr,ptr,b.getInt64(0)});
  args.append(dims);
  List strides(dims.size());
  llvm::Value *stride=b.getInt64(1);
  for (unsigned i=dims.size();i>0;--i) {
    strides[i-1]=stride;
    if (i>1) stride=b.CreateMul(stride,dims[i-1]);
  }
  args.append(strides);
}

// llvm.maximum can be vector-reduced even without fast-math flags. Preserve
// the ordered fold, including outer axes of a full reduction. Do not disable
// ordinary optimizations on other arithmetic or unrelated functions.
bool orderMaximum(llvm::Function &kernel, unsigned depth) {
  llvm::DominatorTree dom(kernel);
  llvm::LoopInfo loops(dom);
  llvm::IRBuilder<> b(kernel.getContext());
  unsigned folds=0;
  for(auto &block:kernel) for(auto &inst:block) {
    auto *call=llvm::dyn_cast<llvm::CallBase>(&inst);
    if (!call || call->getIntrinsicID()!=llvm::Intrinsic::maximum) continue;
    auto *loop=loops.getLoopFor(&block);
    for (unsigned i=0;i<depth;++i) {
      if (!loop) return false;
      auto &c=kernel.getContext();
      llvm::MDNode *props[] = {
        llvm::MDNode::get(c,{llvm::MDString::get(c,"llvm.loop.vectorize.enable"),
                             llvm::ConstantAsMetadata::get(b.getFalse())}),
        llvm::MDNode::get(c,{llvm::MDString::get(c,"llvm.loop.interleave.count"),
                             llvm::ConstantAsMetadata::get(b.getInt32(1))}),
        llvm::MDNode::get(c,llvm::MDString::get(c,"llvm.loop.unroll.disable"))};
      loop->setLoopID(llvm::makePostTransformationMetadata(c,loop->getLoopID(),{},props));
      loop=loop->getParentLoop();
    }
    ++folds;
  }
  return folds==1;
}

} // namespace

// Inspect the actual LLVM dataflow, not just the expected MLIR stages.
// The common module check below also rejects every fast-math permission.
bool detail::mappedArithmetic(llvm::Function &kernel,const Recipe &recipe,bool inputOrder) {
  using I=llvm::Instruction;
  Sig s(recipe.spec);
  if (!s.fusedMap() || (inputOrder && !inputOrderEligible(recipe))) return false;
  // Fresh vector<float> storage guarantees float alignment, not a wider
  // base or a wider promise on every contiguous element.
  constexpr unsigned alignment=alignof(float);
  for (auto &arg : kernel.args()) if (arg.getType()->isPointerTy()) {
    if (auto a=arg.getParamAlign(); a && a->value()>alignment) return false;
  }
  auto opcode=[](T op) -> unsigned {
    switch (op) {
    case T::Add: return I::FAdd;
    case T::Sub: return I::FSub;
    case T::Mul: return I::FMul;
    case T::Div: return I::FDiv;
    default: return 0;
    }
  };
  llvm::SmallVector<llvm::LoadInst *> loads;
  llvm::SmallVector<llvm::StoreInst *> stores;
  llvm::SmallVector<I *> body;
  // Dynamic memref.dim lowering spills the i64 extent arrays. Do not
  // mistake an integer access through a tensor pointer for such a spill.
  llvm::SmallPtrSet<const llvm::Value *,16> spills;
  for (auto &block : kernel) for (auto &inst : block) {
    if (auto *load=llvm::dyn_cast<llvm::LoadInst>(&inst)) {
      if (!load->isSimple()) return false;
      if (load->getType()->isFloatTy()) {
        if (load->getAlign().value()>alignment) return false;
        loads.push_back(load);
      } else if (!load->getType()->isIntegerTy(64) ||
               !spills.contains(llvm::getUnderlyingObject(load->getPointerOperand()))) return false;
    } else if (auto *store=llvm::dyn_cast<llvm::StoreInst>(&inst)) {
      if (!store->isSimple()) return false;
      if (store->getValueOperand()->getType()->isFloatTy()) {
        if (store->getAlign().value()>alignment) return false;
        stores.push_back(store);
      } else {
        auto *slot=llvm::dyn_cast<llvm::AllocaInst>(store->getPointerOperand());
        auto *type=slot ? llvm::dyn_cast<llvm::ArrayType>(slot->getAllocatedType()) : nullptr;
        if (!type || !type->getElementType()->isIntegerTy(64) ||
            store->getValueOperand()->getType()!=type || !spills.insert(slot).second) return false;
      }
    } else if (inst.mayReadOrWriteMemory() || llvm::isa<llvm::CallBase>(inst)) return false;
    else if (llvm::isa<llvm::FPMathOperator>(inst)) body.push_back(&inst);
  }
  auto codes=fusedArithmetic(recipe);
  const unsigned dst=s.bridged() ? 3 : 2;
  if (body.size()!=codes.size() || loads.size()!=dst+s.mappedSum() ||
      stores.size()!=(s.mapPair() ? 1u : 2u)) return false;

  llvm::DominatorTree dom(kernel);
  llvm::LoopInfo loops(dom);
  auto *inner=stores.back()->getParent();
  if (loops.getLoopDepth(inner)!=s.rank) return false;
  // All dense, projected and output descriptors precede an optional scalar.
  const unsigned xWidth=3+2*s.rank, yWidth=3+2*s.rhs_rank;
  const unsigned wWidth=s.bridged() ? 3+2*s.extra_rank : 0;
  if (kernel.arg_size()!=xWidth+yWidth+wWidth+3+2*outputRank(s)+recipe.capturesScalar()) return false;
  auto *scalar=recipe.capturesScalar() ? kernel.getArg(kernel.arg_size()-1) : nullptr;
  if (scalar && !scalar->getType()->isFloatTy()) return false;
  const unsigned aligned[]={1,xWidth+1,xWidth+yWidth+1,xWidth+yWidth+wWidth+1};
  // Check the pinned identity-memref offset for every load and store.
  // A projected RHS can omit the reduction IV. Default axis folds place
  // K last. Input order keeps K at its physical depth, so accumulator and
  // update use the remaining IVs. The separate fill never has a K loop.
  auto hasIndex=[&](llvm::Value *index, unsigned arg, llvm::BasicBlock *block) {
    using namespace llvm::PatternMatch;
    const unsigned rank=arg==0 ? s.rank : arg==1 ? s.rhs_rank : arg==dst ? outputRank(s) : s.extra_rank;
    const unsigned offset=(arg==1 && s.projectedFusion()) || (arg==2 && s.bridged())
                            ? s.projection_axis : 0;
    for (unsigned n=rank;n;--n) {
      const unsigned i=n-1, axis=offset+i;
      unsigned depth=axis+1; // LoopInfo depths are one-based.
      if (inputOrder) {
        if (arg==dst && block==inner && i>=s.axis) ++depth;
      } else if (arg<dst && s.mappedSum() && !full(s) && axis>=s.axis) {
        depth=axis==s.axis ? s.rank : axis;
      }
      auto *loop=loops.getLoopFor(block);
      if (!loop || loop->getLoopDepth()<depth) return false;
      while (loop->getLoopDepth()>depth) loop=loop->getParentLoop();
      auto *iv=loop->getCanonicalInductionVariable();
      llvm::Value *term=index;
      if (!iv || (i && !match(index,m_Add(m_Value(index),m_Value(term))))) return false;
      if (n==rank) {
        if (term!=iv) return false;
        continue;
      }
      llvm::Value *stride;
      if (!match(term,m_Mul(m_Specific(iv),m_Value(stride)))) return false;
      auto *field=llvm::dyn_cast<llvm::ExtractValueInst>(stride);
      if (!field || field->getNumIndices()!=2 || field->getIndices()[0]!=4 ||
          field->getIndices()[1]!=i ||
          llvm::FindInsertedValue(field->getAggregateOperand(),field->getIndices())!=
              kernel.getArg(aligned[arg]+2+rank+i)) return false;
    }
    return true;
  };
  auto from=[&](llvm::Value *ptr,unsigned arg,llvm::BasicBlock *block) {
    if (arg<dst || outputRank(s)) {
      auto *gep=llvm::dyn_cast<llvm::GetElementPtrInst>(ptr);
      if (!gep || !gep->getSourceElementType()->isFloatTy() || gep->getNumIndices()!=1) return false;
      if (!hasIndex(gep->getOperand(1),arg,block)) return false;
      ptr=gep->getPointerOperand();
    }
    auto *base=llvm::dyn_cast<llvm::ExtractValueInst>(ptr);
    return base && base->getNumIndices()==1 && base->getIndices()[0]==1 &&
           llvm::FindInsertedValue(base->getAggregateOperand(),base->getIndices())==
               kernel.getArg(aligned[arg]);
  };
  for (auto [i,load]:llvm::enumerate(loads))
    if (load->getParent()!=inner || !from(load->getPointerOperand(),i,inner)) return false;
  for (auto *store:stores)
    if (!from(store->getPointerOperand(),dst,store->getParent())) return false;
  if (s.mappedSum()) {
    auto *zero=llvm::dyn_cast<llvm::ConstantFP>(stores.front()->getValueOperand());
    if (!zero || !zero->getValueAPF().isPosZero() ||
        loops.getLoopDepth(stores.front()->getParent())!=outputRank(s)) return false;
  }
  if (!validOperands(recipe)) return false;
  llvm::Value *prev=nullptr;
  for (auto [i,op]:llvm::enumerate(body)) {
    auto [left,right]=sourceOperands<llvm::Value *>(recipe,i,loads[0],loads[1],prev,
                            s.mappedSum() && i+1==codes.size() ? loads.back() : nullptr,scalar,
                            s.bridged() ? loads[2] : nullptr);
    if (!op->getType()->isFloatTy() || op->getParent()!=inner || op->getOpcode()!=opcode(codes[i]) ||
        op->getOperand(0)!=left || op->getOperand(1)!=right) return false;
    prev=op;
  }
  return stores.back()->getValueOperand()==prev;
}

namespace {
// The packed access spans four lanes, but the storage contract only
// promises float alignment. Do not strengthen it for odd-length rows.
// MemRef descriptor scratch (integer sizes and strides) is not payload.
bool coordinateAccesses(llvm::Function &fn) {
  for (auto &arg:fn.args()) if (arg.getType()->isPointerTy()) {
    if (auto a=arg.getParamAlign(); a && a->value()>alignof(float)) return false;
  }
  auto *f32=llvm::Type::getFloatTy(fn.getContext());
  auto *packed=llvm::FixedVectorType::get(f32,4);
  unsigned loads[2]{},stores[2]{};
  auto account=[&](auto *op, llvm::Type *type, unsigned *counts) {
    if (!type->getScalarType()->isFloatTy()) return true;
    if ((type!=f32 && type!=packed) || !op->isSimple() ||
        op->getAlign().value()>alignof(float)) return false;
    ++counts[type==packed];
    return true;
  };
  for (auto &block:fn) for (auto &op:block) {
    if (auto *r=llvm::dyn_cast<llvm::LoadInst>(&op))
      if (!account(r,r->getType(),loads)) return false;
    if (auto *w=llvm::dyn_cast<llvm::StoreInst>(&op))
      if (!account(w,w->getValueOperand()->getType(),stores)) return false;
  }
  return loads[0]==1 && loads[1]==1 && stores[0]==1 && stores[1]==1;
}

bool dispatch(llvm::Module &m,const Recipes &recipes,bool sanitized,OutlineSchedule schedule) {
  const bool inputOrder=schedule==OutlineSchedule::Input;
  auto &ctx=m.getContext();
  llvm::IRBuilder<> b(ctx);
  auto i64=b.getInt64Ty();
  auto ptr=b.getPtrTy();
  auto type=llvm::FunctionType::get(b.getInt32Ty(),{i64,i64,ptr,ptr,ptr,ptr,ptr,b.getFloatTy(),ptr},false);
  auto *fn=llvm::Function::Create(type,llvm::GlobalValue::ExternalLinkage,"__matcore_strict_tensor_v2",m);
  auto block=[&](const char *label) {return llvm::BasicBlock::Create(ctx,label,fn);};
  auto *entry=block("entry"),*invalid=block("invalid");
  b.SetInsertPoint(invalid);
  b.CreateRet(b.getInt32(0));
  b.SetInsertPoint(entry);
  auto *select=b.CreateSwitch(fn->getArg(0),invalid);
  for(const auto &[spec,sites]:recipes) {
    Sig s(spec.spec);
    auto *kernel=m.getFunction(name(spec));
    if (!kernel || kernel->isDeclaration() ||
        !((s.scalarValid() || s.iterationValid()) ? kernel->getReturnType()->isFloatTy() : kernel->getReturnType()->isVoidTy()))
      return false;
    kernel->setLinkage(llvm::GlobalValue::InternalLinkage);
    if (schedule==OutlineSchedule::VectorizeIterate && s.tensorIterationValid() &&
        !coordinateAccesses(*kernel)) return false;
    if (s.fusedMap() && !detail::mappedArithmetic(*kernel,spec,inputOrder && inputOrderEligible(spec))) return false;
    if (maximum(s)) {
      if (!orderMaximum(*kernel,full(s)?s.rank:1)) return false;
      kernel->addFnAttr(llvm::Attribute::NoInline);
    }
    auto *check=block("check"),*apply=block("apply");
    for(auto site:sites) select->addCase(b.getInt64(site),check);
    b.SetInsertPoint(check);
    auto *valid=b.CreateICmpEQ(fn->getArg(1),b.getInt64(spec.spec));
    const bool take=spec.dst!=Destination::Fresh;
    const bool self=spec.dst==Destination::LastSelf;
    auto relation=[&](unsigned a,unsigned c,bool same) {
      auto *eq=b.CreateICmpEQ(fn->getArg(a),fn->getArg(c));
      valid=b.CreateAnd(valid,same ? eq : b.CreateNot(eq));
    };
    if (binary(s) || s.fusedMap()) {
      relation(2,4,take);
      if (s.rhs_rank) relation(3,4,self);
    }
    const bool choose=s.op==T::SelectCmp;
    auto *extra=fn->getArg(8);
    const bool whole=s.contractIterationValid();
    if (!whole)
      valid=b.CreateAnd(valid,(choose || s.bridged()) ? b.CreateIsNotNull(extra) : b.CreateIsNull(extra));
    if (s.iterationValid()) {
      // The issuer and Session agree that only this tag uses x_dims as
      // a pointer to one checked u64 trip count. No descriptor expansion.
      for (unsigned i : {2u,4u,5u}) valid=b.CreateAnd(valid,b.CreateIsNotNull(fn->getArg(i)));
      for (unsigned i : {3u,6u}) valid=b.CreateAnd(valid,b.CreateIsNull(fn->getArg(i)));
    }
    if (s.tensorIterationValid() || whole) {
      // y_dims is a single checked count, never a second array of
      // extents. Derive the field or square matrix from the state shape.
      for (unsigned i : {2u,4u,5u,6u}) valid=b.CreateAnd(valid,b.CreateIsNotNull(fn->getArg(i)));
      valid=b.CreateAnd(valid,s.rhs_rank ? b.CreateIsNotNull(fn->getArg(3)) : b.CreateIsNull(fn->getArg(3)));
      relation(2,4,false);
      if (s.rhs_rank) relation(3,4,false); // x and y may coincide; neither is scratch.
    }
    llvm::Value *trips=nullptr,*scratch=nullptr;
    if (whole) {
      // Zero and empty bypass the leaf in Session. One trip needs no
      // second allocation: the alternate descriptor is never consumed.
      auto *read=block("count"), *pick=block("buffers"), *pair=block("scratch");
      b.CreateCondBr(valid,read,invalid);
      b.SetInsertPoint(read);
      trips=b.CreateLoad(i64,fn->getArg(6));
      auto *single=b.CreateICmpEQ(trips,b.getInt64(1));
      auto *layout=b.CreateICmpEQ(single,b.CreateIsNull(extra));
      b.CreateCondBr(b.CreateAnd(layout,b.CreateICmpSGT(trips,b.getInt64(0))),pick,invalid);
      b.SetInsertPoint(pick);
      b.CreateCondBr(single,apply,pair);
      b.SetInsertPoint(pair);
      auto slot=[&](unsigned i){return b.CreateLoad(ptr,b.CreateGEP(ptr,extra,b.getInt64(i)));};
      auto *spare=slot(2);
      auto *ok=b.CreateAnd(b.CreateIsNull(slot(0)),b.CreateIsNull(slot(1)));
      ok=b.CreateAnd(ok,b.CreateIsNotNull(spare));
      for (unsigned i : {2u,3u,4u}) ok=b.CreateAnd(ok,b.CreateICmpNE(spare,fn->getArg(i)));
      b.CreateCondBr(ok,apply,invalid);
      b.SetInsertPoint(apply);
      auto *selected=b.CreatePHI(ptr,2);
      selected->addIncoming(fn->getArg(4),pick);
      selected->addIncoming(spare,pair);
      scratch=selected;
    } else if (spec.unrolled) {
      if (!s.iterationValid() && !s.tensorIterationValid()) return false;
      auto *guard=block("literal");
      b.CreateCondBr(valid,guard,invalid);
      b.SetInsertPoint(guard);
      // The pointer was checked above. A mismatched count never reaches
      // the parameter expansion, payload or output, even for a shared body.
      trips=b.CreateLoad(i64,fn->getArg(s.iterationValid() ? 5 : 6));
      valid=b.CreateICmpEQ(trips,b.getInt64(spec.unrolled));
    }
    if (!whole) {
      b.CreateCondBr(valid,apply,invalid);
      b.SetInsertPoint(apply);
    }
    if (s.scalarValid() || s.iterationValid()) {
      // The private scalar adapter owns both slots. Keep actual arithmetic
      // in typed f32 SSA, with no descriptor or rank-zero tensor fiction.
      List operands{b.CreateLoad(b.getFloatTy(),fn->getArg(2))};
      if (scalarBinary(s) || s.iterationValid()) operands.push_back(fn->getArg(7));
      if (s.iterationValid()) operands.push_back(trips ? trips : b.CreateLoad(i64,fn->getArg(5)));
      if (kernel->arg_size()!=operands.size()) return false;
      b.CreateStore(b.CreateCall(kernel,operands),fn->getArg(4));
      b.CreateRet(b.getInt32(1));
      continue;
    }
    auto dimensions=[&](unsigned arg,unsigned rank) {
      List result;
      for (unsigned i=0;i<rank;++i)
        result.push_back(b.CreateLoad(i64,b.CreateGEP(i64,fn->getArg(arg),b.getInt64(i))));
      return result;
    };
    auto x=dimensions(5,s.rank);
    auto y=dimensions(6,(s.tensorIterationValid() || whole) ? 0 : s.rhs_rank);
    List args,dst;
    if (!take) expand(b,args,fn->getArg(2),x);
    if (whole) {
      auto *edge=s.axis ? x.back() : x.front();
      expand(b,args,fn->getArg(3),List{edge,edge});
    } else if (s.tensorIterationValid() && s.rhs_rank) expand(b,args,fn->getArg(3),x);
    if ((choose || s.op==T::Contract || binary(s) || s.fusedMap()) && !self) {
      if (s.rhs_rank) expand(b,args,fn->getArg(3),y);
      else args.push_back(fn->getArg(7));
    }
    if (s.bridged()) {
      // Extra slot zero is W, with shape proved against a contiguous
      // interval of the full inputs. Slot one must remain absent.
      auto *w=b.CreateLoad(ptr,extra);
      auto *unused=b.CreateLoad(ptr,b.CreateGEP(ptr,extra,b.getInt64(1)));
      auto *ready=block("project");
      auto *ok=b.CreateAnd(b.CreateIsNotNull(w),b.CreateIsNull(unused));
      b.CreateCondBr(b.CreateAnd(ok,b.CreateICmpNE(w,fn->getArg(4))),ready,invalid);
      b.SetInsertPoint(ready);
      List shape(x.begin()+s.projection_axis,x.begin()+s.projection_axis+s.extra_rank);
      expand(b,args,w,shape);
    } else if (choose) {
      // The checked adapter proved all four extents equal. These may be
      // repeated values; no read operands are asserted disjoint.
      for (unsigned i=0;i<2;++i)
        expand(b,args,b.CreateLoad(ptr,b.CreateGEP(ptr,extra,b.getInt64(i))),x);
    }
    if (s.op==T::Broadcast || s.op==T::ReshapeLike) dst=y;
    else if (s.op==T::SwapAxes) {
      dst=x;
      std::swap(dst[s.axis],dst[s.axis2]);
    }
    else if (!full(s)) {
      for(unsigned i=0;i<x.size();++i)
        if(!reduction(s) || s.axis!=i) dst.push_back(x[i]);
      if(s.op==T::Contract) for(unsigned i=0;i<y.size();++i)
        if (s.axis2!=i) dst.push_back(y[i]);
    }
    if (dst.size()!=outputRank(s)) return false;
    expand(b,args,fn->getArg(4),dst);
    if (whole) {
      // A slice site issues a single K-element spare, never a full
      // state. Singleton leading dimensions retain a common SCF type.
      List spare=x;
      if (s.slicedContractIterationValid())
        std::fill(spare.begin(),spare.end()-1,b.getInt64(1));
      expand(b,args,scratch,spare);
      args.push_back(trips);
    } else if (s.tensorIterationValid()) {
      if (!s.rhs_rank) args.push_back(fn->getArg(7));
      args.push_back(trips ? trips : b.CreateLoad(i64,fn->getArg(6)));
    }
    if (spec.capturesScalar()) args.push_back(fn->getArg(7));
    if (kernel->arg_size()!=args.size()) return false;
    for(unsigned i=0;i<args.size();++i)
      if(kernel->getArg(i)->getType()!=args[i]->getType()) return false;
    b.CreateCall(kernel,args);
    b.CreateRet(b.getInt32(1));
  }
  auto allowed=[&](llvm::Function &f) {
    if (f.getIntrinsicID()==llvm::Intrinsic::sqrt) return true;
    if (f.getIntrinsicID()==llvm::Intrinsic::maximum)
      return llvm::any_of(recipes,[](const auto &r){return maximum(Sig(r.first.spec));});
    return f.getIntrinsicID()==llvm::Intrinsic::exp &&
           llvm::any_of(recipes,[](const auto &r){return hostExp(Sig(r.first.spec));});
  };
  for(auto &f:m) {
    if(f.isDeclaration()) {
      if (!allowed(f)) return false;
      continue;
    }
    if (sanitized) f.addFnAttr(llvm::Attribute::SanitizeAddress);
    for(auto &block:f) for(auto &inst:block) {
      if(const auto *fp=llvm::dyn_cast<llvm::FPMathOperator>(&inst);fp && fp->getFastMathFlags().any())
        return false;
      if(auto *call=llvm::dyn_cast<llvm::CallBase>(&inst)) {
        auto *callee=call->getCalledFunction();
        if(!callee || (!callee->hasInternalLinkage() && !allowed(*callee)))
          return false;
      }
    }
  }
  return !llvm::verifyModule(m,&llvm::errs());
}
} // namespace

bool inputOrderEligible(const Recipe &recipe) {
  Sig s(recipe.spec);
  return recipe.dst==Destination::Fresh && s.valid() &&
         (s.op==T::MappedSumAxis || s.op==T::ProjectedMappedSumAxis ||
          s.op==T::BridgedMappedSumAxis) && s.axis+1<s.rank;
}

static std::optional<Sig> streamSignature(const Recipe &recipe) {
  if (recipe.dst!=Destination::Fresh || recipe.unrolled) return std::nullopt;
  const Sig issued(recipe.spec);
  if (issued.slicedContractIterationValid()) return std::nullopt;
  // An iteration signature has its own ABI (including a trip count).
  // Only the math *inside* the checked time loop is a dense contraction.
  const Sig dot=issued.contractIterationValid() ? transitionSignature(issued) : issued;
  if (dot.op!=T::Contract || !dot.valid() || dot.axis2+1>=dot.rhs_rank) return std::nullopt;
  return dot;
}

bool streamEligible(const Recipe &recipe) {
  return streamSignature(recipe).has_value();
}

// Precondition: the actual function has been paired with its strict
// structured body. Only swap K with the final, unit-stride RHS/output
// coordinate J. There is no cross-J dependence: the destination is fresh
// and reductions for distinct outputs never read each other's sums.
// Preserve the original +0 fill, inner arithmetic, and any outer time loop.
static bool streamColumns(mlir::func::FuncOp fn, const Recipe &recipe) {
  const auto dot=streamSignature(recipe);
  if (!dot) return false;
  const Sig s=*dot;
  const unsigned rank=outputRank(s), k=rank-1, j=rank;
  auto find=[](mlir::func::FuncOp f) {
    llvm::SmallVector<mlir::linalg::GenericOp> dots;
    f.walk([&](mlir::linalg::GenericOp dot){ dots.push_back(dot); });
    return dots.size()==1 ? dots.front() : mlir::linalg::GenericOp{};
  };
  mlir::OwningOpRef<mlir::func::FuncOp> reference=fn.clone();
  auto actual=find(fn), expected=find(*reference);
  if (!actual || !expected) return false;
  auto *ctx=fn.getContext();
  mlir::IRRewriter b(ctx);
  using It=mlir::utils::IteratorType;
  llvm::SmallVector<mlir::Attribute> iters;
  llvm::SmallVector<unsigned> permutation;
  for (unsigned i=0;i<=rank;++i) {
    iters.push_back(mlir::linalg::IteratorTypeAttr::get(ctx,i==k ? It::reduction : It::parallel));
    permutation.push_back(i);
  }
  std::swap(permutation[k],permutation[j]);

  // Independent postcondition: the last RHS coordinate and last output
  // coordinate are J. K indexes the selected operand axes and no output.
  // All other free coordinates retain lhs-then-rhs order.
  auto map=[&](unsigned n, unsigned axis, unsigned base, bool columns) {
    llvm::SmallVector<mlir::AffineExpr> indices;
    for (unsigned i=0;i<n;++i) {
      unsigned d=i==axis ? k : (columns && i+1==n) ? j : base+i-unsigned(i>axis);
      indices.push_back(b.getAffineDimExpr(d));
    }
    return mlir::AffineMap::get(rank+1,0,indices,ctx);
  };
  expected.setIndexingMapsAttr(b.getAffineMapArrayAttr({
      map(s.rank,s.axis,0,false),map(s.rhs_rank,s.axis2,s.rank-1,true),
      map(rank,rank,0,true)}));
  expected.setIteratorTypesAttr(b.getArrayAttr(iters));
  return mlir::succeeded(mlir::linalg::interchangeGenericOp(b,actual,permutation)) &&
         mlir::OperationEquivalence::isEquivalentTo(fn,*reference,mlir::OperationEquivalence::IgnoreLocations);
}

bool carryEligible(const Recipe &recipe) {
  Sig s(recipe.spec);
  if (recipe.dst!=Destination::Fresh) return false;
  if (s.contractIterationValid()) return true;
  return s.valid() && (s.op==T::Contract || s.op==T::SumAxis || (s.op==T::Sum && s.rank==1));
}

// Match physical axes against the already checked dense recipe. The sole
// reduction dimension follows all free dimensions in the iteration domain.
static bool carryFold(mlir::func::FuncOp fn, Sig s, std::string &error) {
  const unsigned k=outputRank(s);
  unsigned free=0;
  llvm::SmallVector<unsigned> lhs, rhs;
  for (unsigned i=0; i<s.rank; ++i) lhs.push_back(i==s.axis ? k : free++);
  if (s.op==T::Contract)
    for (unsigned i=0; i<s.rhs_rank; ++i) rhs.push_back(i==s.axis2 ? k : free++);
  return cpu_candidate::carryStrictReduction(fn,lhs,rhs,error);
}

static bool lowerLinalgLoops(mlir::ModuleOp module, bool expandMetadata=false) {
  mlir::PassManager loops(module.getContext());
  loops.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  if (expandMetadata) loops.addPass(mlir::memref::createExpandStridedMetadataPass());
  loops.addPass(mlir::createLowerAffinePass());
  return mlir::succeeded(loops.run(module));
}

// The source-paired outline fixes the full time loop and its exact rotation.
// Lift just the verified transition into the same three-port scope used for
// a standalone contraction. There is no new ABI or call at runtime. The
// matrix and seed can alias. The private allocation protocol guarantees a
// disjoint current destination, not pairwise noalias on the carried tuple.
static bool carryTransition(mlir::func::FuncOp fn, Sig s, std::string &error) {
  auto times=fn.front().getOps<mlir::scf::ForOp>();
  if (!llvm::hasSingleElement(times)) return false;
  auto time=*times.begin();
  auto args=time.getRegionIterArgs();
  if (args.size()!=3) return false;
  auto fixed=fn.getArgument(1), prev=args[0], dst=args[1];
  mlir::Value ports[]{s.axis ? prev : fixed,s.axis ? fixed : prev,dst};
  mlir::IRRewriter rw(fn.getContext());
  auto loc=time.getLoc();
  mlir::OwningOpRef<mlir::ModuleOp> isolated=mlir::ModuleOp::create(loc);
  auto step=mlir::func::FuncOp::create(loc,"transition",
      rw.getFunctionType({ports[0].getType(),ports[1].getType(),dst.getType()},{}));
  isolated->push_back(step);
  auto *entry=step.addEntryBlock();
  mlir::IRMapping mapping;
  mapping.map(ports,entry->getArguments());
  rw.setInsertionPointToStart(entry);
  // Clone the actual body, not a new contraction derived from its tag.
  for (auto &op:time.getBody()->without_terminator()) rw.clone(op,mapping);
  mlir::func::ReturnOp::create(rw,loc);
  if (mlir::failed(mlir::verify(*isolated)) || !lowerLinalgLoops(*isolated) ||
      !carryFold(step,transitionSignature(s),error)) return false;

  // Preserve the original init arguments, count and scf.yield. The checked
  // block writes a full result even for a length-zero reduction, never
  // seeding the accumulator from a previous trip's destination.
  auto *yield=time.getBody()->getTerminator();
  while (auto *op=yield->getPrevNode()) rw.eraseOp(op);
  rw.eraseOp(step.front().getTerminator());
  rw.inlineBlockBefore(&step.front(),yield,ports);
  return mlir::succeeded(mlir::verify(fn));
}

// Precondition: the paired right contraction has just passed the exact
// strict reduction matcher. The R-1 leading parallel IVs index only prev
// and dst, identically. Neither the invariant nor the reduction crosses
// those coordinates. Interchange this prefix with the time loop, leaving
// the original j/k nest, arithmetic, time bounds and rotation intact.
static bool sliceTransition(mlir::func::FuncOp fn, Sig s) {
  using namespace mlir;
  if (!s.slicedContractIterationValid()) return false;
  auto times=fn.front().getOps<scf::ForOp>();
  if (!llvm::hasSingleElement(times)) return false;
  auto time=*times.begin();
  if (!time->use_empty() || time.getRegionIterArgs().size()!=3) return false;
  auto prev=time.getRegionIterArgs()[0], dst=time.getRegionIterArgs()[1];
  SmallVector<Value> prefix;
  scf::ForOp outer, column=time;
  for (unsigned i=0;i<s.rank;++i) {
    auto level=column.getBody()->getOps<scf::ForOp>();
    if (!llvm::hasSingleElement(level)) return false;
    column=*level.begin();
    if (!column.getInitArgs().empty()) return false;
    if (!i) outer=column;
    if (i+1<s.rank) prefix.push_back(column.getInductionVar());
  }
  memref::LoadOp load;
  memref::StoreOp store;
  column.walk([&](memref::LoadOp op) { if (op.getMemRef()==prev) load=op; });
  column.walk([&](memref::StoreOp op) { if (op.getMemRef()==dst) store=op; });
  if (!load || !store || load.getIndices().size()!=s.rank || store.getIndices().size()!=s.rank)
    return false;
  for (auto [i,iv]:llvm::enumerate(prefix))
    if (load.getIndices()[i]!=iv || store.getIndices()[i]!=iv || !iv.hasNUses(2)) return false;

  IRRewriter rw(fn.getContext());
  auto loc=time.getLoc();
  rw.setInsertionPoint(time);
  auto zero=arith::ConstantOp::create(rw,loc,rw.getIndexAttr(0));
  auto one=arith::ConstantOp::create(rw,loc,rw.getIndexAttr(1));
  SmallVector<Value> lows(prefix.size(),zero), highs, steps(prefix.size(),one);
  for (unsigned i=0;i<prefix.size();++i)
    highs.push_back(memref::DimOp::create(rw,loc,fn.getArgument(0),i));
  auto nest=scf::buildLoopNest(rw,loc,lows,highs,steps);
  rw.moveOpBefore(time,nest.loops.back().getBody()->getTerminator());
  rw.setInsertionPoint(outer);

  // The private spare has shape [1,...,1,K]. Each role can rotate
  // independently; query that role's descriptor, not a guessed parity.
  // A singleton in the original state also has exactly coordinate zero.
  auto index=[&](auto op) {
    SmallVector<Value> indices;
    for (auto [i,loop]:llvm::enumerate(nest.loops)) {
      auto size=memref::DimOp::create(rw,loc,op.getMemRef(),i);
      auto single=arith::CmpIOp::create(rw,loc,arith::CmpIPredicate::eq,size,one);
      indices.push_back(arith::SelectOp::create(rw,loc,single,zero,loop.getInductionVar()));
    }
    indices.push_back(op.getIndices().back());
    rw.modifyOpInPlace(op,[&]{ op.getIndicesMutable().assign(indices); });
  };
  index(load);
  index(store);
  rw.moveOpBefore(column,outer);
  rw.eraseOp(outer);
  return succeeded(verify(fn));
}

cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp actual,const Recipes &recipes,bool sanitized,OutlineSchedule schedule) {
  cpu_candidate::GemmArtifactV1 a;
  auto fail=[&](const char *error) { a.error=error; return a; };
  const bool carry=schedule==OutlineSchedule::Carry;
  const bool stream=schedule==OutlineSchedule::StreamColumns;
  const bool slice=schedule==OutlineSchedule::SliceIterate;
  const bool inputOrder=schedule==OutlineSchedule::Input;
  const bool spatial=schedule==OutlineSchedule::VectorizeIterate;
  if (!carry && !slice && !stream && !inputOrder && !spatial && schedule!=OutlineSchedule::Default)
    return fail("unknown tensor outline schedule");
  auto *ctx=actual.getContext();
  if(recipes.empty() || mlir::failed(mlir::verify(actual))) return fail("invalid tensor outline");
  // The only producer is the native graph. Rebuild the prescribed structured
  // forms from checked signatures to reject disconnected or mutated bodies.
  mlir::OwningOpRef<mlir::ModuleOp> expected=mlir::ModuleOp::create(actual.getLoc());
  if (!seed(*expected,recipes,a.error) || cr::printModule(*expected)!=cr::printModule(actual))
    return fail("source tensor body differs from the strict indexing contract");
  for (const auto &[spec,sites] : recipes)
    for (auto site:sites) a.semantic_ir += "frontier="+std::to_string(site)+" signature="+spec.suffix()+"\n";
  a.structured_ir=cr::printModule(actual);
  // Time expansion is attached to individual recipes, not to the
  // traversal enum. A sibling can request it even when this site does not.
  const bool expands=llvm::any_of(recipes,[](const auto &r){return r.first.unrolled;});
  // A short-spare recipe is never executable under another schedule,
  // and slicing cannot quietly miss an ineligible recurrence.
  for (const auto &[recipe,sites] : recipes) {
    Sig s(recipe.spec);
    if (s.contractIterationValid()) {
      if (expands || inputOrder || spatial)
        return fail("tensor iteration with a field requires the default schedule or an eligible contraction schedule");
      if (s.slicedContractIterationValid()!=slice)
        return fail("whole-state iteration schedule or private spare mismatch");
    } else if ((slice || carry || stream) && (s.iterationValid() || s.tensorIterationValid())) {
      return fail("tensor iteration with a field requires the default schedule; only whole-state steps allow carry");
    } else if ((schedule!=OutlineSchedule::Default || expands) && s.tensorIterationValid() && s.rhs_rank) {
      return fail("tensor iteration with a field requires the default schedule");
    }
  }
  const bool paired=llvm::any_of(recipes,[](const auto &r){return Sig(r.first.spec).fusedMap();});
  // Neither alternate traversal grants a last-use destination or a
  // standalone broadcast projection. A projection folded into a map
  // chain has its own checked fused signature and a fresh destination.
  if (carry || inputOrder || spatial || slice || stream) {
    const bool incompatible=llvm::any_of(recipes,[](const auto &r) {
      return r.first.dst!=Destination::Fresh || Sig(r.first.spec).projected() || r.second.empty();
    });
    if (spatial && (paired || incompatible || expands))
      return fail("vectorize-iterate requires fresh standalone recipes and general trip counts");
    if (stream && (paired || incompatible || expands))
      return fail("stream-columns requires fresh standalone recipes and general trip counts");
    if (slice && (paired || incompatible || expands))
      return fail("slice-iterate requires fresh standalone recipes and general trip counts");
    if (carry && (paired || incompatible))
      return fail("carry-reductions requires fresh standalone recipes with source sites");
    if (inputOrder && incompatible)
      return fail("mapped sum input order requires fresh recipes without standalone projections");
  }
  if (paired) {
    mlir_bridge::registerBufferizedGemmHandoffDialectsV1(*ctx);
    for (const auto &r : recipes)
      if (Sig(r.first.spec).fusedMap() && !fuseAdjacentMap(actual,r.first))
        return fail("strict map fusion did not preserve indexing, arithmetic or the checked destination");
    if (mlir::failed(mlir::verify(actual))) return fail("invalid fused tensor outline");
  }
  a.bufferized_ir=paired ? cr::printModule(actual) : a.structured_ir;
  if (spatial) {
    bool changed=false;
    for (const auto &[recipe,sites] : recipes) {
      if (!Sig(recipe.spec).tensorIterationValid()) continue;
      auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(recipe));
      if (!fn || sites.empty()) return fail("missing dense iteration");
      if (!vectorizeCoordinates(fn,recipe,a.error)) return a;
      changed=true;
    }
    if (!changed || mlir::failed(mlir::verify(actual))) return fail("missing or invalid coordinate vectorization");
  }
  for (const auto &[recipe,sites]:recipes) {
    if (!recipe.unrolled) continue;
    auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(recipe));
    if (carry || inputOrder || paired || !fn || sites.empty() || !unrollIteration(fn,recipe))
      return fail("unroll-iterate did not preserve strict step dependencies");
  }
  if (expands && mlir::failed(mlir::verify(actual))) return fail("invalid unrolled tensor outline");
  if (stream) {
    bool changed=false;
    for (const auto &[recipe,sites] : recipes) {
      const Sig s(recipe.spec);
      if (s.op!=T::Contract && !s.contractIterationValid()) continue;
      auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(recipe));
      if (sites.empty() || !fn || !streamColumns(fn,recipe))
        return fail("stream-columns requires an unchanged contraction with a free final RHS axis");
      changed=true;
    }
    if (!changed || mlir::failed(mlir::verify(actual))) return fail("missing or invalid streamed contraction");
  }
  if (inputOrder) {
    bool changed=false;
    for (const auto &[recipe,sites] : recipes) {
      if (!inputOrderEligible(recipe)) continue;
      auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(recipe));
      if (sites.empty() || !fn || !interchangeMappedAxis(fn,recipe))
        return fail("mapped sum input order changed the fused contract");
      changed=true;
    }
    if (!changed || mlir::failed(mlir::verify(actual))) return fail("missing or invalid mapped sum traversal");
  }
  mlir::OpBuilder b(ctx);
  actual->setAttr("llvm.target_triple",b.getStringAttr(cpu_candidate::kCpuTargetV1));
  bool carried=false;
  if (carry || slice) {
    for (const auto &[recipe,sites] : recipes) {
      Sig s(recipe.spec);
      if (!s.contractIterationValid()) continue;
      auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(recipe));
      if (!fn || sites.empty() || !carryTransition(fn,s,a.error)) {
        if (a.error.empty()) return fail("could not carry the checked contraction inside iteration");
        return a;
      }
      if (slice && !sliceTransition(fn,s)) return fail("invalid right-edge trajectory");
      carried=true;
    }
    if (slice && !carried) return fail("slice-iterate requires a right-edge contraction");
  }
  if (!lowerLinalgLoops(actual,llvm::any_of(recipes,[](const auto &r){
        return Sig(r.first.spec).op==T::ReshapeLike;
      }))) return fail("upstream tensor iteration lowering failed");
  for (const auto &r : recipes) {
    Sig s(r.first.spec);
    if (carry && !s.contractIterationValid() && carryEligible(r.first)) {
      auto body=actual.lookupSymbol<mlir::func::FuncOp>(name(r.first));
      if (!body) return fail("carried reduction body not found");
      if (!carryFold(body,s,a.error)) return a;
      carried=true;
    }
    if (!s.fusedMap()) continue;
    auto fn=actual.lookupSymbol<mlir::func::FuncOp>(name(r.first));
    if (!fn || !detail::orderedMappedLoops(fn,r.first,inputOrder && inputOrderEligible(r.first)))
      return fail("strict fused map loop order or indexing changed");
  }
  if (carry && !carried) return fail("carry-reductions requires a transformed tensor body");
  if (carry && mlir::failed(mlir::verify(actual))) return fail("invalid carried tensor outline");
  a.scheduled_ir=cr::printModule(actual);
  mlir::PassManager pm(ctx);
  pm.addPass(mlir::createSCFToControlFlowPass());
  if (spatial) {
    mlir::ConvertVectorToLLVMPassOptions options;
    options.force32BitVectorIndices=false;
    options.useVectorAlignment=false;
    options.reassociateFPReductions=false;
    pm.addPass(mlir::createConvertVectorToLLVMPass(options));
  }
  pm.addPass(mlir::createConvertMathToLLVMPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm.run(actual))) return fail("upstream tensor LLVM conversion failed");
  mlir::registerBuiltinDialectTranslation(*ctx);
  mlir::registerLLVMDialectTranslation(*ctx);
  llvm::LLVMContext lc;
  auto obj=mlir::translateModuleToLLVMIR(actual,lc);
  if(!obj || obj->getTargetTriple().str()!=cpu_candidate::kCpuTargetV1 ||
     !dispatch(*obj,recipes,sanitized,schedule)) return fail("invalid strict tensor ABI or lowered effects");
  { llvm::raw_string_ostream os(a.llvm_ir); obj->print(os,nullptr); }
  auto digest=[](const std::string &s) {
    return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(s)),true);
  };
  const bool libm=llvm::any_of(recipes,[](const auto &r){return hostExp(Sig(r.first.spec));});
  const bool scalarMap=llvm::any_of(recipes,[](const auto &r){
    const Sig s(r.first.spec);
    return s.scalarValid() || s.iterationValid();
  });
  a.manifest=std::string("schema=matcore-general-tensor-v1\nprofile=")+
    (libm ? "strict_f32+explicit_host_libm_f32_exp" : "strict_f32")+"\nstorage="+
    (scalarMap ? "checked_scalar_ssa_and_optional_memref_dps" : "checked_memref_dps")+
    "\ntoolchain=21.1.8\ntarget="+std::string(cpu_candidate::kCpuTargetV1)+
    "\naddress_sanitizer="+(sanitized ? "function_attributes" : "off")+
    "\nsemantic_sha256="+digest(a.semantic_ir)+"\nstructured_sha256="+digest(a.structured_ir)+
    (stream ? "\nschedule=stream-columns-v1" : "")+
    (slice ? "\nschedule=slice-iterate-right-v1" : "")+
    (spatial ? "\nschedule=vectorize-iterate-x4-v1" : "")+
    (expands ? "\nschedule=unroll-iterate-v1" : "")+
    (carry ? "\nschedule=general-reduction-carry-v1" : "")+
    (inputOrder ? "\nschedule=mapped-sum-input-order-v1" : "")+
    (paired ? "\nfused_sha256="+digest(a.bufferized_ir) : "")+
    "\nscheduled_sha256="+digest(a.scheduled_ir)+"\nllvm_sha256="+digest(a.llvm_ir)+"\n";
  return a;
}
} // namespace matcore::mdslc::codegen::tensor
