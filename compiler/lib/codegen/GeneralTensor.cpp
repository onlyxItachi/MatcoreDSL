#include "GeneralTensor.h"
#include "../mlir/MatcoreClosedRegion.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IR/Operator.h"
#include "llvm/Support/SHA256.h"
#include <limits>

namespace matcore::mdslc::codegen::tensor {
using K = cr::Operation::Kind;
using T = abi::TensorOp;
using Sig = abi::TensorSignature;
static_assert(cr::maxDenseRank == abi::maxTensorRank);

bool operation(K k) {
  return k == K::ElementwiseBinary || k == K::Sum || k == K::ReduceAxis ||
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

std::uint64_t signature(const cr::Operation &op, const cr::RegionValueTypes &types) {
  if (types.at(op.lhs).kind==cr::ValueKind::Scalar) {
    if (op.kind==K::Sqrt) return abi::tensorSpec(T::ScalarSqrt,0);
    if (op.kind==K::Exp) return abi::tensorSpec(T::ScalarExp,0);
    if (op.kind!=K::ElementwiseBinary) return 0;
    if (op.elementwise==cr::ElementwiseKind::Sub) return abi::tensorSpec(T::ScalarSub,0);
    if (op.elementwise==cr::ElementwiseKind::Div) return abi::tensorSpec(T::ScalarDiv,0);
    return 0;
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
  case K::ElementwiseBinary:
    switch (op.elementwise) {
    case cr::ElementwiseKind::Add: kind=T::Add; break;
    case cr::ElementwiseKind::Mul: kind=T::Mul; break;
    case cr::ElementwiseKind::Sub: kind=T::Sub; break;
    case cr::ElementwiseKind::Div: kind=T::Div; break;
    default: return 0;
    }
    break;
  default: return 0;
  }
  return abi::tensorSpec(kind,types.at(op.lhs).shape.extents.size(),
      op.rhs ? types.at(op.rhs).shape.extents.size() : 0,op.axis,op.axis2);
}

static bool binary(Sig s) {
  return s.op == T::Add || s.op == T::Sub || s.op == T::Mul || s.op == T::Div;
}
// Compose the producer's projection into the RHS indexing map. This is
// a private realization: both source operations keep their original types.
std::uint64_t projectedSignature(const cr::Operation &broadcast, const cr::Operation &map,
                                 const cr::RegionValueTypes &types) {
  Sig base(signature(map,types)), producer(signature(broadcast,types));
  if (!base.valid() || !binary(base) || !producer.valid() || producer.op!=T::Broadcast ||
      base.rank!=producer.rhs_rank || base.rhs_rank!=base.rank ||
      map.lhs!=broadcast.rhs || map.rhs!=broadcast.result) return 0;
  return abi::tensorSpec(base.op,base.rank,producer.rank,producer.axis,128);
}

static bool scalarBinary(Sig s) { return s.op==T::ScalarSub || s.op==T::ScalarDiv; }
static bool hostExp(Sig s) { return s.op==T::Exp || s.op==T::ScalarExp; }
static bool full(Sig s) { return s.op==T::Sum || s.op==T::Max; }
static bool maximum(Sig s) { return s.op==T::MaxAxis || s.op==T::Max; }
static bool reduction(Sig s) {
  return s.op==T::Contract || maximum(s) || s.op==T::Sum || s.op==T::SumAxis;
}
static unsigned outputRank(Sig s) {
  switch (s.op) {
  case T::Contract: return s.rank + s.rhs_rank - 2;
  case T::Max:
  case T::Sum: return 0;
  case T::MaxAxis:
  case T::SumAxis: return s.rank-1;
  case T::ReshapeLike:
  case T::Broadcast: return s.rhs_rank;
  default: return s.rank;
  }
}

// The shim knows only its private calling convention. No data pointer,
// indirect callee, mutable shape or operation program crosses from the host.
std::string shim(Recipe recipe) {
  const auto spec=recipe.spec;
  const bool take=recipe.dst!=Destination::Fresh;
  Sig s(spec);
  if (s.scalarValid()) {
    const bool pair=scalarBinary(s);
    return "int "+bridge(recipe)+"(mch::Session *session,std::uint64_t f,float x,"+
           (pair ? "float y," : "")+"float *out) noexcept {return session->strictScalarMap(f,"+
           std::to_string(spec)+"ULL,x,"+(pair ? "y" : "0.0F")+",*out)?1:0;}\n";
  }
  bool scalar = full(s);
  std::string text = scalar ? "int " : "void *";
  text += bridge(recipe) + "(mch::Session *session,std::uint64_t f,";
  text += take ? "mch::Value *x," : "const mch::Value *x,";
  if (s.rhs_rank) text += "const mch::Value *y,";
  else if (binary(s)) text += "float y,";
  if (s.op==T::SelectCmp) text += "const mch::Value *t,const mch::Value *n,";
  text += scalar ? "float *out)" : "mch::Value *out)";
  text += take ? " noexcept {return session->consumeTensor(f," : " noexcept {return session->strictTensor(f,";
  text += std::to_string(spec) + "ULL,*x,";
  text += s.rhs_rank ? "y,0.0F," : binary(s) ? "nullptr,y," : "nullptr,0.0F,";
  if (s.op==T::SelectCmp) return text+"out,nullptr,t,n)?out:nullptr;}\n";
  text += take ? "*out)?out:nullptr;}\n" : scalar ? "nullptr,out)?1:0;}\n" : "out,nullptr)?out:nullptr;}\n";
  return text;
}

// A checked private destination already exists at each isolated frontier.
// Use Linalg's memref DPS form directly: no synthesized allocation, no
// unverified tensor-to-buffer alias promise and no C++ arithmetic loop.
bool seed(mlir::ModuleOp module, const Recipes &recipes, std::string &error) {
  auto *ctx=module.getContext();
  ctx->getOrLoadDialect<mlir::math::MathDialect>();
  ctx->getOrLoadDialect<mlir::memref::MemRefDialect>();
  ctx->getOrLoadDialect<mlir::linalg::LinalgDialect>();
  mlir::OpBuilder b(ctx);
  auto loc=b.getUnknownLoc();
  using It=mlir::utils::IteratorType;
  for (const auto &[spec,sites] : recipes) {
    Sig s(spec.spec);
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
    auto buffer=[&](unsigned rank) {
      return mlir::MemRefType::get(llvm::SmallVector<int64_t>(rank,mlir::ShapedType::kDynamic),b.getF32Type());
    };
    auto rank=outputRank(s);
    const bool take=spec.dst!=Destination::Fresh;
    const bool self=spec.dst==Destination::LastSelf;
    if (take && (s.projected() || !binary(s) || (self && !s.rhs_rank))) {
      error="invalid consumption recipe"; return false;
    }
    const bool choose=s.op==T::SelectCmp;
    bool second = (choose || s.op==T::Contract || binary(s)) && !self;
    llvm::SmallVector<mlir::Type> params;
    if (!take) params.push_back(buffer(s.rank));
    if (second) params.push_back(s.rhs_rank ? mlir::Type(buffer(s.rhs_rank)) : b.getF32Type());
    if (choose) params.append(2,buffer(rank));
    params.push_back(buffer(rank));
    auto fn=mlir::func::FuncOp::create(loc,name(spec),b.getFunctionType(params,{}));
    module.push_back(fn);
    auto *block=fn.addEntryBlock();
    b.setInsertionPointToStart(block);
    auto dst=block->getArguments().back();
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
    if (reduction(s)) {
      auto identity=mlir::arith::ConstantOp::create(
          b,loc,b.getF32FloatAttr(maximum(s) ? -std::numeric_limits<float>::infinity() : 0.0F));
      mlir::linalg::FillOp::create(b,loc,mlir::ValueRange{identity},mlir::ValueRange{dst});
    }
    // Preserve free-axis order. A contraction has one common, innermost
    // reduction dimension. A full sum visits input axes in row-major order.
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
      if((s.op==T::MaxAxis || s.op==T::SumAxis || s.op==T::Contract) && i==s.axis) return rank;
      return free++;
    });
    if (second) map(s.rhs_rank,[&](unsigned i) -> unsigned {
      if (s.projected()) return i+s.axis;
      return s.op==T::Contract ? (i==s.axis2 ? rank : free++) : i;
    });
    // True/false operands and output have the same identity maps.
    for (unsigned i=0;i<(choose ? 3u : 1u);++i)
      map(rank,[](unsigned axis) {return axis;});
    mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange{},
        block->getArguments().drop_back(),mlir::ValueRange{dst},maps,iters,"","",
        [&](mlir::OpBuilder &at,mlir::Location l,mlir::ValueRange args) {
          // A consumed value appears exactly once: the old element of outs.
          // For x*x both inputs are that element, never a second alias.
          mlir::Value z=take ? args.back() : args.front();
          auto rhs=[&] { return self ? args.back() : args[take ? 0 : 1]; };
          switch(s.op) {
          case T::ScalarSub:
          case T::ScalarDiv:
          case T::ScalarSqrt:
          case T::ScalarExp: llvm_unreachable("scalar arithmetic is not a tensor indexing map");
          case T::SelectCmp: {
            using P=mlir::arith::CmpFPredicate;
            constexpr P predicates[]{P::OLT,P::OLE,P::OEQ,P::UNE,P::OGT,P::OGE};
            auto pred=mlir::arith::CmpFOp::create(at,l,predicates[s.axis],z,rhs());
            z=mlir::arith::SelectOp::create(at,l,pred,args[2],args[3]);
            break;
          }
          case T::Add: z=mlir::arith::AddFOp::create(at,l,z,rhs()); break;
          case T::Sub: z=mlir::arith::SubFOp::create(at,l,z,rhs()); break;
          case T::Div: z=mlir::arith::DivFOp::create(at,l,z,rhs()); break;
          case T::Mul:
          case T::Contract: z=mlir::arith::MulFOp::create(at,l,z,rhs()); break;
          case T::Exp: z=mlir::math::ExpOp::create(at,l,z); break;
          case T::Max:
          case T::MaxAxis:
            z=mlir::arith::MaximumFOp::create(at,l,args.back(),z);
            break;
          case T::Sqrt: z=mlir::math::SqrtOp::create(at,l,z); break;
          case T::Sum:
          case T::SumAxis:
          case T::SwapAxes:
          case T::ReshapeLike:
          case T::Broadcast: break;
          }
          if (reduction(s) && !maximum(s)) z=mlir::arith::AddFOp::create(at,l,args.back(),z);
          mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{z});
        });
    mlir::func::ReturnOp::create(b,loc);
  }
  return true;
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

bool dispatch(llvm::Module &m,const Recipes &recipes,bool sanitized) {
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
        !(s.scalarValid() ? kernel->getReturnType()->isFloatTy() : kernel->getReturnType()->isVoidTy()))
      return false;
    kernel->setLinkage(llvm::GlobalValue::InternalLinkage);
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
    if (binary(s)) {
      relation(2,4,take);
      if (s.rhs_rank) relation(3,4,self);
    }
    const bool choose=s.op==T::SelectCmp;
    auto *extra=fn->getArg(8);
    valid=b.CreateAnd(valid,choose ? b.CreateIsNotNull(extra) : b.CreateIsNull(extra));
    b.CreateCondBr(valid,apply,invalid);
    b.SetInsertPoint(apply);
    if (s.scalarValid()) {
      // The private scalar adapter owns both slots. Keep actual arithmetic
      // in typed f32 SSA, with no descriptor or rank-zero tensor fiction.
      List operands{b.CreateLoad(b.getFloatTy(),fn->getArg(2))};
      if (scalarBinary(s)) operands.push_back(fn->getArg(7));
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
    auto x=dimensions(5,s.rank), y=dimensions(6,s.rhs_rank);
    List args,dst;
    if (!take) expand(b,args,fn->getArg(2),x);
    if ((choose || s.op==T::Contract || binary(s)) && !self) {
      if (s.rhs_rank) expand(b,args,fn->getArg(3),y);
      else args.push_back(fn->getArg(7));
    }
    if (choose) {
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

cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp actual,const Recipes &recipes,bool sanitized) {
  cpu_candidate::GemmArtifactV1 a;
  auto fail=[&](const char *error) { a.error=error; return a; };
  auto *ctx=actual.getContext();
  if(recipes.empty() || mlir::failed(mlir::verify(actual))) return fail("invalid tensor outline");
  // The only producer is the native graph. Rebuild the prescribed structured
  // forms from checked signatures to reject disconnected or mutated bodies.
  mlir::OwningOpRef<mlir::ModuleOp> expected=mlir::ModuleOp::create(actual.getLoc());
  if (!seed(*expected,recipes,a.error) || cr::printModule(*expected)!=cr::printModule(actual))
    return fail("source tensor body differs from the strict indexing contract");
  for (const auto &[spec,sites] : recipes)
    for (auto site:sites) a.semantic_ir += "frontier="+std::to_string(site)+" signature="+spec.suffix()+"\n";
  a.structured_ir=a.bufferized_ir=cr::printModule(actual);
  mlir::OpBuilder b(ctx);
  actual->setAttr("llvm.target_triple",b.getStringAttr(cpu_candidate::kCpuTargetV1));
  mlir::PassManager loops(ctx);
  loops.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  if (llvm::any_of(recipes,[](const auto &r){return Sig(r.first.spec).op==T::ReshapeLike;}))
    loops.addPass(mlir::memref::createExpandStridedMetadataPass());
  loops.addPass(mlir::createLowerAffinePass());
  if(mlir::failed(loops.run(actual))) return fail("upstream tensor iteration lowering failed");
  a.scheduled_ir=cr::printModule(actual);
  mlir::PassManager pm(ctx);
  pm.addPass(mlir::createSCFToControlFlowPass());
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
     !dispatch(*obj,recipes,sanitized)) return fail("invalid strict tensor ABI or lowered effects");
  { llvm::raw_string_ostream os(a.llvm_ir); obj->print(os,nullptr); }
  auto digest=[](const std::string &s) {
    return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(s)),true);
  };
  const bool libm=llvm::any_of(recipes,[](const auto &r){return hostExp(Sig(r.first.spec));});
  const bool scalarMap=llvm::any_of(recipes,[](const auto &r){return Sig(r.first.spec).scalarValid();});
  a.manifest=std::string("schema=matcore-general-tensor-v1\nprofile=")+
    (libm ? "strict_f32+explicit_host_libm_f32_exp" : "strict_f32")+"\nstorage="+
    (scalarMap ? "checked_scalar_ssa_and_optional_memref_dps" : "checked_memref_dps")+
    "\ntoolchain=21.1.8\ntarget="+std::string(cpu_candidate::kCpuTargetV1)+
    "\naddress_sanitizer="+(sanitized ? "function_attributes" : "off")+
    "\nsemantic_sha256="+digest(a.semantic_ir)+"\nstructured_sha256="+digest(a.structured_ir)+
    "\nscheduled_sha256="+digest(a.scheduled_ir)+"\nllvm_sha256="+digest(a.llvm_ir)+"\n";
  return a;
}
} // namespace matcore::mdslc::codegen::tensor
