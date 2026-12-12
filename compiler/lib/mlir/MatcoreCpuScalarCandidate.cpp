#include "MatcoreCpuScalarCandidate.h"
#include "MatcoreBufferizedGemmHandoff.h"
#include "MatcoreClosedRegion.h"
#include "MatcoreContractionModel.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Operator.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/SHA256.h"
#include "llvm/Support/raw_ostream.h"
#include <string_view>
#include <type_traits>

namespace matcore::mdslc::cpu_candidate {
using P = StrictScalarPrimitiveV1;
using V = StrictVectorPrimitiveV1;
using Module = mlir::OwningOpRef<mlir::ModuleOp>;
namespace cr = closed_region;
namespace {
constexpr StrictVectorRecipeV1 vectors[] = {
  {"__matcore_strict_vector_add_vv_f32_v1","vector-add-vv.ll",P::Add,false,1,false,"vector_add_vv","elementwiseAdd"},
  {"__matcore_strict_vector_add_vs_f32_v1","vector-add-vs.ll",P::Add,true,1,false,"vector_add_vs","elementwiseAdd"},
  {"__matcore_strict_vector_mul_vv_f32_v1","vector-mul-vv.ll",P::Mul,false,1,false,"vector_mul_vv","elementwiseMul"},
  {"__matcore_strict_vector_mul_vs_f32_v1","vector-mul-vs.ll",P::Mul,true,1,false,"vector_mul_vs","elementwiseMul"},
  {"__matcore_strict_vector_sum_f32_v1","vector-sum.ll",P::Add,false,1,true,"vector_sum","sum"},
  {"__matcore_strict_rank3_add_f32_v1","rank3-add.ll",P::Add,false,3,false,"rank3_add","addRank3"},
  {"__matcore_strict_rank3_sum_f32_v1","rank3-sum.ll",P::Add,false,3,true,"rank3_sum","sumRank3"},
  {"__matcore_strict_matrix_add_vs_f32_v1","matrix-add-vs.ll",P::Add,true,2,false,"matrix_add_vs","matrixAdd"},
  {"__matcore_strict_matrix_mul_vv_f32_v1","matrix-mul-vv.ll",P::Mul,false,2,false,"matrix_mul_vv","matrixMul"},
  {"__matcore_strict_matrix_sum_f32_v1","matrix-sum.ll",P::Add,false,2,true,"matrix_sum","matrixSum"},
  {"__matcore_strict_matrix_add_vv_f32_v1","matrix-add-vv.ll",P::Add,false,2,false,"matrix_add_vv","matrixAdd"},
  {"__matcore_strict_matrix_mul_vs_f32_v1","matrix-mul-vs.ll",P::Mul,true,2,false,"matrix_mul_vs","matrixMul"},
  {"__matcore_strict_rank3_add_vs_f32_v1","rank3-add-vs.ll",P::Add,true,3,false,"rank3_add_vs","addRank3"},
  {"__matcore_strict_rank3_mul_vv_f32_v1","rank3-mul-vv.ll",P::Mul,false,3,false,"rank3_mul_vv","mulRank3"},
  {"__matcore_strict_rank3_mul_vs_f32_v1","rank3-mul-vs.ll",P::Mul,true,3,false,"rank3_mul_vs","mulRank3"}
};
// Exactly one target realization per rank and signature. A reduction is
// unary, with a strict Add body; it is not the tensor-tensor Add overload.
static_assert(std::size(vectors)==kStrictVectorPrimitiveCountV1 && std::size(vectors)==3*5);
static_assert([] {
  for (std::size_t i=0; i<std::size(vectors); ++i) {
    const auto &a=vectors[i];
    if (a.rank<1 || a.rank>3 || (a.arithmetic!=P::Add && a.arithmetic!=P::Mul) ||
        (a.reduction && (a.scalar_rhs || a.arithmetic!=P::Add))) return false;
    for (std::size_t j=0; j<i; ++j) {
      const auto &b=vectors[j];
      if ((a.rank==b.rank && a.arithmetic==b.arithmetic && a.scalar_rhs==b.scalar_rhs &&
           a.reduction==b.reduction) || std::string_view(a.symbol)==b.symbol ||
          std::string_view(a.stage)==b.stage || std::string_view(a.bridge)==b.bridge) return false;
    }
  }
  return true;
}());
}
const StrictVectorRecipeV1 *strictVectorRecipeV1(V v) {
  auto i=static_cast<unsigned>(v);
  return i<std::size(vectors) ? &vectors[i] : nullptr;
}
const char *strictVectorSymbolV1(V v) { auto *r=strictVectorRecipeV1(v); return r ? r->symbol : nullptr; }
const char *strictVectorStageV1(V v) { auto *r=strictVectorRecipeV1(v); return r ? r->stage : nullptr; }
const char *strictScalarSymbolV1(P p) {
  switch (p) {
  case P::Dot: return "__matcore_strict_dot_f32_v1";
  case P::Mul: return "__matcore_strict_scalar_mul_f32_v1";
  case P::Add: return "__matcore_strict_scalar_add_f32_v1";
  }
  return nullptr;
}
namespace {
std::string digest(llvm::StringRef s) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(s)),true);
}
bool fail(std::string &e, const char *msg) { e = std::string("strict scalar: ")+msg; return false; }
cr::Program primitive(P p) {
  cr::Program program;
  program.source_identity = std::string("matcore-builtin:")+strictScalarSymbolV1(p);
  const auto contract = program.source_identity+":strict-f32-single-result";
  program.source_sha256 = digest(contract);
  program.source_files = {{1,program.source_identity,program.source_sha256,contract.size()}};
  program.header_sha256 = digest("no-source-header:compiler-owned-primitive");
  program.compiler_identity = "matcore-scalar:LLVM-" LLVM_VERSION_STRING;
  cr::Region r; r.name = "strict_scalar_primitive"; r.site = {0,1,1,1,1};
  cr::Operation result; result.lhs=1; result.rhs=2; result.result=3;
  if (p==P::Dot) {
    auto vector = cr::ValueType::tensor(cr::ElementType::F32,1);
    r.resources={{1,"x",0,vector},{2,"w",1,vector}}; r.shape_parameters={{1,"n",2}};
    cr::Operation x,w;
    x.resource=x.result=1; w.resource=w.result=2;
    x.read_extents=w.read_extents={{cr::Dimension::Kind::ShapeParameter,0,1}};
    x.site={1,1,1,2,1}; w.site={2,1,1,3,1};
    r.body={x,w}; result.site={3,1,1,4,1}; result.kind=cr::Operation::Kind::Dot;
  } else {
    r.scalar_parameters={{1,"a",0},{2,"b",1}}; result.site={1,1,1,2,1};
    result.kind=p==P::Mul ? cr::Operation::Kind::ScalarMul : cr::Operation::Kind::ScalarAdd;
  }
  r.body.push_back(result); program.regions.push_back(std::move(r)); return program;
}
cr::Program primitive(V v) {
  cr::Program p;
  const auto &spec=*strictVectorRecipeV1(v);
  p.source_identity=std::string("matcore-builtin:")+strictVectorSymbolV1(v);
  auto contract=p.source_identity+(spec.rank==1?":strict-f32-rank-one":
                                   spec.rank==2?":strict-f32-dense-matrix":":strict-f32-dense-rank-three");
  p.source_sha256=digest(contract); p.source_files={{1,p.source_identity,p.source_sha256,contract.size()}};
  p.header_sha256=digest("no-source-header:compiler-owned-primitive");
  p.compiler_identity="matcore-vector:LLVM-" LLVM_VERSION_STRING;
  cr::Region r; r.name="strict_vector_primitive"; r.site={0,1,1,1,1};
  auto tensor=cr::ValueType::tensor(cr::ElementType::F32,spec.rank);
  r.resources={{1,"x",0,tensor}};
  cr::Operation x; x.site={1,1,1,2,1}; x.resource=x.result=1;
  for (unsigned i=0;i<spec.rank;++i) {
    r.shape_parameters.push_back({i+1,spec.rank==1?"n":"axis"+std::to_string(i),i+1});
    x.read_extents.push_back({cr::Dimension::Kind::ShapeParameter,0,i+1});
  }
  r.body.push_back(x);
  cr::Operation op; op.lhs=1; op.result=3;
  if (spec.reduction) op.kind=cr::Operation::Kind::Sum;
  else {
    op.kind=cr::Operation::Kind::ElementwiseBinary;
    op.elementwise=spec.arithmetic==P::Add ? cr::ElementwiseKind::Add : cr::ElementwiseKind::Mul;
    op.rhs=2;
    if (spec.scalar_rhs) r.scalar_parameters={{2,"s",spec.rank+1}};
    else {
      r.resources.push_back({2,"w",spec.rank+1,tensor}); x.resource=x.result=2;
      x.site={2,1,1,3,1}; r.body.push_back(x);
    }
  }
  auto n=r.body.size()+1;
  op.site={n,1,1,n+1,1};
  r.body.push_back(op); p.regions.push_back(std::move(r)); return p;
}
// Fixed compiler-owned literals, never an input IR, filename or callback.
// This DOT has two vector inputs and an f32 result: the zero-dimensional
// accumulator is internal DPS storage, not a user tensor or return descriptor.
Module canonical(mlir::MLIRContext &ctx, P p) {
  const auto *symbol = strictScalarSymbolV1(p);
  if (!symbol) return {};
  mlir_bridge::registerBufferizedGemmHandoffDialectsV1(ctx);
  std::string text = std::string("module { func.func @")+symbol;
  if (p == P::Dot)
    text += R"mlir((%x: tensor<?xf32>, %w: tensor<?xf32>) -> f32 {
      %zero = arith.constant 0.0 : f32
      %storage = bufferization.alloc_tensor() : tensor<f32>
      %init = linalg.fill ins(%zero : f32) outs(%storage : tensor<f32>) -> tensor<f32>
      %sum = linalg.dot ins(%x, %w : tensor<?xf32>, tensor<?xf32>) outs(%init : tensor<f32>) -> tensor<f32>
      %result = tensor.extract %sum[] : tensor<f32>
      return %result : f32
    } })mlir";
  else text += std::string("(%a: f32, %b: f32) -> f32 { %r = arith.") +
      (p==P::Mul ? "mulf" : "addf")+" %a, %b : f32 return %r : f32 } }";
  return mlir::parseSourceString<mlir::ModuleOp>(text,&ctx);
}
// Wrap the compiler's actual strict scalar function body in a structured
// iterator. The scalar RHS has an empty indexing map and remains a true f32.
Module canonical(mlir::MLIRContext &ctx,V v,bool buffers=false) {
  const auto *r=strictVectorRecipeV1(v); if (!r) return {};
  auto scalar=canonical(ctx,r->arithmetic); if (!scalar) return {};
  auto scalarFn=*scalar->getOps<mlir::func::FuncOp>().begin();
  mlir::OpBuilder b(&ctx); auto loc=b.getUnknownLoc(); auto f32=b.getF32Type();
  auto shaped=[&](llvm::ArrayRef<int64_t> shape)->mlir::Type {
    if (buffers) return mlir::MemRefType::get(shape,f32);
    return mlir::RankedTensorType::get(shape,f32);
  };
  auto vec=shaped(llvm::SmallVector<int64_t>(r->rank,mlir::ShapedType::kDynamic));
  const bool reduce=r->reduction;
  llvm::SmallVector<mlir::Type> inputs{vec};
  if (!reduce) { inputs.push_back(r->scalar_rhs ? mlir::Type(f32) : vec); inputs.push_back(vec); }
  Module m=mlir::ModuleOp::create(loc);
  auto fn=mlir::func::FuncOp::create(loc,r->symbol,b.getFunctionType(inputs,{reduce?mlir::Type(f32):vec}));
  m->push_back(fn); auto *entry=fn.addEntryBlock(); b.setInsertionPointToStart(entry);
  mlir::Value dst;
  if (reduce) {
    if (buffers) return {}; // Actual stack lifetime is verified after One-Shot.
    auto zero=mlir::arith::ConstantOp::create(b,loc,b.getF32FloatAttr(0.0));
    auto type=mlir::RankedTensorType::get({},f32);
    auto acc=mlir::bufferization::AllocTensorOp::create(b,loc,type,mlir::ValueRange{});
    auto fill=mlir::linalg::FillOp::create(b,loc,mlir::ValueRange{zero},mlir::ValueRange{acc.getResult()});
    dst=fill->getResult(0);
  } else dst=entry->getArgument(2);
  auto id=b.getMultiDimIdentityMap(r->rank);
  auto empty=mlir::AffineMap::get(r->rank,0,{},&ctx);
  llvm::SmallVector<mlir::AffineMap> maps{id};
  llvm::SmallVector<mlir::Value> args{entry->getArgument(0)};
  if (!reduce) { args.push_back(entry->getArgument(1)); maps.push_back(r->scalar_rhs?empty:id); }
  maps.push_back(reduce?empty:id);
  llvm::SmallVector<mlir::Type> results; if (!buffers) results.push_back(dst.getType());
  llvm::SmallVector<mlir::utils::IteratorType> iters(r->rank,
      reduce?mlir::utils::IteratorType::reduction:mlir::utils::IteratorType::parallel);
  auto generic=mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange(results),mlir::ValueRange(args),
      mlir::ValueRange{dst},maps,iters,"","",
      [&](mlir::OpBuilder &at,mlir::Location l,mlir::ValueRange bb) {
        mlir::IRMapping mapping;
        mapping.map(scalarFn.getArgument(0),bb[reduce ? 1 : 0]); // accumulator first
        mapping.map(scalarFn.getArgument(1),bb[reduce ? 0 : 1]);
        auto *body=at.clone(scalarFn.front().front(),mapping);
        mlir::linalg::YieldOp::create(at,l,mlir::ValueRange{body->getResult(0)});
      });
  mlir::Value result=buffers ? dst : generic->getResult(0);
  if (reduce) result=mlir::tensor::ExtractOp::create(b,loc,result,mlir::ValueRange{});
  mlir::func::ReturnOp::create(b,loc,mlir::ValueRange{result});
  return m;
}
// OperationEquivalence may exploit a commutative trait. The source contract
// additionally pins operand identity, including accumulator-before-element.
bool orderedVectorUses(mlir::ModuleOp m,V v) {
  auto fn=*m.getOps<mlir::func::FuncOp>().begin();
  auto g=*fn.front().getOps<mlir::linalg::GenericOp>().begin();
  auto &bb=g.getRegion().front();
  auto &arith=bb.front();
  bool sum=strictVectorRecipeV1(v)->reduction;
  return arith.getOperand(0)==bb.getArgument(sum?1:0) && arith.getOperand(1)==bb.getArgument(sum?0:1);
}
template<class Kind>
bool exact(mlir::ModuleOp m,Kind p,std::string &error) {
  if (!m || mlir::failed(mlir::verify(m))) return fail(error,"invalid structured primitive");
  auto ref=canonical(*m.getContext(),p);
  if (!ref || !mlir::OperationEquivalence::isEquivalentTo(m,*ref,mlir::OperationEquivalence::IgnoreLocations))
    return fail(error,"transported entry differs from canonical types, operand use or strict arithmetic");
  if constexpr (std::is_same_v<Kind,V>) if (!orderedVectorUses(m,p))
    return fail(error,"strict vector operands are not in source order");
  if constexpr (std::is_same_v<Kind,P>) if (p==P::Dot) {
    auto fn=*m.getOps<mlir::func::FuncOp>().begin();
    auto dot=*fn.front().getOps<mlir::linalg::DotOp>().begin();
    auto shape=mlir_bridge::buildCanonicalContractionTopologyV1(*m.getContext(),
        mlir_bridge::StandardLinearAlgebraOperationV1::Dot);
    if (!shape || !mlir_bridge::verifyStructuredIndexingAgainstContractionTopologyV1(
        shape.topology,dot.getIndexingMapsArray(),dot.getIteratorTypesArray(),{1,1,0},error))
      return fail(error,"DOT indexing/reduction topology differs");
  }
  return true;
}
bool bufferizeReduction(mlir::ModuleOp module,const V *sumRecipe,unsigned rank,std::string &error) {
  const bool dot=!sumRecipe;
  auto &ctx=*module.getContext();
  mlir::OpBuilder b(&ctx);
  auto f32=b.getF32Type();
  auto scratch=mlir::MemRefType::get({},f32);
  auto vec=mlir::MemRefType::get(llvm::SmallVector<int64_t>(rank,mlir::ShapedType::kDynamic),f32);
  mlir::bufferization::OneShotBufferizationOptions opts;
  opts.allowUnknownOps=false; opts.bufferizeFunctionBoundaries=true; opts.copyBeforeWrite=false;
  opts.setFunctionBoundaryTypeConversion(mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
  opts.bufferAlignment=alignof(float);
  unsigned allocations=0;
  opts.allocationFn=[&](mlir::OpBuilder &at,mlir::Location l,mlir::MemRefType t,
                       mlir::ValueRange dims,unsigned alignment)->mlir::FailureOr<mlir::Value> {
    if (++allocations!=1 || t!=scratch || !dims.empty() || alignment!=alignof(float)) return mlir::failure();
    return mlir::memref::AllocaOp::create(at,l,t,at.getI64IntegerAttr(alignment)).getResult();
  };
  mlir::bufferization::BufferizationState state; mlir::bufferization::BufferizationStatistics stats;
  if (mlir::failed(mlir::bufferization::runOneShotModuleBufferize(module,opts,state,&stats)) ||
      allocations!=1 || stats.numBufferDealloc || stats.numTensorOutOfPlace || mlir::failed(mlir::verify(module)))
    return fail(error,"reduction requires only one fixed local f32 scratch and no copies");
  auto fn=*module.getOps<mlir::func::FuncOp>().begin();
  llvm::SmallVector<mlir::Type> args{vec}; if (dot) args.push_back(vec);
  if (fn.getFunctionType()!=b.getFunctionType(args,{f32}) || !llvm::hasSingleElement(fn.getBody()))
    return fail(error,"One-Shot changed scalar return or vector descriptor ABI");
  auto &block=fn.front();
  auto stacks=block.getOps<mlir::memref::AllocaOp>(); auto constants=block.getOps<mlir::arith::ConstantOp>();
  auto fills=block.getOps<mlir::linalg::FillOp>(); auto dots=block.getOps<mlir::linalg::DotOp>();
  auto sums=block.getOps<mlir::linalg::GenericOp>();
  auto loads=block.getOps<mlir::memref::LoadOp>();
  if (block.getOperations().size()!=6 || !llvm::hasSingleElement(stacks) || !llvm::hasSingleElement(constants) ||
      !llvm::hasSingleElement(fills) || !(dot ? llvm::hasSingleElement(dots) : llvm::hasSingleElement(sums)) ||
      !llvm::hasSingleElement(loads)) return fail(error,"unexpected allocation, copy or operation in bufferized reduction");
  auto stack=*stacks.begin(); auto z=*constants.begin(); auto fill=*fills.begin();
  mlir::Operation *reduce=dot ? (*dots.begin()).getOperation() : (*sums.begin()).getOperation();
  if (!dot) {
    auto expected=canonical(ctx,*sumRecipe);
    auto expectedFn=*expected->getOps<mlir::func::FuncOp>().begin();
    auto ref=*expectedFn.front().getOps<mlir::linalg::GenericOp>().begin();
    auto sum=*sums.begin();
    auto &body=sum.getRegion().front();
    auto add=mlir::dyn_cast<mlir::arith::AddFOp>(body.front());
    if (sum.getIndexingMapsArray()!=ref.getIndexingMapsArray() ||
        sum.getIteratorTypesArray()!=ref.getIteratorTypesArray() || body.getOperations().size()!=2 ||
        !add || add.getFastmath()!=mlir::arith::FastMathFlags::none ||
        add.getLhs()!=body.getArgument(1) || add.getRhs()!=body.getArgument(0) ||
        body.getTerminator()->getOperand(0)!=add.getResult()) return fail(error,"bufferized ordered sum changed");
  }
  auto load=*loads.begin(); auto ret=mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator());
  auto zero=mlir::dyn_cast<mlir::FloatAttr>(z.getValue());
  return (stack.getType()==scratch && zero && zero.getValue().isZero() && !zero.getValue().isNegative() &&
      fill->getOperand(0)==z.getResult() && fill->getOperand(1)==stack.getResult() &&
      reduce->getOperand(0)==block.getArgument(0) && (!dot || reduce->getOperand(1)==block.getArgument(1)) &&
      reduce->getOperand(dot?2:1)==stack.getResult() && fill->isBeforeInBlock(reduce) && reduce->isBeforeInBlock(load) &&
      load.getMemRef()==stack.getResult() && ret && ret.getOperand(0)==load.getResult()) ||
      fail(error,"reduction scratch initialization, accumulation, final load or SSA return changed");
}
struct ABI {
  const char *symbol;
  const char *arguments; // v = dense descriptor of the recipe rank; s = plain f32
  bool wrapped, scalar_result, reduction, multiply, add;
  unsigned rank=1;
};
ABI abi(P p) { return {strictScalarSymbolV1(p),p==P::Dot?"vv":"ss",p==P::Dot,true,p==P::Dot,p!=P::Add,p!=P::Mul}; }
ABI abi(V v) {
  auto *r=strictVectorRecipeV1(v);
  bool reduce=r && r->reduction;
  return {strictVectorSymbolV1(v),reduce?"v":r && r->scalar_rhs?"vsv":"vvv",
          true,reduce,reduce,r && r->arithmetic==P::Mul,r && r->arithmetic==P::Add,r?r->rank:0};
}
bool checkedLLVM(llvm::Module &m,ABI a,bool asan,std::string &error) {
  const auto *name=a.symbol;
  auto *fn=m.getFunction(name), *wrap=m.getFunction(std::string("_mlir_ciface_")+name);
  std::string expanded, wrapper;
  for (char t : llvm::StringRef(a.arguments)) {
    expanded += t=='v' ? "pp"+std::string(1+2*a.rank,'i') : "s"; wrapper += t=='v' ? "p" : "s";
  }
  auto legalReturn=[&](llvm::Function *f){return a.scalar_result?f->getReturnType()->isFloatTy():f->getReturnType()->isVoidTy();};
  if (!fn || fn->isDeclaration() || fn->isVarArg() || !legalReturn(fn) ||
      fn->arg_size()!=expanded.size() || m.size()!=(a.wrapped?2u:1u) || !m.global_empty() ||
      !m.alias_empty() || !m.ifunc_empty() || m.getTargetTriple().str()!=kCpuTargetV1 ||
      (a.wrapped && (!wrap || wrap->isDeclaration() || wrap->isVarArg() || wrap->arg_size()!=wrapper.size() ||
               !legalReturn(wrap)))) return fail(error,"private arithmetic LLVM ABI mismatch");
  unsigned products=0,sums=0,calls=0,floatScratch=0,indexScratch=0;
  for (auto &f : m) {
    if (asan) f.addFnAttr(llvm::Attribute::SanitizeAddress);
    for (auto &arg : f.args()) {
      auto *type=arg.getType();
      const char field=(&f==wrap ? wrapper : expanded)[arg.getArgNo()];
      if (f.getAttributes().getParamAttrs(arg.getArgNo()).hasAttributes() ||
          (field=='p' ? !type->isPointerTy() || type->getPointerAddressSpace()!=0 :
           field=='i' ? !type->isIntegerTy(64) : !type->isFloatTy())) return fail(error,"private arithmetic argument mismatch");
    }
    for (auto &block : f) for (auto &i : block) {
      if (auto *alloc=llvm::dyn_cast<llvm::AllocaInst>(&i)) {
        // The pinned memref.dim lowering also materializes one fixed i64
        // index array. Neither user extents nor strides size either alloca.
        auto *n=llvm::dyn_cast<llvm::ConstantInt>(alloc->getArraySize());
        auto *t=alloc->getAllocatedType();
        if (!a.wrapped || &f!=fn || !n || !n->isOne()) return fail(error,"unbounded scalar-stack allocation");
        if (t->isFloatTy()) ++floatScratch;
        else if (auto *array=llvm::dyn_cast<llvm::ArrayType>(t); array && array->getNumElements()==a.rank &&
                 array->getElementType()->isIntegerTy(64) &&
                 (a.rank==1 || &block==&fn->getEntryBlock())) ++indexScratch;
        else return fail(error,"unexpected DOT stack object");
      }
      if (auto *op=llvm::dyn_cast<llvm::FPMathOperator>(&i); op && op->getFastMathFlags().any())
        return fail(error,"unexpected fast-math permissions");
      if (i.getOpcode()==llvm::Instruction::FMul || i.getOpcode()==llvm::Instruction::FAdd) {
        if (&f!=fn || !i.getType()->isFloatTy()) return fail(error,"unexpected floating operation");
        products+=i.getOpcode()==llvm::Instruction::FMul; sums+=i.getOpcode()==llvm::Instruction::FAdd;
      }
      if (auto *call=llvm::dyn_cast<llvm::CallBase>(&i)) {
        if (&f!=wrap || call->getCalledFunction()!=fn) return fail(error,"external call or heap allocation");
        ++calls;
      }
    }
  }
  return (floatScratch==unsigned(a.reduction) && indexScratch<=(a.wrapped ? a.rank : 0u) &&
          products==unsigned(a.multiply) && sums==unsigned(a.add) && calls==unsigned(a.wrapped) &&
          !llvm::verifyModule(m)) || fail(error,"strict outlined LLVM footprint changed");
}
bool bufferizeMap(mlir::ModuleOp m,V v,std::string &error) {
  mlir::bufferization::OneShotBufferizationOptions opts;
  opts.allowUnknownOps=false; opts.bufferizeFunctionBoundaries=true; opts.copyBeforeWrite=false;
  opts.setFunctionBoundaryTypeConversion(mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
  mlir::bufferization::BufferizationState state; mlir::bufferization::BufferizationStatistics stats;
  if (mlir::failed(mlir::bufferization::runOneShotModuleBufferize(m,opts,state,&stats)) ||
      stats.numBufferAlloc || stats.numBufferDealloc || stats.numTensorOutOfPlace || mlir::failed(mlir::verify(m)))
    return fail(error,"One-Shot did not preserve caller-owned map destination");
  auto ref=canonical(*m.getContext(),v,true);
  return (ref && mlir::OperationEquivalence::isEquivalentTo(m,*ref,mlir::OperationEquivalence::IgnoreLocations) &&
      orderedVectorUses(m,v)) ||
      fail(error,"bufferized map destination, operand or arithmetic changed");
}
// Inspect the actual post-Linalg/affine, pre-CFG lowering. Neither the name
// "sum" nor a reduction iterator by itself establishes a strict fold order.
bool rankedLoops(mlir::func::FuncOp fn,const ABI &a,std::string &error) {
  namespace ar=mlir::arith; namespace mem=mlir::memref; namespace scf=mlir::scf;
  const bool scalarRhs=llvm::StringRef(a.arguments)=="vsv";
  bool bad=false; unsigned arithCount=0,stores=0,loads=0,dimensions=0;
  mlir::Operation *arith=nullptr; mem::AllocaOp scratch; mem::StoreOp init,write;
  llvm::SmallVector<scf::ForOp> loops;
  fn.walk([&](mlir::Operation *op){
    if (auto loop=mlir::dyn_cast<scf::ForOp>(op)) loops.push_back(loop);
    else if (mlir::isa<mem::DimOp>(op)) ++dimensions;
    else if (auto alloc=mlir::dyn_cast<mem::AllocaOp>(op)) {
      if (!a.reduction || scratch || alloc->getBlock()!=&fn.front()) bad=true;
      scratch=alloc;
    } else if (mlir::isa<mem::LoadOp>(op)) ++loads;
    else if (mlir::isa<ar::AddFOp,ar::MulFOp>(op)) {
      auto flags=mlir::isa<ar::AddFOp>(op) ? mlir::cast<ar::AddFOp>(op).getFastmath() :
                                             mlir::cast<ar::MulFOp>(op).getFastmath();
      if (mlir::isa<ar::AddFOp>(op)!=a.add || mlir::isa<ar::MulFOp>(op)!=a.multiply ||
          flags!=ar::FastMathFlags::none) bad=true;
      arith=op; ++arithCount;
    }
    else if (auto store=mlir::dyn_cast<mem::StoreOp>(op)) {
      ++stores;
      if (arith && store.getValue().getDefiningOp()==arith) write=store;
      else init=store;
    } else if (!mlir::isa<mlir::func::FuncOp,mlir::func::ReturnOp,ar::ConstantOp,scf::YieldOp>(op)) bad=true;
  });
  // Each axis below proves a distinct, constant dimension query. No other
  // query is justified (a dynamic index can be out of bounds even if unused).
  if (dimensions!=a.rank) return fail(error,"unaccounted dimension in ranked loop footprint");
  if (bad || loops.size()!=a.rank || arithCount!=1 || stores!=unsigned(a.reduction)+1 || !write)
    return fail(error,"unexpected arithmetic, loop, stack or store in ranked payload");
  // A plain scalar argument is not a memory load. A reduction additionally
  // reads its fixed accumulator after the nest.
  if (loads!=(scalarRhs?1u:2u)+unsigned(a.reduction)) return fail(error,"unaccounted load in ranked loop footprint");
  auto x=fn.getArgument(0);
  auto lhs=arith->getOperand(0),rhs=arith->getOperand(1);
  auto l=lhs.getDefiningOp<mem::LoadOp>(),r=rhs.getDefiningOp<mem::LoadOp>();
  auto load=a.reduction?r:l;
  if (!l || (scalarRhs ? rhs!=fn.getArgument(1) : !r) || load.getMemRef()!=x ||
      load.getIndices().size()!=a.rank || write.getValue()!=arith->getResult(0))
    return fail(error,"ranked input indexing or arithmetic source changed");
  // Recover actual nesting from the IVs addressing the input (not walk order).
  mlir::Operation *parent=fn.getOperation();
  for (unsigned axis=0;axis<a.rank;++axis) {
    auto iv=mlir::dyn_cast<mlir::BlockArgument>(load.getIndices()[axis]);
    auto loop=iv?mlir::dyn_cast<scf::ForOp>(iv.getOwner()->getParentOp()):scf::ForOp{};
    if (!loop || loop.getInductionVar()!=iv || loop->getParentOp()!=parent ||
        !loop.getInitArgs().empty() || loop.getNumResults()) return fail(error,"wrong lexicographic loop nesting");
    auto lower=loop.getLowerBound().getDefiningOp<ar::ConstantIndexOp>();
    auto step=loop.getStep().getDefiningOp<ar::ConstantIndexOp>();
    auto bound=loop.getUpperBound().getDefiningOp<mem::DimOp>();
    if (!lower || lower.value()!=0 || !step || step.value()!=1 || !bound ||
        bound.getConstantIndex()!=int64_t(axis) || !llvm::is_contained(fn.getArguments(),bound.getSource()))
      return fail(error,"wrong ranked loop origin, stride or source extent");
    parent=loop;
  }
  if (arith->getParentOp()!=parent || l->getParentOp()!=parent || (!scalarRhs && r->getParentOp()!=parent) ||
      write->getParentOp()!=parent) return fail(error,"arithmetic escaped innermost ranked coordinate");
  if (!a.reduction)
    return (!scratch && !init && (scalarRhs || (r.getMemRef()==fn.getArgument(1) && l.getIndices()==r.getIndices())) &&
        write.getMemRef()==fn.getArgument(2) && l.getIndices()==write.getIndices()) ||
        fail(error,"map did not read/write the same coordinate");
  if (!scratch || scratch.getType()!=mlir::MemRefType::get({},mlir::Float32Type::get(fn.getContext())))
    return fail(error,"sum requires one rank-zero f32 scratch cell");
  if (!init || init->getBlock()!=&fn.front() || init.getMemRef()!=scratch.getResult() ||
      l.getMemRef()!=scratch.getResult() || write.getMemRef()!=scratch.getResult())
    return fail(error,"sum does not have one outermost accumulator");
  auto zero=init.getValue().getDefiningOp<ar::ConstantOp>();
  auto attr=zero?mlir::dyn_cast<mlir::FloatAttr>(zero.getValue()):mlir::FloatAttr{};
  auto ret=mlir::cast<mlir::func::ReturnOp>(fn.front().getTerminator());
  auto read=ret.getOperand(0).getDefiningOp<mem::LoadOp>();
  auto outer=llvm::find_if(loops,[&](auto loop){return loop->getParentOp()==fn.getOperation();});
  return (attr && attr.getValue().isZero() && !attr.getValue().isNegative() && read &&
      read.getMemRef()==scratch.getResult() && read->getBlock()==&fn.front() && outer!=loops.end() &&
      init->isBeforeInBlock(*outer) && (*outer)->isBeforeInBlock(read)) ||
      fail(error,"sum reset, signed seed or final scratch load changed");
}
template<class Kind>
GemmArtifactV1 lowerOwned(mlir::MLIRContext &ctx,Module actual,Kind p,bool asan) {
  GemmArtifactV1 a;
  const auto contract=abi(p);
  if (llvm::StringRef(LLVM_VERSION_STRING)!="21.1.8" || !actual || actual->getContext()!=&ctx ||
      !contract.symbol) { fail(a.error,"requires coherent LLVM 21.1.8 and a compiler-owned primitive"); return a; }
  if (!exact(*actual,p,a.error)) return a;
  auto semantic=cr::buildModule(primitive(p),ctx);
  if (!semantic) { a.error=semantic.error; return a; }
  a.semantic_ir=cr::printModule(*semantic.module); a.structured_ir=cr::printModule(*actual);
  if (contract.reduction) {
    const V *sumRecipe=nullptr;
    if constexpr (std::is_same_v<Kind,V>) sumRecipe=&p;
    if (!bufferizeReduction(*actual,sumRecipe,contract.rank,a.error)) return a;
  }
  if constexpr (std::is_same_v<Kind,V>)
    if (!contract.scalar_result && !bufferizeMap(*actual,p,a.error)) return a;
  a.scheduled_ir=a.bufferized_ir=cr::printModule(*actual);
  auto fn=*actual->getOps<mlir::func::FuncOp>().begin();
  mlir::OpBuilder b(&ctx);
  if (!contract.scalar_result) {
    // Proven to return the caller's last argument, by exact One-Shot replay.
    fn.front().getTerminator()->setOperands({});
    fn.setType(b.getFunctionType(fn.getArgumentTypes(),{}));
  }
  if (contract.wrapped) fn->setAttr("llvm.emit_c_interface",b.getUnitAttr());
  (*actual)->setAttr("llvm.target_triple",b.getStringAttr(kCpuTargetV1));
  mlir::PassManager pm(&ctx);
  if (contract.rank>1) {
    mlir::PassManager loops(&ctx);
    loops.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
    loops.addPass(mlir::createLowerAffinePass());
    if (mlir::failed(loops.run(*actual)) || !rankedLoops(fn,contract,a.error)) {
      if (a.error.empty()) fail(a.error,"upstream ranked loop lowering failed");
      return a;
    }
    a.scheduled_ir=cr::printModule(*actual);
    pm.addPass(mlir::createSCFToControlFlowPass());
  } else if (contract.wrapped) {
    pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
    pm.addPass(mlir::createLowerAffinePass()); pm.addPass(mlir::createSCFToControlFlowPass());
  }
  pm.addPass(mlir::createArithToLLVMConversionPass()); pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass()); pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm.run(*actual))) { fail(a.error,"upstream scalar lowering failed"); return a; }
  mlir::registerBuiltinDialectTranslation(ctx); mlir::registerLLVMDialectTranslation(ctx);
  llvm::LLVMContext llvmContext; auto result=mlir::translateModuleToLLVMIR(*actual,llvmContext);
  if (!result) { fail(a.error,"LLVM translation failed"); return a; }
  if (!checkedLLVM(*result,contract,asan,a.error)) return a;
  llvm::raw_string_ostream stream(a.llvm_ir); result->print(stream,nullptr); stream.flush();
  a.manifest=std::string(std::is_same_v<Kind,P> ? "schema=matcore-builtin-strict-scalar-v1" :
      contract.rank==1 ? "schema=matcore-builtin-strict-vector-v1" :
      "schema=matcore-builtin-strict-ranked-tensor-v1\nrank="+std::to_string(contract.rank))+"\nsource_authority=none_builtin_primitive_only\n"
      "toolchain=21.1.8\nprofile=strict_f32\ntarget="+std::string(kCpuTargetV1)+"\nleaf_symbol="+
      contract.symbol+"\nresult="+(contract.scalar_result?"f32":contract.rank==1?"caller_owned_vector":"caller_owned_tensor")+"\nbufferization="+
      (contract.reduction ? "one_shot_fixed_scalar_stack" : contract.wrapped ? "one_shot_in_place_dps" : "identity_scalar_ssa")+
      "\nheap_allocations=0\nprivate_f32_stack_scratch="+
      (contract.reduction ? "1" : "0")+"\naddress_sanitizer="+(asan ? "function_attributes":"off")+
      "\nsemantic_sha256="+digest(a.semantic_ir)+"\nstructured_sha256="+digest(a.structured_ir)+
      "\nbufferized_sha256="+digest(a.bufferized_ir)+"\nscheduled_sha256="+digest(a.scheduled_ir)+
      "\nllvm_sha256="+digest(a.llvm_ir)+"\n";
  return a;
}
} // namespace
Module RegionStrictScalarOutlineV1::seed(mlir::MLIRContext &ctx,P p) { return canonical(ctx,p); }
bool verifyStrictScalarStructuredV1(mlir::ModuleOp m,P p,std::string &error) {
  error.clear(); return exact(m,p,error);
}
GemmArtifactV1 RegionStrictScalarOutlineV1::lower(mlir::MLIRContext &ctx,Module actual,P p,bool asan) {
  return lowerOwned(ctx,std::move(actual),p,asan);
}
GemmArtifactV1 issueStrictScalarArtifactV1(mlir::MLIRContext &ctx,P p,bool asan) {
  return lowerOwned(ctx,canonical(ctx,p),p,asan);
}
Module RegionStrictVectorOutlineV1::seed(mlir::MLIRContext &ctx,V v) { return canonical(ctx,v); }
bool verifyStrictVectorStructuredV1(mlir::ModuleOp m,V v,std::string &error) {
  error.clear(); return exact(m,v,error);
}
bool verifyStrictRank3LoopFootprintV1(mlir::ModuleOp m,V v,std::string &error) {
  if (v!=V::AddRank3 && v!=V::SumRank3) return fail(error,"wrong rank-three loop recipe");
  return verifyStrictRankedLoopFootprintV1(m,v,error);
}
bool verifyStrictRankedLoopFootprintV1(mlir::ModuleOp m,V v,std::string &error) {
  error.clear();
  auto *r=strictVectorRecipeV1(v);
  if (!r || r->rank<2 || !m || mlir::failed(mlir::verify(m)) ||
      !llvm::hasSingleElement(m.getBody()->getOperations())) return fail(error,"wrong ranked loop module");
  auto fn=m.lookupSymbol<mlir::func::FuncOp>(strictVectorSymbolV1(v));
  const bool sum=r->reduction;
  if (!fn || !llvm::hasSingleElement(fn.getBody()) ||
      fn.getNumArguments()!=(sum?1u:3u) || fn.getNumResults()!=unsigned(sum) ||
      (sum && !fn.getResultTypes().front().isF32())) return fail(error,"wrong ranked loop signature");
  auto f32=mlir::Float32Type::get(m.getContext());
  auto input=mlir::MemRefType::get(llvm::SmallVector<int64_t>(r->rank,mlir::ShapedType::kDynamic),f32);
  for (auto [i,type]:llvm::enumerate(fn.getArgumentTypes()))
    if (type!=(r->scalar_rhs && i==1 ? mlir::Type(f32) : mlir::Type(input))) return fail(error,"wrong ranked loop input");
  return rankedLoops(fn,abi(v),error);
}
GemmArtifactV1 RegionStrictVectorOutlineV1::lower(mlir::MLIRContext &ctx,Module actual,V v,bool asan) {
  return lowerOwned(ctx,std::move(actual),v,asan);
}
GemmArtifactV1 issueStrictVectorArtifactV1(mlir::MLIRContext &ctx,V v,bool asan) {
  return lowerOwned(ctx,canonical(ctx,v),v,asan);
}
} // namespace matcore::mdslc::cpu_candidate
