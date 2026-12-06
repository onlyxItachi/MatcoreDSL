#include "MatcoreCpuScalarCandidate.h"
#include "MatcoreBufferizedGemmHandoff.h"
#include "MatcoreClosedRegion.h"
#include "MatcoreContractionModel.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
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

namespace matcore::mdslc::cpu_candidate {
using P = StrictScalarPrimitiveV1;
using Module = mlir::OwningOpRef<mlir::ModuleOp>;
namespace cr = closed_region;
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
bool exact(mlir::ModuleOp m,P p,std::string &error) {
  if (!m || mlir::failed(mlir::verify(m))) return fail(error,"invalid structured primitive");
  auto ref=canonical(*m.getContext(),p);
  if (!ref || !mlir::OperationEquivalence::isEquivalentTo(m,*ref,mlir::OperationEquivalence::IgnoreLocations))
    return fail(error,"transported entry differs from canonical types, operand use or strict arithmetic");
  if (p==P::Dot) {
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
bool bufferizeDot(mlir::ModuleOp module,std::string &error) {
  auto &ctx=*module.getContext();
  mlir::OpBuilder b(&ctx);
  auto f32=b.getF32Type();
  auto scratch=mlir::MemRefType::get({},f32);
  auto vec=mlir::MemRefType::get({mlir::ShapedType::kDynamic},f32);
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
    return fail(error,"DOT requires only one fixed local f32 scratch and no copies");
  auto fn=*module.getOps<mlir::func::FuncOp>().begin();
  if (fn.getFunctionType()!=b.getFunctionType({vec,vec},{f32}) || !llvm::hasSingleElement(fn.getBody()))
    return fail(error,"One-Shot changed scalar return or vector descriptor ABI");
  auto &block=fn.front();
  auto stacks=block.getOps<mlir::memref::AllocaOp>(); auto constants=block.getOps<mlir::arith::ConstantOp>();
  auto fills=block.getOps<mlir::linalg::FillOp>(); auto dots=block.getOps<mlir::linalg::DotOp>();
  auto loads=block.getOps<mlir::memref::LoadOp>();
  if (block.getOperations().size()!=6 || !llvm::hasSingleElement(stacks) || !llvm::hasSingleElement(constants) ||
      !llvm::hasSingleElement(fills) || !llvm::hasSingleElement(dots) || !llvm::hasSingleElement(loads))
    return fail(error,"unexpected allocation, copy or operation in bufferized DOT");
  auto stack=*stacks.begin(); auto z=*constants.begin(); auto fill=*fills.begin(); auto dot=*dots.begin();
  auto load=*loads.begin(); auto ret=mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator());
  auto zero=mlir::dyn_cast<mlir::FloatAttr>(z.getValue());
  return (stack.getType()==scratch && zero && zero.getValue().isZero() && !zero.getValue().isNegative() &&
      fill->getOperand(0)==z.getResult() && fill->getOperand(1)==stack.getResult() &&
      dot->getOperand(0)==block.getArgument(0) && dot->getOperand(1)==block.getArgument(1) &&
      dot->getOperand(2)==stack.getResult() && fill->isBeforeInBlock(dot) && dot->isBeforeInBlock(load) &&
      load.getMemRef()==stack.getResult() && ret && ret.getOperand(0)==load.getResult()) ||
      fail(error,"DOT scratch initialization, accumulation, final load or SSA return changed");
}
bool checkedLLVM(llvm::Module &m,P p,bool asan,std::string &error) {
  const auto *name=strictScalarSymbolV1(p); const bool dot=p==P::Dot;
  auto *fn=m.getFunction(name), *wrap=m.getFunction(std::string("_mlir_ciface_")+name);
  if (!fn || fn->isDeclaration() || fn->isVarArg() || !fn->getReturnType()->isFloatTy() ||
      fn->arg_size()!=(dot?10u:2u) || m.size()!=(dot?2u:1u) || !m.global_empty() ||
      !m.alias_empty() || !m.ifunc_empty() || m.getTargetTriple().str()!=kCpuTargetV1 ||
      (dot && (!wrap || wrap->isDeclaration() || wrap->isVarArg() || wrap->arg_size()!=2 ||
               !wrap->getReturnType()->isFloatTy()))) return fail(error,"private scalar LLVM ABI mismatch");
  unsigned products=0,sums=0,calls=0,floatScratch=0,indexScratch=0;
  for (auto &f : m) {
    if (asan) f.addFnAttr(llvm::Attribute::SanitizeAddress);
    for (auto &arg : f.args()) {
      auto *type=arg.getType();
      const bool pointer=dot && (&f==wrap || arg.getArgNo()%5<2);
      if (f.getAttributes().getParamAttrs(arg.getArgNo()).hasAttributes() ||
          (pointer ? !type->isPointerTy() || type->getPointerAddressSpace()!=0 :
           dot ? !type->isIntegerTy(64) : !type->isFloatTy())) return fail(error,"private scalar argument mismatch");
    }
    for (auto &block : f) for (auto &i : block) {
      if (auto *alloc=llvm::dyn_cast<llvm::AllocaInst>(&i)) {
        // The pinned memref.dim lowering also materializes one fixed i64
        // index array. Neither user extents nor strides size either alloca.
        auto *n=llvm::dyn_cast<llvm::ConstantInt>(alloc->getArraySize());
        auto *t=alloc->getAllocatedType();
        if (!dot || &f!=fn || !n || !n->isOne()) return fail(error,"unbounded scalar-stack allocation");
        if (t->isFloatTy()) ++floatScratch;
        else if (auto *array=llvm::dyn_cast<llvm::ArrayType>(t); array && array->getNumElements()==1 &&
                 array->getElementType()->isIntegerTy(64)) ++indexScratch;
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
  return (floatScratch==unsigned(dot) && indexScratch<=unsigned(dot) &&
          products==unsigned(p!=P::Add) && sums==unsigned(p!=P::Mul) && calls==unsigned(dot) &&
          !llvm::verifyModule(m)) || fail(error,"strict outlined LLVM footprint changed");
}
GemmArtifactV1 lowerOwned(mlir::MLIRContext &ctx,Module actual,P p,bool asan) {
  GemmArtifactV1 a;
  if (llvm::StringRef(LLVM_VERSION_STRING)!="21.1.8" || !actual || actual->getContext()!=&ctx ||
      !strictScalarSymbolV1(p)) { fail(a.error,"requires coherent LLVM 21.1.8 and a compiler-owned primitive"); return a; }
  if (!exact(*actual,p,a.error)) return a;
  auto semantic=cr::buildModule(primitive(p),ctx);
  if (!semantic) { a.error=semantic.error; return a; }
  a.semantic_ir=cr::printModule(*semantic.module); a.structured_ir=cr::printModule(*actual);
  if (p==P::Dot && !bufferizeDot(*actual,a.error)) return a;
  a.scheduled_ir=a.bufferized_ir=cr::printModule(*actual);
  auto fn=*actual->getOps<mlir::func::FuncOp>().begin();
  mlir::OpBuilder b(&ctx);
  if (p==P::Dot) fn->setAttr("llvm.emit_c_interface",b.getUnitAttr());
  (*actual)->setAttr("llvm.target_triple",b.getStringAttr(kCpuTargetV1));
  mlir::PassManager pm(&ctx);
  if (p==P::Dot) {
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
  if (!checkedLLVM(*result,p,asan,a.error)) return a;
  llvm::raw_string_ostream stream(a.llvm_ir); result->print(stream,nullptr); stream.flush();
  a.manifest="schema=matcore-builtin-strict-scalar-v1\nsource_authority=none_builtin_primitive_only\n"
      "toolchain=21.1.8\nprofile=strict_f32\ntarget="+std::string(kCpuTargetV1)+"\nleaf_symbol="+
      strictScalarSymbolV1(p)+"\nresult=f32\nbufferization="+
      (p==P::Dot ? "one_shot_fixed_scalar_stack" : "identity_scalar_ssa")+
      "\nheap_allocations=0\nprivate_f32_stack_scratch="+
      (p==P::Dot ? "1" : "0")+"\naddress_sanitizer="+(asan ? "function_attributes":"off")+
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
} // namespace matcore::mdslc::cpu_candidate
