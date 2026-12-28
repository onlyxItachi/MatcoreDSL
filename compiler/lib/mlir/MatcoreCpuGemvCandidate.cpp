#include "MatcoreCpuGemvCandidate.h"
#include "MatcoreBufferizedGemmHandoff.h"
#include "MatcoreClosedRegion.h"
#include "MatcoreContractionModel.h"
#include "StrictReductionCarry.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/Transforms/Bufferize.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotModuleBufferize.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/Verifier.h"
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
namespace cr = closed_region;
using O = cr::MatrixOrientation;
const char *strictGemvSymbolV1(O orientation) {
  switch (orientation) {
  case O::Normal: return "__matcore_strict_gemv_normal_f32_v1";
  case O::Transpose: return "__matcore_strict_gemv_transpose_f32_v1";
  }
  return nullptr;
}
namespace {
using Module = mlir::OwningOpRef<mlir::ModuleOp>;
std::string digest(llvm::StringRef text) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(text)), true);
}
bool fail(std::string &error, const char *reason) {
  error = std::string("strict CPU GEMV: ") + reason;
  return false;
}
cr::Program primitive(O o) {
  cr::Program p;
  p.source_identity = std::string("matcore-builtin:") + strictGemvSymbolV1(o);
  const auto contract = p.source_identity + ":dense-f32,positive-zero,increasing-k,separate-mul-add";
  p.source_sha256 = digest(contract);
  p.source_files = {{1, p.source_identity, p.source_sha256, contract.size()}};
  p.header_sha256 = digest("no-source-header:compiler-owned-primitive");
  p.compiler_identity = "matcore-cpu-gemv:LLVM-" LLVM_VERSION_STRING;
  cr::Region r;
  r.name = "strict_gemv_primitive";
  r.site = {0,1,1,1,1};
  r.resources = {{1,"a",0}, {2,"x",1,cr::ValueType::tensor(cr::ElementType::F32,1)}};
  r.shape_parameters = {{1,"rows",2},{2,"columns",3}};
  const cr::Dimension rows{cr::Dimension::Kind::ShapeParameter,0,1};
  const cr::Dimension columns{cr::Dimension::Kind::ShapeParameter,0,2};
  cr::Operation a,x,y;
  a.site = {1,1,1,2,1}; a.resource = a.result = 1; a.read_extents = {rows,columns};
  x.site = {2,1,1,3,1}; x.resource = x.result = 2; x.read_extents = {o == O::Normal ? columns : rows};
  y.site = {3,1,1,4,1}; y.kind = cr::Operation::Kind::Gemv; y.orientation = o;
  y.lhs = 1; y.rhs = 2; y.result = 3;
  r.body = {a,x,y}; p.regions.push_back(std::move(r));
  return p;
}

// A single definition of the scalar arithmetic and destination flow, with
// logical operand maps/iterator kinds taken only from MatcoreContractionModel.
// The memref form is an independent expectation for One-Shot's actual output.
Module expected(mlir::MLIRContext &ctx, O o, bool buffers) {
  if (!strictGemvSymbolV1(o)) return {};
  mlir_bridge::registerBufferizedGemmHandoffDialectsV1(ctx);
  const auto model = mlir_bridge::buildCanonicalContractionTopologyV1(ctx,
      mlir_bridge::StandardLinearAlgebraOperationV1::Gemv, o == O::Transpose ?
      mlir_bridge::MatrixOrientationV1::Transpose : mlir_bridge::MatrixOrientationV1::Normal);
  if (!model) return {};
  mlir::OpBuilder b(&ctx);
  auto loc = b.getUnknownLoc();
  Module module = mlir::ModuleOp::create(loc);
  llvm::SmallVector<mlir::Type> types;
  for (auto rank : model.topology.operand_ranks) {
    llvm::SmallVector<int64_t> dims(rank, mlir::ShapedType::kDynamic);
    if (buffers) types.push_back(mlir::MemRefType::get(dims, b.getF32Type()));
    else types.push_back(mlir::RankedTensorType::get(dims, b.getF32Type()));
  }
  auto fn = mlir::func::FuncOp::create(loc, strictGemvSymbolV1(o), b.getFunctionType(types, {types[2]}));
  module->push_back(fn);
  auto *block = fn.addEntryBlock();
  b.setInsertionPointToStart(block);
  auto zero = mlir::arith::ConstantOp::create(b,loc,b.getF32FloatAttr(0.0));
  auto fill = mlir::linalg::FillOp::create(b,loc,mlir::ValueRange{zero},mlir::ValueRange{block->getArgument(2)});
  llvm::SmallVector<mlir::Type> results;
  if (!buffers) results.push_back(types[2]);
  mlir::Value out = block->getArgument(2);
  if (!buffers) out = fill->getResult(0);
  auto gemv = mlir::linalg::GenericOp::create(b,loc,mlir::TypeRange(results),
      mlir::ValueRange{block->getArgument(0),block->getArgument(1)}, mlir::ValueRange{out},
      model.topology.indexing_maps, model.topology.iterator_types, "", "",
      [](mlir::OpBuilder &b, mlir::Location loc, mlir::ValueRange args) {
        auto product = mlir::arith::MulFOp::create(b,loc,args[0],args[1]);
        auto sum = mlir::arith::AddFOp::create(b,loc,args[2],product);
        mlir::linalg::YieldOp::create(b,loc,mlir::ValueRange{sum});
      });
  if (!buffers) out = gemv->getResult(0);
  mlir::func::ReturnOp::create(b,loc,mlir::ValueRange{out});
  return module;
}
bool exact(mlir::ModuleOp m, O o, bool buffers, std::string &error) {
  if (!m || mlir::failed(mlir::verify(m))) return fail(error,"invalid mathematical island");
  auto reference = expected(*m.getContext(),o,buffers);
  return (reference && mlir::OperationEquivalence::isEquivalentTo(m,*reference,
      mlir::OperationEquivalence::IgnoreLocations)) || fail(error,buffers ?
      "One-Shot changed the exact allocation-free output destination or arithmetic" :
      "transported tensor body differs from the strict orientation, types, SSA operands or numerical law");
}

bool checkedLLVM(llvm::Module &m, O o, bool asan, std::string &error) {
  const auto name = strictGemvSymbolV1(o);
  auto *fn = m.getFunction(name), *wrap = m.getFunction(std::string("_mlir_ciface_") + name);
  if (!fn || !wrap || m.size() != 2 || !m.global_empty() || !m.alias_empty() || !m.ifunc_empty() ||
      fn->isDeclaration() || wrap->isDeclaration() || fn->arg_size() != 17 || wrap->arg_size() != 3 ||
      !fn->getReturnType()->isVoidTy() || !wrap->getReturnType()->isVoidTy() ||
      fn->isVarArg() || wrap->isVarArg() || m.getTargetTriple().str() != kCpuTargetV1)
    return fail(error,"invalid rank-(2,1,1) leaf/wrapper ABI");
  // memref rank 2 -> 7 fields, rank 1 -> 5. No descriptor-pointer noalias
  // assumption, no input/input disjointness, no alignment preconditions added.
  for (auto &arg : fn->args()) {
    const unsigned i = arg.getArgNo();
    const bool ptr = i < 2 || i == 7 || i == 8 || i == 12 || i == 13;
    if ((ptr ? !arg.getType()->isPointerTy() || arg.getType()->getPointerAddressSpace() != 0 :
               !arg.getType()->isIntegerTy(64)) || fn->getAttributes().getParamAttrs(i).hasAttributes())
      return fail(error,"expanded private descriptor field changed");
  }
  for (auto &arg : wrap->args())
    if (!arg.getType()->isPointerTy() || arg.getType()->getPointerAddressSpace() != 0 ||
        wrap->getAttributes().getParamAttrs(arg.getArgNo()).hasAttributes())
      return fail(error,"wrapper does not take plain descriptor pointers");
  unsigned products = 0, sums = 0, calls = 0;
  for (auto &f : m) {
    if (asan) f.addFnAttr(llvm::Attribute::SanitizeAddress);
    for (auto &block : f) for (auto &i : block) {
      if (auto *floating = llvm::dyn_cast<llvm::FPMathOperator>(&i); floating && floating->getFastMathFlags().any())
        return fail(error,"forbidden fast-math permissions");
      if (i.getOpcode() == llvm::Instruction::FMul || i.getOpcode() == llvm::Instruction::FAdd) {
        if (&f != fn || !i.getType()->isFloatTy()) return fail(error,"wrong arithmetic owner or dtype");
        products += i.getOpcode() == llvm::Instruction::FMul;
        sums += i.getOpcode() == llvm::Instruction::FAdd;
      }
      if (auto *call = llvm::dyn_cast<llvm::CallBase>(&i)) {
        if (&f != wrap || call->getCalledFunction() != fn) return fail(error,"allocation, provider or unknown call");
        ++calls;
      }
    }
  }
  return (products == 1 && sums == 1 && calls == 1 && !llvm::verifyModule(m)) ||
      fail(error,"strict arithmetic footprint or final LLVM verification failed");
}

GemmArtifactV1 lowerOwned(mlir::MLIRContext &ctx, Module actual, O o, bool asan, bool carry) {
  GemmArtifactV1 a;
  if (llvm::StringRef(LLVM_VERSION_STRING) != "21.1.8" || !actual || actual->getContext() != &ctx ||
      !strictGemvSymbolV1(o)) { fail(a.error,"requires coherent 21.1.8 and one valid oriented mathematical island"); return a; }
  if (!exact(*actual,o,false,a.error)) return a;
  auto semantic = cr::buildModule(primitive(o),ctx);
  if (!semantic) { a.error = semantic.error; return a; }
  a.semantic_ir = cr::printModule(*semantic.module);
  a.structured_ir = cr::printModule(*actual);
  mlir::bufferization::OneShotBufferizationOptions opts;
  opts.allowUnknownOps = false; opts.bufferizeFunctionBoundaries = true; opts.copyBeforeWrite = false;
  opts.setFunctionBoundaryTypeConversion(mlir::bufferization::LayoutMapOption::IdentityLayoutMap);
  mlir::bufferization::BufferizationState state;
  mlir::bufferization::BufferizationStatistics stats;
  if (mlir::failed(mlir::bufferization::runOneShotModuleBufferize(*actual,opts,state,&stats)) ||
      stats.numBufferAlloc || stats.numBufferDealloc || stats.numTensorOutOfPlace) {
    fail(a.error,"One-Shot did not preserve in-place destination"); return a;
  }
  if (!exact(*actual,o,true,a.error)) return a;
  a.scheduled_ir = a.bufferized_ir = cr::printModule(*actual);
  auto fn = *actual->getOps<mlir::func::FuncOp>().begin();
  // Exact memref envelope above ends by returning precisely destination #2.
  mlir::OpBuilder b(&ctx);
  fn.getBody().front().getTerminator()->setOperands({});
  fn.setType(b.getFunctionType(fn.getArgumentTypes(),{}));
  fn->setAttr("llvm.emit_c_interface",b.getUnitAttr());
  (*actual)->setAttr("llvm.target_triple",b.getStringAttr(kCpuTargetV1));
  mlir::PassManager pm(&ctx);
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  pm.addPass(mlir::createLowerAffinePass());
  if (carry) {
    if (mlir::failed(pm.run(*actual))) { fail(a.error,"GEMV loop lowering failed"); return a; }
    pm.clear();
    const unsigned normal[] = {0,1}, transposed[] = {1,0};
    if (!carryStrictReduction(fn, o == O::Normal ? llvm::ArrayRef(normal) : llvm::ArrayRef(transposed),
                              {1}, a.error)) return a;
    a.scheduled_ir = cr::printModule(*actual);
  }
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createArithToLLVMConversionPass()); pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass()); pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm.run(*actual))) { fail(a.error,"fixed upstream scalar lowering failed"); return a; }
  mlir::registerBuiltinDialectTranslation(ctx); mlir::registerLLVMDialectTranslation(ctx);
  llvm::LLVMContext llvmContext;
  auto llvm = mlir::translateModuleToLLVMIR(*actual,llvmContext);
  if (!llvm || !checkedLLVM(*llvm,o,asan,a.error)) {
    if (a.error.empty()) fail(a.error,"upstream LLVM translation failed");
    return a;
  }
  llvm::raw_string_ostream stream(a.llvm_ir); llvm->print(stream,nullptr); stream.flush();
  a.manifest = "schema=matcore-builtin-strict-cpu-gemv-v1\nsource_authority=none_builtin_primitive_only\n"
      "toolchain=21.1.8\ntarget=" + std::string(kCpuTargetV1) + "\nprofile=strict_f32\norientation=" +
      (o == O::Normal ? "normal" : "transpose") + "\nleaf_symbol=" + strictGemvSymbolV1(o) +
      "\nschedule=scalar-output-k" + (carry ? "-carry-v1" : "") +
      "\ncaller_guards=retained_not_discharged\ntensor_allocations=0\ncopies=0\n"
      "input_input_alias=permitted\npublication=none\naddress_sanitizer=" + (asan ? "function_attributes" : "off") +
      "\nsemantic_sha256=" + digest(a.semantic_ir) + "\nstructured_sha256=" + digest(a.structured_ir) +
      "\nbufferized_sha256=" + digest(a.bufferized_ir) + "\nscheduled_sha256=" + digest(a.scheduled_ir) +
      "\nllvm_sha256=" + digest(a.llvm_ir) + "\n";
  return a;
}
} // namespace

Module RegionStrictGemvOutlineV1::seed(mlir::MLIRContext &ctx, O o) { return expected(ctx,o,false); }
bool verifyStrictGemvStructuredV1(mlir::ModuleOp m, O o, std::string &error) {
  error.clear(); return exact(m,o,false,error);
}
GemmArtifactV1 issueStrictGemvArtifactV1(mlir::MLIRContext &ctx, O o, bool asan) {
  return lowerOwned(ctx,RegionStrictGemvOutlineV1::seed(ctx,o),o,asan,false);
}
GemmArtifactV1 RegionStrictGemvOutlineV1::lower(mlir::MLIRContext &ctx, Module actual, O o, bool asan, bool carry) {
  return lowerOwned(ctx,std::move(actual),o,asan,carry);
}
} // namespace matcore::mdslc::cpu_candidate
