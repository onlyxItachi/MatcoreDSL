#include "MatcoreCpuFusedGemmCandidate.h"
#include "MatcoreCpuGemmCandidate.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Verifier.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/SourceMgr.h"
#include <iostream>
#include <string_view>
#include <vector>

namespace candidate = matcore::mdslc::cpu_candidate;
int checks = 0, failures = 0;
void check(bool condition, const std::string &label) {
  ++checks;
  if (!condition) { ++failures; std::cerr << "FAIL " << label << '\n'; }
}
int main(int argc, char **argv) {
  mlir::MLIRContext context;
  if (argc == 2 && (std::string_view(argv[1]) == "--inspect-mkn-raw-normal" ||
                    std::string_view(argv[1]) == "--inspect-mkn-raw-asan")) {
    std::string error;
    auto raw = candidate::inspectBuiltinPairMknRawLLVMV1(context, std::string_view(argv[1]) == "--inspect-mkn-raw-asan", error);
    if (raw.empty()) { std::cerr << error << '\n'; return 1; }
    std::cerr << error << '\n';
    std::cout << raw;
    return 0;
  }
  const bool stageOnly = argc == 2 && std::string_view(argv[1]) == "--row-contiguous-stage";
  if (argc != 1 && !stageOnly) return 2;
  auto stages = candidate::buildStrictFusedGemmStagesV1(context);
  check(bool(stages), "closed pair derivation: " + stages.error);
  if (!stages) return 1;
  std::string error;
  check(candidate::verifyStrictFusedGemmStructuredV1(*stages.structured, error), "exact structured pair");
  check(candidate::verifyStrictFusedGemmScheduledV1(*stages.scheduled, error), "exact row-panel tensor schedule");
  check(candidate::verifyStrictFusedGemmBufferizedV1(*stages.bufferized, error), "exact caller workspace buffer schedule");
  auto row = candidate::deriveStrictFusedGemmRowContiguousV1(*stages.bufferized, error);
  check(bool(row), "postbuffer MKN pair derives: " + error);
  if (!row) return 1;
  check(candidate::verifyStrictFusedGemmBufferizedV1(*stages.bufferized, error), "original buffer graph survives intact");
  check(candidate::verifyStrictFusedGemmRowContiguousV1(*row, error), "exact MKN pair");
  check(!candidate::verifyStrictFusedGemmRowContiguousV1(*stages.bufferized, error) &&
        !candidate::verifyStrictFusedGemmBufferizedV1(*row, error) &&
        !candidate::verifyStrictGemmRowContiguousV1(*row, error), "old pair or single verifiers cannot substitute");
  auto rejectRow = [&](auto mutate, const std::string &label) {
    mlir::OwningOpRef<mlir::ModuleOp> bad = row->clone();
    llvm::SmallVector<mlir::linalg::GenericOp> dots;
    bad->walk([&](mlir::linalg::GenericOp g) { dots.push_back(g); });
    if (dots.size() != 2) { check(false, "missing exact pair generics"); return; }
    mutate(*bad, dots[0], dots[1]);
    check(mlir::succeeded(mlir::verify(*bad)), label + " (mutation must itself be valid MLIR)");
    check(!candidate::verifyStrictFusedGemmRowContiguousV1(*bad, error) && !error.empty(), label);
  };
  for (bool producer : {true, false}) {
    auto rejectScalar = [&](auto mutate, const char *label) {
      rejectRow([&](auto, mlir::linalg::GenericOp a, mlir::linalg::GenericOp b) {
        (producer ? a : b).walk(mutate);
      }, std::string(producer ? "producer " : "consumer ") + label);
    };
    auto swapOperands = [](mlir::Operation *op) {
      auto lhs = op->getOperand(0);
      op->setOperand(0, op->getOperand(1));
      op->setOperand(1, lhs);
    };
    rejectScalar([&](mlir::arith::MulFOp op) { swapOperands(op); }, "swapped f32 product inputs");
    rejectScalar([&](mlir::arith::AddFOp op) { swapOperands(op); }, "swapped f32 accumulator and product");
    rejectScalar([](mlir::arith::MulFOp op) { op.setFastmath(mlir::arith::FastMathFlags::contract); },
                 "f32 product permits contraction");
    rejectScalar([](mlir::arith::AddFOp op) { op.setFastmath(mlir::arith::FastMathFlags::reassoc); },
                 "f32 sum permits reassociation");
    rejectRow([&](auto, auto a, auto b) {
      auto g = producer ? a : b;
      auto maps = llvm::to_vector(g.getIndexingMapsAttr().getValue());
      auto *ctx = g.getContext();
      maps[0] = mlir::AffineMapAttr::get(mlir::AffineMap::get(3, 0,
          {mlir::getAffineDimExpr(1, ctx), mlir::getAffineDimExpr(0, ctx)}, ctx));
      g.setIndexingMapsAttr(mlir::ArrayAttr::get(ctx, maps));
    }, "transposed actual input map");
    rejectRow([&](auto, auto a, auto b) {
      auto g = producer ? a : b;
      auto it = llvm::to_vector(g.getIteratorTypesAttr().getValue());
      it[1] = it[2]; // all parallel: well-formed generic, not this reduction
      g.setIteratorTypesAttr(mlir::ArrayAttr::get(g.getContext(), it));
    }, "reduction mislabelled parallel");
  }
  rejectRow([&](mlir::ModuleOp m, auto, auto) {
    // E and the panel share one f32 +0 constant. Change only its sign:
    // no new instruction or redirected SSA edge can explain the refusal.
    m.walk([&](mlir::arith::ConstantOp op) {
      if (op.getResult().getType().isF32())
        op.setValueAttr(mlir::FloatAttr::get(mlir::Float32Type::get(&context), -0.0));
    });
  }, "postbuffer E and panel fills use negative zero");
  rejectRow([&](mlir::ModuleOp m, auto a, auto) {
    auto fn = *m.getOps<mlir::func::FuncOp>().begin();
    a->setOperand(2, fn.getArgument(3));
  }, "producer writes E instead of private panel");
  rejectRow([&](mlir::ModuleOp m, auto, auto b) {
    auto fn = *m.getOps<mlir::func::FuncOp>().begin();
    b->setOperand(0, fn.getArgument(0));
  }, "consumer does not read completed panel");
  rejectRow([&](auto, auto a, auto b) { b->setOperand(2, a->getOperand(2)); },
            "consumer updates panel rather than E row subview");
  rejectRow([&](auto, auto a, auto) { mlir::OpBuilder builder(a); builder.clone(*a); }, "extra generic");
  // Buffer operations need no SSA result edge: reversing them is valid MLIR
  // although the consumer reads the panel before producer completion.
  rejectRow([&](auto, auto a, auto b) { a->moveAfter(b); }, "consumer before producer completion");
  rejectRow([&](auto, auto a, auto b) {
    mlir::OpBuilder builder(b); builder.setInsertionPointAfter(b); builder.clone(*a);
  }, "consumer interleaved between writes to the panel");
  if (stageOnly) return failures ? 1 : 0;
  check(!candidate::verifyStrictFusedGemmStructuredV1(*stages.semantic, error), "semantic inspection is not a candidate");
  check(!candidate::verifyStrictGemmStructuredV1(*stages.structured, error), "old single-GEMM verifier is not relaxed");
  check(!candidate::verifyStrictFusedGemmStructuredV1(*stages.scheduled, error), "scheduled graph cannot impersonate original pair");
  auto verify = [&](int stage, mlir::ModuleOp m) {
    return stage == 0 ? candidate::verifyStrictFusedGemmStructuredV1(m, error) :
        stage == 1 ? candidate::verifyStrictFusedGemmScheduledV1(m, error) : candidate::verifyStrictFusedGemmBufferizedV1(m, error);
  };
  auto clone = [&](int stage) { return mlir::OwningOpRef<mlir::ModuleOp>((stage == 0 ? stages.structured : stage == 1 ? stages.scheduled : stages.bufferized)->clone()); };
  auto reject = [&](int stage, auto mutate, const std::string &label) {
    auto bad = clone(stage); mutate(*bad);
    check(!verify(stage, *bad) && !error.empty(), label);
  };
  for (int stage = 0; stage < 3; ++stage) {
    reject(stage, [&](mlir::ModuleOp m) { m->setAttr("mdsl.execution_authority", mlir::StringAttr::get(&context, "trusted")); }, "forged authority");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::linalg::MatmulOp op) { op->setAttr("mdsl.noalias", mlir::UnitAttr::get(&context)); }); }, "forged nested alias evidence");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::arith::ConstantOp op) { if (op.getResult().getType().isF32()) op.setValueAttr(mlir::FloatAttr::get(mlir::Float32Type::get(&context), -0.0)); }); }, "negative-zero seed");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::arith::MulFOp op) { op.setFastmath(mlir::arith::FastMathFlags::contract); }); }, "FMA permission");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::arith::AddFOp op) { op.setFastmath(mlir::arith::FastMathFlags::reassoc); }); }, "reduction reassociation");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::arith::AddFOp op) { auto lhs = op.getLhs(); op->setOperand(0, op.getRhs()); op->setOperand(1, lhs); }); }, "commuted accumulator cannot hide in graph equivalence");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::linalg::MatmulOp op) { auto lhs = op.getDpsInputs()[0]; op->setOperand(0, op.getDpsInputs()[1]); op->setOperand(1, lhs); }); }, "lhs/rhs orientation");
    reject(stage, [&](mlir::ModuleOp m) { auto fn = *m.getOps<mlir::func::FuncOp>().begin(); fn.setName("foreign_pair"); }, "foreign symbol");
    reject(stage, [&](mlir::ModuleOp m) {
      auto fn = *m.getOps<mlir::func::FuncOp>().begin(); mlir::OpBuilder b(&context);
      b.setInsertionPointToStart(&fn.getBody().front()); mlir::arith::ConstantOp::create(b, fn.getLoc(), b.getF32FloatAttr(9.0));
    }, "extra operation");
  }
  reject(0, [&](mlir::ModuleOp m) {
    std::vector<mlir::linalg::MatmulOp> products; m.walk([&](mlir::linalg::MatmulOp op) { products.push_back(op); });
    products[1]->setOperand(1, products[0].getResult(0));
  }, "C*C is not a single-use lhs chain");
  for (int stage : {1, 2}) {
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::arith::ConstantIndexOp op) { if (op.value() == 4) op.setValueAttr(mlir::IntegerAttr::get(mlir::IndexType::get(&context), 8)); }); }, "changed row tile size");
    reject(stage, [&](mlir::ModuleOp m) { m.walk([&](mlir::affine::AffineMinOp op) { op->setAttr("unexpected", mlir::UnitAttr::get(&context)); }); }, "unreviewed affine footprint");
  }
  reject(1, [&](mlir::ModuleOp m) {
    mlir::Value rows; m.walk([&](mlir::tensor::DimOp op) { if (op.getConstantIndex() == 0) rows = op.getResult(); });
    m.walk([&](mlir::tensor::EmptyOp op) { op->setOperand(0, rows); });
  }, "full intermediate instead of row panel");
  reject(2, [&](mlir::ModuleOp m) {
    auto fn = *m.getOps<mlir::func::FuncOp>().begin();
    m.walk([&](mlir::memref::ReinterpretCastOp op) { op->setOperand(0, fn.getArgument(3)); });
  }, "scratch substituted by output");
  reject(2, [&](mlir::ModuleOp m) { m.walk([&](mlir::memref::ReinterpretCastOp op) { op->setOperand(2, op->getOperand(1)); }); }, "wrong panel column extent");
  reject(2, [&](mlir::ModuleOp m) {
    auto fn = *m.getOps<mlir::func::FuncOp>().begin(); mlir::OpBuilder b(&context); b.setInsertionPointToStart(&fn.getBody().front());
    mlir::memref::AllocaOp::create(b, fn.getLoc(), mlir::MemRefType::get({4}, b.getF32Type()));
  }, "hidden stack tensor allocation");

  auto first = candidate::issueStrictFusedGemmArtifactV1(context, false);
  auto second = candidate::issueStrictFusedGemmArtifactV1(context, false);
  auto sanitized = candidate::issueStrictFusedGemmArtifactV1(context, true);
  check(bool(first), "LLVM artifact issued: " + first.error);
  check(first && first.manifest.find("inner_schedule_recipe=both_postbuffer_generalize_mkn_v1\n") != std::string::npos,
        "issued CPU pair identifies both postbuffer MKN contractions");
  check(second && first.llvm_ir == second.llvm_ir && first.manifest == second.manifest, "deterministic closed issuance");
  check(sanitized && sanitized.llvm_ir.find("sanitize_address") != std::string::npos, "actual generated-function sanitizer attribute");
  check(first.semantic_ir.find("inspection_only_no_execution") != std::string::npos && first.manifest.find("source_authority=none_builtin_primitive_only") != std::string::npos, "no source authority");
  if (!first) return 1;
  llvm::LLVMContext llvmContext;
  auto parse = [&]() { llvm::SMDiagnostic diagnostic; return llvm::parseAssemblyString(first.llvm_ir, diagnostic, llvmContext); };
  for (bool asan : {false, true}) {
    const auto &artifact = asan ? sanitized : first;
    llvm::SMDiagnostic diagnostic;
    auto m = llvm::parseAssemblyString(artifact.llvm_ir, diagnostic, llvmContext);
    check(m && candidate::verifyStrictFusedGemmLLVMV1(*m, asan, error), "issued LLVM reparses under matching recipe");
    if (!m) return 1;
    check(!candidate::verifyStrictFusedGemmLLVMV1(*m, !asan, error), "wrong instrumentation recipe refused");
    const auto *leaf = m->getFunction(candidate::kStrictFusedGemmSymbolV1);
    const auto *wrapper = m->getFunction(candidate::kStrictFusedGemmCInterfaceV1);
    bool exact = leaf && wrapper && leaf->arg_size() == 35 && wrapper->arg_size() == 5;
    if (exact) {
      for (unsigned i = 0; i < 35; ++i) {
        auto attrs = leaf->getAttributes().getParamAttrs(i);
        exact &= i == 22 || i == 29 ? attrs.getNumAttributes() == 1 && attrs.hasAttribute(llvm::Attribute::NoAlias)
                                    : !attrs.hasAttributes();
      }
      for (unsigned i = 0; i < 5; ++i) exact &= !wrapper->getAttributes().getParamAttrs(i).hasAttributes();
    }
    check(exact && artifact.manifest.find("llvm_private_data_recipe=aligned_E22_workspace29_noalias_v1\n") != std::string::npos,
          "only aligned E/panel data carry the private disjointness recipe");
  }
  auto llvmReject = [&](auto mutate, const std::string &label) {
    auto bad = parse(); if (!bad) { check(false, "cannot parse issued LLVM"); return; }
    mutate(*bad); check(!candidate::verifyStrictFusedGemmLLVMV1(*bad, false, error) && !error.empty(), label);
  };
  llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->setName("foreign"); }, "foreign LLVM leaf");
  llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->setLinkage(llvm::GlobalValue::WeakAnyLinkage); }, "replaceable weak LLVM leaf");
  for (unsigned i : {1U, 8U, 15U, 21U, 28U})
    llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->addParamAttr(i, llvm::Attribute::NoAlias); }, "input or allocated base noalias not permitted");
  llvmReject([&](llvm::Module &m) {
    auto *leaf = m.getFunction(candidate::kStrictFusedGemmSymbolV1);
    leaf->removeParamAttr(22, llvm::Attribute::NoAlias);
    leaf->removeParamAttr(29, llvm::Attribute::NoAlias);
  }, "original unattributed baseline is not the final revised recipe");
  for (unsigned i : {22U, 29U}) {
    llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->removeParamAttr(i, llvm::Attribute::NoAlias); }, "missing private aligned data fact");
    llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->addParamAttr(i, llvm::Attribute::NonNull); }, "no additional pointer facts");
    llvmReject([&](llvm::Module &m) {
      for (auto &b : *m.getFunction(candidate::kStrictFusedGemmCInterfaceV1)) for (auto &inst : b)
        if (auto *c = llvm::dyn_cast<llvm::CallInst>(&inst)) { c->setArgOperand(i, c->getArgOperand(i - 1)); return; }
    }, "allocated cannot replace aligned even if pointer addresses happen to match");
  }
  llvmReject([&](llvm::Module &m) {
    m.getFunction(candidate::kStrictFusedGemmCInterfaceV1)->addParamAttr(3, llvm::Attribute::NoAlias);
  }, "no C-interface descriptor disjointness");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmCInterfaceV1)) for (auto &inst : b)
      if (auto *c = llvm::dyn_cast<llvm::CallInst>(&inst)) { c->addParamAttr(22, llvm::Attribute::NoAlias); return; }
  }, "disjointness is issued only on the mathematical definition, not the wrapper callsite");
  llvmReject([&](llvm::Module &m) {
    auto *leaf = m.getFunction(candidate::kStrictFusedGemmSymbolV1);
    for (auto &b : *leaf) for (auto &inst : b)
      if (auto *l = llvm::dyn_cast<llvm::LoadInst>(&inst); l && l->getType()->isIntegerTy(64)) { l->setOperand(0, leaf->getArg(21)); return; }
  }, "integer metadata cannot secretly access caller storage");
  llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->addFnAttr("target-features", "+avx2"); }, "unissued target features");
  llvmReject([&](llvm::Module &m) { m.getFunction(candidate::kStrictFusedGemmSymbolV1)->addFnAttr("no-nans-fp-math", "true"); }, "unsafe non-instruction FP permission");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmSymbolV1)) for (auto &i : b)
      if (i.getOpcode() == llvm::Instruction::Add && i.getOperand(1)->getType()->isIntegerTy(64) && llvm::isa<llvm::ConstantInt>(i.getOperand(1))) {
        i.setOperand(1, llvm::ConstantInt::get(i.getOperand(1)->getType(), 9)); return;
      }
  }, "integer loop increment/bound corruption");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmSymbolV1)) for (auto &i : b)
      if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&i); gep && gep->getNumIndices() == 1) {
        gep->setOperand(1, llvm::ConstantInt::get(llvm::Type::getInt64Ty(llvmContext), 0)); return;
      }
  }, "float element address corruption");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmSymbolV1)) for (auto &i : b) if (i.getOpcode() == llvm::Instruction::FMul) i.setHasAllowContract(true);
  }, "LLVM FMA permission");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmSymbolV1)) for (auto &i : b) if (i.getOpcode() == llvm::Instruction::FAdd) { auto *lhs = i.getOperand(0); i.setOperand(0, i.getOperand(1)); i.setOperand(1, lhs); }
  }, "LLVM accumulator orientation");
  llvmReject([&](llvm::Module &m) {
    auto *leaf = m.getFunction(candidate::kStrictFusedGemmSymbolV1);
    for (auto &b : *leaf) for (auto &i : b) if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i); s && s->getValueOperand()->getType()->isFloatTy()) { s->setOperand(1, leaf->getArg(1)); return; }
  }, "LLVM store into input");
  llvmReject([&](llvm::Module &m) {
    for (auto &b : *m.getFunction(candidate::kStrictFusedGemmSymbolV1)) for (auto &i : b) if (auto *s = llvm::dyn_cast<llvm::StoreInst>(&i); s && llvm::isa<llvm::ConstantFP>(s->getValueOperand())) { s->setOperand(0, llvm::ConstantFP::get(llvmContext, llvm::APFloat(-0.0f))); return; }
  }, "LLVM negative-zero fill");
  llvmReject([&](llvm::Module &m) {
    auto *wrapper = m.getFunction(candidate::kStrictFusedGemmCInterfaceV1);
    for (auto &b : *wrapper) for (auto &i : b) if (auto *call = llvm::dyn_cast<llvm::CallInst>(&i)) { auto *a = call->getArgOperand(1); call->setArgOperand(1, call->getArgOperand(8)); call->setArgOperand(8, a); return; }
  }, "wrapper input binding swap");
  llvmReject([&](llvm::Module &m) {
    auto *leaf = m.getFunction(candidate::kStrictFusedGemmSymbolV1); llvm::IRBuilder<> b(&leaf->getEntryBlock().front());
    auto foreign = m.getOrInsertFunction("malloc", llvm::FunctionType::get(b.getPtrTy(), {b.getInt64Ty()}, false)); b.CreateCall(foreign, {b.getInt64(16)});
  }, "hidden allocator/provider call");
  llvmReject([&](llvm::Module &m) {
    auto *leaf = m.getFunction(candidate::kStrictFusedGemmSymbolV1); llvm::IRBuilder<> b(&leaf->getEntryBlock().front()); b.CreateAlloca(b.getFloatTy(), b.getInt64(32));
  }, "LLVM tensor stack allocation");
  std::cout << checks << " checks, " << failures << " failures\n"; return failures ? 1 : 0;
}
