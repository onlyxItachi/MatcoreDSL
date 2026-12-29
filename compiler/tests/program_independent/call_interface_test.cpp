#include "AuthenticatedHostThunk.h"
#include "llvm/AsmParser/Parser.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SourceMgr.h"
#include <iostream>
#include <stdexcept>
#include <vector>

namespace cg = matcore::mdslc::codegen;
namespace {
constexpr auto symbol = "_Z5firstN7matcore4mdsl7StorageES1_S1_yyy";
struct Calls { llvm::CallBase *clean = nullptr, *effect_altered = nullptr; };
Calls calls(llvm::Module &module) {
  Calls found;
  for (auto &function : module)
    for (auto &block : function)
      for (auto &instruction : block)
        if (auto *call = llvm::dyn_cast<llvm::CallBase>(&instruction))
          if (auto *callee = call->getCalledFunction(); callee && callee->getName() == symbol) {
            auto *&slot = call->hasFnAttr(llvm::Attribute::Memory) ? found.effect_altered : found.clean;
            if (slot) throw std::runtime_error("fixture has duplicate call classification");
            slot = call;
          }
  if (!found.clean || !found.effect_altered)
    throw std::runtime_error("real Clang weakref fixture lacks clean/altered calls");
  return found;
}
std::unique_ptr<llvm::Module> parse(const llvm::MemoryBuffer &source, llvm::LLVMContext &context) {
  llvm::SMDiagnostic diagnostic;
  auto module = llvm::parseAssembly(source.getMemBufferRef(), diagnostic, context);
  if (!module || llvm::verifyModule(*module, &llvm::errs()))
    throw std::runtime_error("fixture must be valid real Clang LLVM");
  return module;
}
llvm::StructType *alterRecord(llvm::Type *type, llvm::LLVMContext &context) {
  auto *record = llvm::cast<llvm::StructType>(type);
  std::vector<llvm::Type *> fields(record->elements().begin(), record->elements().end());
  fields.push_back(llvm::Type::getInt64Ty(context));
  return llvm::StructType::get(context, fields, record->isPacked());
}
}

int main(int argc, char **argv) {
  if (argc != 2) return 2;
  unsigned checks = 0, failures = 0;
  auto check = [&](bool good, const std::string &name) {
    ++checks;
    if (!good) { ++failures; std::cerr << "FAIL " << name << '\n'; }
  };
  try {
    auto bytes = llvm::MemoryBuffer::getFile(argv[1]);
    if (!bytes) return 2;
    llvm::LLVMContext reference_context;
    auto reference = parse(**bytes, reference_context);
    const auto original = calls(*reference);
    check(!original.clean->getCalledFunction()->hasFnAttribute(llvm::Attribute::Memory),
          "target function remains clean despite alias call promise");
    check(cg::sameAuthenticatedHostCallInterface(*original.clean, *original.clean), "clean reflexivity");
    check(!cg::sameAuthenticatedHostCallInterface(*original.clean, *original.effect_altered),
          "actual call-only weakref effect rejected");
    // A packed source header can be rejected before the LLVM declaration
    // comparison. Exercise that independent gate directly, without changing
    // the real fixture's calls or leaving mismatched callers in the probe.
    const auto *witness = original.clean->getCalledFunction();
    if (!witness->isDeclaration()) throw std::runtime_error("expected a foreign declaration");
    for (unsigned index : {0u, 1u}) {
      auto &context = reference_context;
      llvm::Module probe("declaration-abi", context);
      probe.setTargetTriple(reference->getTargetTriple());
      probe.setDataLayout(reference->getDataLayout());
      auto *candidate = llvm::Function::Create(witness->getFunctionType(), witness->getLinkage(),
          witness->getAddressSpace(), witness->getName(), &probe);
      candidate->copyAttributesFrom(witness);
      const bool result = index == 0;
      auto *type = result ? witness->getParamStructRetType(index) : witness->getParamByValType(index);
      auto *record = llvm::dyn_cast_or_null<llvm::StructType>(type);
      const bool indirectStorage = !result && !type && reference->getTargetTriple().isAArch64();
      if (!indirectStorage && (!record || record->isOpaque()))
        throw std::runtime_error("unexpected Result sret or Storage byval record");
      const std::string label = result ? "Result sret" : (record ? "Storage byval" : "Storage indirect");
      auto setRecord = [&](llvm::StructType *replacement) {
        candidate->addParamAttr(index, result
            ? llvm::Attribute::getWithStructRetType(context, replacement)
            : llvm::Attribute::getWithByValType(context, replacement));
      };
      // A distinct record identity with identical fields and packing is valid.
      if (record)
        setRecord(llvm::StructType::create(context, record->elements(), "", record->isPacked()));
      check(!llvm::verifyModule(probe, &llvm::errs()), label + " declaration control is valid LLVM");
      check(cg::sameAuthenticatedHostABI(*candidate, *witness, false), label + " declaration accepted");
      if (record) {
        setRecord(llvm::StructType::create(context, record->elements(), "", !record->isPacked()));
      } else {
        // AArch64's opaque indirect Storage carries no record layout to
        // compare. Adding byval instead changes its argument-passing ABI.
        setRecord(llvm::StructType::get(context, {llvm::Type::getInt64Ty(context)}, false));
      }
      check(!llvm::verifyModule(probe, &llvm::errs()), label + " mismatch is valid LLVM");
      check(!cg::sameAuthenticatedHostABI(*candidate, *witness, false), label + " mismatch rejected");
    }
    for (unsigned mutation = 0; mutation != 11; ++mutation) {
      // Like the real program compiler, both modules belong to one owned
      // context. Attribute identity from unrelated contexts is not this API's
      // input contract; identified record types may still differ here.
      auto &context = reference_context;
      auto module = parse(**bytes, context);
      auto *call = calls(*module).clean;
      check(cg::sameAuthenticatedHostCallInterface(*original.clean, *call),
            "separately parsed sret/byval calls remain equivalent");
      switch (mutation) {
      case 0: call->setCallingConv(llvm::CallingConv::Fast); break;
      case 1: call->addFnAttr(llvm::Attribute::NoFree); break;
      case 2: call->setMemoryEffects(llvm::MemoryEffects::argMemOnly()); break;
      case 3: call->removeFnAttr(llvm::Attribute::NoUnwind); break;
      case 4: call->addParamAttr(0, llvm::Attribute::getWithAlignment(context, llvm::Align(16))); break;
      case 5: call->addParamAttr(1, llvm::Attribute::getWithAlignment(context, llvm::Align(16))); break;
      case 6: {
        // x86 carries the Storage memory type in byval; AArch64 passes an
        // opaque indirect pointer. For the latter, changing that native ABI
        // to byval is the falsifier, not a nonexistent pointee-layout proof.
        auto *type = call->getParamByValType(1);
        auto *changed = type ? alterRecord(type, context)
            : llvm::StructType::get(context, {llvm::Type::getInt64Ty(context)}, false);
        call->addParamAttr(1, llvm::Attribute::getWithByValType(context, changed));
        break;
      }
      case 7: call->addParamAttr(0, llvm::Attribute::getWithStructRetType(context,
        alterRecord(call->getParamStructRetType(0), context))); break;
      case 8: call->addParamAttr(1, llvm::Attribute::NoAlias); break;
      case 9: call->removeParamAttr(0, llvm::Attribute::DeadOnUnwind); break;
      case 10:
        call->setCalledOperand(llvm::ConstantExpr::getAddrSpaceCast(call->getCalledFunction(),
            llvm::PointerType::get(context, 1)));
        break;
      }
      check(!llvm::verifyModule(*module, &llvm::errs()), "mutation remains valid LLVM");
      check(!cg::sameAuthenticatedHostCallInterface(*original.clean, *call),
            "changed call contract rejected (mutation " + std::to_string(mutation) + ")");
    }
  } catch (const std::exception &error) {
    std::cerr << "FAIL exception: " << error.what() << '\n';
    return 1;
  }
  std::cout << "Call-interface checks " << checks << ", failures " << failures << '\n';
  return failures ? 1 : 0;
}
