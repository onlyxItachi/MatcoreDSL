#include "SourcePattern.h"
#include "region_driver_paths.h"
#include "region_driver_identity.h"
#include "ClosedRegionAdmissionInternal.h"
#include "MatcoreCpuGemmCandidate.h"
#include "MatcoreCpuGemvCandidate.h"
#include "MatcoreCpuScalarCandidate.h"
#include "MatcoreCpuFusedGemmCandidate.h"
#include "MlirNativeRegion.h"
#include "GeneralTensor.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Object/Archive.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <string_view>
#include <sys/stat.h>
#include <tuple>

namespace matcore::mdslc::driver {
namespace {
namespace candidate = matcore::mdslc::cpu_candidate;
#if defined(__linux__) && defined(__x86_64__)
constexpr auto machine = llvm::ELF::EM_X86_64;
constexpr auto target = candidate::CpuTargetV1::LinuxX86_64;
#elif defined(__linux__) && defined(__aarch64__) && !defined(__AARCH64EB__)
constexpr auto machine = llvm::ELF::EM_AARCH64;
constexpr auto target = candidate::CpuTargetV1::LinuxAArch64;
#else
#error "Source output patterns require native little-endian Linux x86-64 or AArch64"
#endif

using ElfObject = llvm::object::ELF64LEObjectFile;
std::unique_ptr<llvm::object::ObjectFile> nativeObject(const Artifact &artifact,
                                                     unsigned type) {
  auto parsed = llvm::object::ObjectFile::createObjectFile(
      llvm::MemoryBufferRef(artifact.bytes, "source-pattern compiler artifact"));
  if (!parsed) reject("invalid source-pattern ELF: " + llvm::toString(parsed.takeError()));
  const auto *elf = llvm::dyn_cast<ElfObject>(parsed->get());
  if (!elf || elf->getELFFile().getHeader().e_machine != machine ||
      elf->getELFFile().getHeader().e_type != type)
    reject("source-pattern artifact does not match the native ELF64 target/type");
  return std::move(*parsed);
}

// Linker search paths retain the first occurrence of each directory. Only
// executables load the private bundle; a shared region embeds its leaves.
std::string runtimeSearchPath(const Installation &installation, const fs::path &bundle) {
  std::string result;
  std::set<std::string> seen;
  auto append = [&](const fs::path &directory) {
    const auto dir = directory.string();
    if (!directory.is_absolute() || dir.find_first_of(":;$") != std::string::npos)
      reject(bundle.empty() ? "unsupported shared region runtime search directory"
                            : "unsupported source-pattern executable runtime search directory");
    if (!seen.insert(dir).second) return;
    if (!result.empty()) result += ':';
    result += dir;
  };
  append(installation.runtime.path.parent_path());
  if (!bundle.empty()) append(bundle);
  if (installation.provider) append(installation.provider->path.parent_path());
  for (const auto &artifact : installation.accelerators) append(artifact.path.parent_path());
  return result;
}

struct DynamicInfo {
  std::string soname;
  std::set<std::string> needed;
  bool symbolic = false;
  std::string runpath;
  bool legacy_rpath = false;
};
DynamicInfo dynamicInfo(const ElfObject &elf, bool issued_private = false) {
  DynamicInfo result;
  auto entries = elf.getELFFile().dynamicEntries();
  if (!entries) reject("invalid source-pattern dynamic table: " + llvm::toString(entries.takeError()));
  llvm::StringRef strings;
  for (const auto &section : elf.sections()) {
    auto name = section.getName();
    if (!name) reject("invalid ELF section name: " + llvm::toString(name.takeError()));
    if (*name == ".dynstr") {
      auto contents = section.getContents();
      if (!contents) reject("invalid ELF dynamic strings: " + llvm::toString(contents.takeError()));
      if (!strings.empty()) reject("duplicate ELF dynamic string table");
      strings = *contents;
    }
  }
  if (strings.empty()) reject("source-pattern artifact lacks dynamic strings");
  auto stringAt = [&](std::uint64_t index) {
    if (index >= strings.size()) reject("dynamic string index is out of bounds");
    const auto text = strings.drop_front(index);
    const auto end = text.find('\0');
    if (end == llvm::StringRef::npos || end == 0) reject("invalid empty/unterminated dynamic string");
    return text.take_front(end).str();
  };
  for (const auto &entry : *entries) {
    switch (entry.d_tag) {
    case llvm::ELF::DT_SONAME:
      if (!result.soname.empty()) reject("duplicate source-pattern SONAME");
      result.soname = stringAt(entry.d_un.d_val);
      break;
    case llvm::ELF::DT_NEEDED:
      if (!result.needed.insert(stringAt(entry.d_un.d_val)).second)
        reject("duplicate source-pattern dynamic dependency");
      break;
    case llvm::ELF::DT_SYMBOLIC: result.symbolic = true; break;
    case llvm::ELF::DT_FLAGS:
      result.symbolic |= (entry.d_un.d_val & llvm::ELF::DF_SYMBOLIC) != 0;
      if (entry.d_un.d_val & llvm::ELF::DF_TEXTREL)
        reject("source-pattern DSO has text relocations");
      break;
    case llvm::ELF::DT_TEXTREL: reject("source-pattern DSO has text relocations");
    case llvm::ELF::DT_RPATH:
    case llvm::ELF::DT_RUNPATH:
      // Final executable owns exact pinned loading paths. A private candidate
      // never acquires a search path into the source/build/consumer context.
      if (issued_private) reject("source-pattern DSO unexpectedly contains a loader search path");
      if (entry.d_tag==llvm::ELF::DT_RPATH) result.legacy_rpath = true;
      else {
        if (!result.runpath.empty()) reject("duplicate shared object RUNPATH");
        result.runpath = stringAt(entry.d_un.d_val);
      }
      break;
    default: break;
    }
  }
  return result;
}

using Exports = std::map<std::string, std::tuple<unsigned, unsigned, unsigned>>;
std::string dependencyNames(const std::set<std::string> &names) {
  std::string result = "[";
  for (const auto &name : names) {
    if (result.size() != 1) result += ", ";
    result += name;
  }
  return result + "]";
}
Exports exportSet(const ElfObject &elf) {
  Exports result;
  for (const auto &symbol : elf.getDynamicSymbolIterators()) {
    auto flags = symbol.getFlags();
    auto name = symbol.getName();
    if (!flags || !name) {
      if (!flags) reject("invalid ELF symbol: " + llvm::toString(flags.takeError()));
      reject("invalid ELF symbol name: " + llvm::toString(name.takeError()));
    }
    if (name->empty() || (*flags & llvm::object::SymbolRef::SF_Undefined) ||
        symbol.getBinding() == llvm::ELF::STB_LOCAL) continue;
    if (!result.emplace(name->str(), std::tuple{symbol.getBinding(),
            symbol.getELFType(), symbol.getOther() & 3U}).second)
      reject("duplicate exported source-pattern symbol");
  }
  if (result.empty()) reject("source-pattern DSO has no owning adapter exports");
  return result;
}

bool isSourceMath(SourcePatternRealizationV1 realization) {
  return realization == SourcePatternRealizationV1::GeneralTensor ||
         realization == SourcePatternRealizationV1::RankedMath || realization == SourcePatternRealizationV1::ScalarMath ||
         realization == SourcePatternRealizationV1::VectorMath || realization == SourcePatternRealizationV1::Rank3Math ||
         realization == SourcePatternRealizationV1::MatrixMath || realization == SourcePatternRealizationV1::DenseMath;
}
bool containsMath(const std::vector<closed_region::Operation> &ops,bool vector) {
  using K = closed_region::Operation::Kind;
  return llvm::any_of(ops, [vector](const auto &op) {
    return (vector ? op.kind == K::ElementwiseBinary || op.kind == K::Sum :
            op.kind == K::Dot || op.kind == K::ScalarMul || op.kind == K::ScalarAdd || op.kind == K::PublishScalar) ||
           containsMath(op.then_body,vector) || containsMath(op.else_body,vector);
  });
}
std::set<std::string> leafSymbols(SourcePatternRealizationV1 realization) {
  if (isSourceMath(realization)) {
#if defined(__linux__) && defined(__x86_64__)
    std::set<std::string> result{candidate::kStrictGemmSymbolV1,candidate::kStrictGemmCInterfaceV1};
    for (auto orientation : {closed_region::MatrixOrientation::Normal,closed_region::MatrixOrientation::Transpose}) {
      std::string name = candidate::strictGemvSymbolV1(orientation);
      result.insert(name); result.insert("_mlir_ciface_" + name);
    }
    if (realization != SourcePatternRealizationV1::RankedMath) {
      using P = candidate::StrictScalarPrimitiveV1;
      for (auto p : {P::Dot,P::Mul,P::Add}) {
        std::string name = candidate::strictScalarSymbolV1(p);
        result.insert(name);
        if (p==P::Dot) result.insert("_mlir_ciface_"+name);
      }
    }
    if (realization == SourcePatternRealizationV1::GeneralTensor) result.insert("__matcore_strict_tensor_v2");
    const bool dense = realization == SourcePatternRealizationV1::DenseMath;
    const bool matrix = dense || realization == SourcePatternRealizationV1::MatrixMath;
    const bool rank3 = matrix || realization == SourcePatternRealizationV1::Rank3Math;
    if (rank3 || realization == SourcePatternRealizationV1::VectorMath) {
      auto include=[&](auto v) {
        std::string name=candidate::strictVectorSymbolV1(v);
        result.insert(name); result.insert("_mlir_ciface_"+name);
      };
      for (auto v : candidate::kStrictVectorPrimitivesV1) include(v);
      if (rank3)
        for (auto v : candidate::kStrictRank3PrimitivesV1) include(v);
      if (matrix) for (auto v : candidate::kStrictMatrixPrimitivesV1) include(v);
      if (dense) for (auto v : candidate::kStrictDensePrimitivesV1) include(v);
    }
    return result;
#else
    reject("source-issued ranked math requires native Linux x64");
#endif
  }
  if (realization == SourcePatternRealizationV1::StrictFusedPair)
    return {candidate::kStrictFusedGemmSymbolV1, candidate::kStrictFusedGemmCInterfaceV1};
  if (realization == SourcePatternRealizationV1::StrictAvx2) {
    const std::string symbol = candidate::strictCpuLeafSymbolV1(candidate::StrictCpuIsaV1::AVX2);
    return {symbol, "_mlir_ciface_" + symbol};
  }
  return {candidate::kStrictGemmSymbolV1, candidate::kStrictGemmCInterfaceV1};
}

void verifyKit(const Artifact &kit, SourcePatternRealizationV1 realization) {
  const auto leaves = leafSymbols(realization);
  const bool math = isSourceMath(realization);
  const bool dense = realization == SourcePatternRealizationV1::DenseMath;
  const bool matrix = dense || realization == SourcePatternRealizationV1::MatrixMath;
  const bool rank3 = matrix || realization == SourcePatternRealizationV1::Rank3Math;
  const bool vector = rank3 || realization == SourcePatternRealizationV1::VectorMath;
  const bool general = realization == SourcePatternRealizationV1::GeneralTensor;
  const bool scalar = general || vector || realization == SourcePatternRealizationV1::ScalarMath;
  std::set<std::string> expectedImports, ownedImports;
  for (const auto &name : leaves)
    if (name.starts_with("_mlir_ciface_")) expectedImports.insert(name);
  if (general) expectedImports.insert("__matcore_strict_tensor_v2");
  if (scalar) {
    // These two have a plain C f32 ABI: do not manufacture descriptor
    // wrappers or permit kit imports of any of the expanded memref cores.
    expectedImports.insert(candidate::strictScalarSymbolV1(candidate::StrictScalarPrimitiveV1::Mul));
    expectedImports.insert(candidate::strictScalarSymbolV1(candidate::StrictScalarPrimitiveV1::Add));
  }
  auto archive = llvm::object::Archive::create(llvm::MemoryBufferRef(kit.bytes, "pinned source-pattern relink kit"));
  if (!archive) reject("invalid source-pattern relink archive: " + llvm::toString(archive.takeError()));
  if ((*archive)->isThin()) reject("source-pattern relink kit must contain all member bytes");
  llvm::Error error = llvm::Error::success();
  unsigned members = 0, owner = 0, missing_leaf = 0;
  for (const auto &child : (*archive)->children(error)) {
    auto binary = child.getAsBinary();
    if (!binary) reject("invalid relink member: " + llvm::toString(binary.takeError()));
    const auto *elf = llvm::dyn_cast<ElfObject>(binary->get());
    if (!elf || elf->getELFFile().getHeader().e_machine != machine ||
        elf->getELFFile().getHeader().e_type != llvm::ELF::ET_REL)
      reject("relink kit contains a nonnative/nonrelocatable member");
    ++members;
    bool ownsAdapter = false;
    std::set<std::string> memberImports;
    for (const auto &symbol : elf->symbols()) {
      auto flags = symbol.getFlags();
      auto name = symbol.getName();
      if (!flags || !name) {
        if (!flags) reject("invalid relink symbol: " + llvm::toString(flags.takeError()));
        reject("invalid relink symbol name: " + llvm::toString(name.takeError()));
      }
      const bool defined = !(*flags & llvm::object::SymbolRef::SF_Undefined);
      if (leaves.contains(name->str())) {
        if (defined) reject("source-pattern relink kit already defines the requested leaf");
        if (math && (!expectedImports.contains(name->str()) || symbol.getBinding() != llvm::ELF::STB_GLOBAL ||
                     !memberImports.insert(name->str()).second))
          reject("source mathematics kit must reference each missing ABI entry strongly and exactly once");
        ++missing_leaf;
      }
      if (defined && *name == "matcore_closed_host_private_value_abi_v2") {
        if (math && (symbol.getBinding() != llvm::ELF::STB_GLOBAL || symbol.getELFType() != llvm::ELF::STT_FUNC))
          reject("source mathematics kit has a non-strong adapter owner");
        ++owner; ownsAdapter = true;
      }
      if (defined && (name->contains("configureForTesting") ||
                      name->contains("allocationAttemptsForTesting")))
        reject("test authority is not permitted in the production relink kit");
    }
    if (math && !memberImports.empty()) {
      if (!ownsAdapter || !ownedImports.empty()) reject("ranked math leaf references belong to a foreign archive member");
      ownedImports = std::move(memberImports);
    }
  }
  if (error) reject("cannot traverse relink archive: " + llvm::toString(std::move(error)));
  if (members < 2 || owner != 1 || missing_leaf == 0)
    reject("relink kit lacks its exact adapter owner and missing-leaf closure");
  if (math && (expectedImports.size() != (general ? 7u : dense ? 21u : matrix ? 16u : rank3 ? 13u : vector ? 11u : scalar ? 6u : 3u) || ownedImports != expectedImports))
    reject("source mathematics kit lacks the exact strong imports of its private adapter");
}

constexpr bool allowsSizedStoreReport(bool sanitized,
    SourcePatternRealizationV1 realization, std::string_view symbol) {
  // Clang 21 instruments unaligned packed stores in the peeled output and
  // independent map lanes with this exact fatal report. Not a namespace rule.
  using R = SourcePatternRealizationV1;
  return sanitized && symbol == "__asan_report_store_n" &&
         (realization == R::OutputTiledPeelNMKN || realization == R::VectorMath ||
          realization == R::Rank3Math ||
          realization == R::MatrixMath || realization == R::DenseMath || realization == R::GeneralTensor);
}
static_assert([] {
  using R = SourcePatternRealizationV1;
  constexpr auto report = "__asan_report_store_n";
  for (auto r : {R::OutputTiledPeelNMKN, R::VectorMath, R::Rank3Math, R::MatrixMath, R::DenseMath, R::GeneralTensor})
    if (!allowsSizedStoreReport(true, r, report) || allowsSizedStoreReport(false, r, report) ||
        allowsSizedStoreReport(true, r, "__asan_report_store_n_noabort") ||
        allowsSizedStoreReport(true, r, "__asan_report_store8") ||
        allowsSizedStoreReport(true, r, "untrusted_external_effect"))
      return false;
  for (auto r : {R::OutputTiledMKN, R::ScalarMNK, R::StrictFusedPair, R::StrictAvx2,
                 R::RankedMath, R::ScalarMath, static_cast<R>(-1)})
    if (allowsSizedStoreReport(true, r, report)) return false;
  return true;
}());

void verifyLeafObject(const Artifact &object, bool sanitized,
                      SourcePatternRealizationV1 realization, bool source_exp) {
  bool saw_exp = false;
  auto parsed = nativeObject(object, llvm::ELF::ET_REL);
  const auto &elf = *llvm::cast<ElfObject>(parsed.get());
  auto required = leafSymbols(realization);
  const auto issuedNames = required;
  const std::set<std::string> sanitizer_imports{
      "__asan_init", "__asan_memset", "__asan_register_elf_globals",
      "__asan_report_load4", "__asan_report_load8", "__asan_report_store4",
      "__asan_report_load_n",
      "__asan_version_mismatch_check_v8", "__start_asan_globals", "__stop_asan_globals"};
  for (const auto &symbol : elf.symbols()) {
    auto flags = symbol.getFlags();
    auto name = symbol.getName();
    if (!flags || !name) {
      if (!flags) reject("invalid leaf symbol: " + llvm::toString(flags.takeError()));
      reject("invalid leaf symbol name: " + llvm::toString(name.takeError()));
    }
    if (name->empty()) continue;
    if (*flags & llvm::object::SymbolRef::SF_Undefined) {
      if (*name == "expf" && source_exp && realization==SourcePatternRealizationV1::GeneralTensor) {
        if (saw_exp || symbol.getBinding()!=llvm::ELF::STB_GLOBAL)
          reject("expected one ordinary expf import");
        saw_exp = true;
        continue;
      }
      if (*name != "memset" &&
          !(*name == "_GLOBAL_OFFSET_TABLE_" && realization != SourcePatternRealizationV1::StrictFusedPair) &&
          !(sanitized && sanitizer_imports.contains(name->str()) &&
            (realization != SourcePatternRealizationV1::StrictFusedPair || *name != "__asan_report_load_n")) &&
          !allowsSizedStoreReport(sanitized, realization, name->str()))
        reject("source-pattern leaf has an unknown external effect/import: " + name->str());
      continue;
    }
    if (symbol.getBinding() == llvm::ELF::STB_LOCAL) {
      if (isSourceMath(realization) && issuedNames.contains(name->str()))
        reject("ranked math object contains an unexpected local copy of an issued function");
      continue;
    }
    if (required.erase(name->str())) {
      if (symbol.getBinding() != llvm::ELF::STB_GLOBAL || symbol.getELFType() != llvm::ELF::STT_FUNC)
        reject("source-pattern leaf definition is not an exact strong function");
    } else if (!(sanitized && *name == "___asan_globals_registered" &&
                 (*flags & llvm::object::SymbolRef::SF_Common)))
      reject("source-pattern leaf has an extra exported definition: " + name->str());
  }
  if (saw_exp != source_exp) reject("explicit host exponential not lowered to expf");
  if (!required.empty()) reject("source-pattern object lacks its required issued leaf functions");
}

void verifyLocalLeaves(const ElfObject &elf, SourcePatternRealizationV1 realization) {
  auto leaves = leafSymbols(realization);
  const auto issuedNames = leaves;
  for (const auto &symbol : elf.symbols()) {
    auto name = symbol.getName();
    if (!name) reject("invalid candidate symbol: " + llvm::toString(name.takeError()));
    if (!leaves.contains(name->str())) {
      if (isSourceMath(realization) && issuedNames.contains(name->str()))
        reject("duplicate ranked math owner in private candidate DSO");
      continue;
    }
    auto flags = symbol.getFlags();
    if (!flags) reject("invalid candidate symbol flags: " + llvm::toString(flags.takeError()));
    if ((*flags & llvm::object::SymbolRef::SF_Undefined) ||
        symbol.getBinding() != llvm::ELF::STB_LOCAL || symbol.getELFType() != llvm::ELF::STT_FUNC)
      reject("source-pattern leaf is not intrinsically local to its private DSO");
    leaves.erase(name->str());
  }
  if (!leaves.empty()) reject("source-pattern DSO lacks its local issued leaf/wrapper");
}

std::string verifyCandidate(const Artifact &issued, const Installation &installation,
                            const std::string &soname, SourcePatternRealizationV1 realization) {
  auto parsed = nativeObject(issued, llvm::ELF::ET_DYN);
  auto original = nativeObject(installation.candidates, llvm::ELF::ET_DYN);
  const auto &elf = *llvm::cast<ElfObject>(parsed.get());
  const auto &stock = *llvm::cast<ElfObject>(original.get());
  if (exportSet(elf) != exportSet(stock))
    reject("source-pattern DSO exports differ from its pinned isolated adapter");
  const auto dynamic = dynamicInfo(elf, true), stock_dynamic = dynamicInfo(stock);
  if (dynamic.soname != soname || dynamic.soname == stock_dynamic.soname || !dynamic.symbolic)
    reject("source-pattern DSO lacks its unique request-bound symbolic ownership");
  auto runtime = nativeObject(installation.runtime, llvm::ELF::ET_DYN);
  auto allowed = stock_dynamic.needed;
  const auto runtime_soname = dynamicInfo(*llvm::cast<ElfObject>(runtime.get())).soname;
  if (runtime_soname.empty()) reject("canonical Runtime lacks its pinned SONAME");
  allowed.insert(runtime_soname);
  if (dynamic.needed != allowed || dynamic.needed.contains(stock_dynamic.soname))
    reject("source-pattern DSO dependencies differ from the pinned runtime/adapter closure: expected=" +
        dependencyNames(allowed) + "; observed=" + dependencyNames(dynamic.needed));
  verifyLocalLeaves(elf,realization);
  return runtime_soname;
}

void boundField(std::string &text, const std::string &value) {
  text += std::to_string(value.size()) + ":" + value;
}

support::ProcessRequestV1 compilerProcess(const fs::path &working_directory) {
  support::ProcessRequestV1 result;
  result.working_directory = working_directory;
  result.environment = support::compiler_environment_sanitization_v1();
  result.environment.push_back({"TMPDIR", (working_directory / "tool-tmp").string()});
  for (const auto *name : {"COMPILER_PATH", "GCC_EXEC_PREFIX", "LIBRARY_PATH", "LD_RUN_PATH",
       "LDEMULATION", "GNUTARGET", "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"})
    result.environment.push_back({name, std::nullopt});
  return result;
}
void runCompiler(const support::ProcessRequestV1 &process, const char *phase) {
  auto result = support::run_process_v1(process);
  std::cerr << result.stderr_text;
  if (!result.launched || result.exit_code != 0)
    reject(std::string("source-pattern ") + phase + " failed: " + result.error);
}
void newPrivateOutput(const fs::path &path) {
  if (fs::symlink_status(path).type() != fs::file_type::not_found)
    reject("source-pattern issued output already exists: " + path.string());
}
const char *sourcePatternOption(SourcePatternRealizationV1 realization) {
  switch (realization) {
  case SourcePatternRealizationV1::OutputTiledMKN: return "--gemm-output-tiles";
  case SourcePatternRealizationV1::OutputTiledPeelNMKN: return "--gemm-output-tiles-peel-n";
  case SourcePatternRealizationV1::ScalarMNK: return "--pipeline mlir-native";
  case SourcePatternRealizationV1::StrictFusedPair: return "--pipeline mlir-native --optimization strict-fused-pair";
  case SourcePatternRealizationV1::StrictAvx2: return "--pipeline mlir-native --candidate generated-strict-avx2";
  case SourcePatternRealizationV1::RankedMath: return "source-derived ranked mathematics";
  case SourcePatternRealizationV1::ScalarMath: return "source-derived scalar mathematics";
  case SourcePatternRealizationV1::VectorMath: return "source-derived vector mathematics";
  case SourcePatternRealizationV1::Rank3Math: return "source-derived rank-three mathematics";
  case SourcePatternRealizationV1::GeneralTensor: return "source-derived general tensor mathematics";
  case SourcePatternRealizationV1::DenseMath: return "source-derived dense expressions";
  case SourcePatternRealizationV1::MatrixMath: return "source-derived matrix expressions";
  }
  reject("unknown source-pattern realization");
}
Artifact captureKit(const Installation &install, SourcePatternRealizationV1 realization) {
  if (realization == SourcePatternRealizationV1::GeneralTensor) {
    if (!*REGION_GENERAL_KIT_SHA || !*REGION_GENERAL_KIT_FILENAME)
      reject("general tensor-expression relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_GENERAL_KIT) :
        install.installed.candidates.parent_path()/REGION_GENERAL_KIT_FILENAME, REGION_GENERAL_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::DenseMath) {
    if (!*REGION_DENSE_KIT_SHA || !*REGION_DENSE_KIT_FILENAME)
      reject("dense-expression relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_DENSE_KIT) :
        install.installed.candidates.parent_path()/REGION_DENSE_KIT_FILENAME, REGION_DENSE_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::MatrixMath) {
    if (!*REGION_MATRIX_KIT_SHA || !*REGION_MATRIX_KIT_FILENAME)
      reject("matrix-expression relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_MATRIX_KIT) :
        install.installed.candidates.parent_path()/REGION_MATRIX_KIT_FILENAME, REGION_MATRIX_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::Rank3Math) {
    if (!*REGION_RANK3_KIT_SHA || !*REGION_RANK3_KIT_FILENAME)
      reject("rank-three mathematics relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_RANK3_KIT) :
        install.installed.candidates.parent_path()/REGION_RANK3_KIT_FILENAME, REGION_RANK3_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::VectorMath) {
    if (!*REGION_VECTOR_KIT_SHA || !*REGION_VECTOR_KIT_FILENAME)
      reject("vector mathematics relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_VECTOR_KIT) :
        install.installed.candidates.parent_path() / REGION_VECTOR_KIT_FILENAME, REGION_VECTOR_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::ScalarMath) {
    if (!*REGION_SCALAR_KIT_SHA || !*REGION_SCALAR_KIT_FILENAME)
      reject("scalar mathematics relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_SCALAR_KIT) :
        install.installed.candidates.parent_path() / REGION_SCALAR_KIT_FILENAME, REGION_SCALAR_KIT_SHA);
  }
  if (realization == SourcePatternRealizationV1::RankedMath) {
    if (!*REGION_MATH_KIT_SHA || !*REGION_MATH_KIT_FILENAME)
      reject("ranked mathematics relink kit is unavailable in this installation");
    return Artifact::capture(install.installed.build_tree ? fs::path(REGION_BUILD_MATH_KIT) :
        install.installed.candidates.parent_path() / REGION_MATH_KIT_FILENAME, REGION_MATH_KIT_SHA);
  }
  const bool pair = realization == SourcePatternRealizationV1::StrictFusedPair;
  const bool avx2 = realization == SourcePatternRealizationV1::StrictAvx2;
  const auto path = install.installed.build_tree ? fs::path(
      avx2 ? REGION_BUILD_AVX2_KIT : pair ? REGION_BUILD_PAIR_KIT : REGION_BUILD_RELINK_KIT) :
      install.installed.candidates.parent_path() /
      (avx2 ? REGION_AVX2_KIT_FILENAME : pair ? REGION_PAIR_KIT_FILENAME : REGION_RELINK_KIT_FILENAME);
  return Artifact::capture(path, avx2 ? REGION_AVX2_KIT_SHA : pair ? REGION_PAIR_KIT_SHA : REGION_RELINK_KIT_SHA);
}
} // namespace

OutputTileRequest parseOutputTileRequest(const std::string &text,
    SourcePatternRealizationV1 realization) {
  const std::string option = sourcePatternOption(realization);
  if (realization != SourcePatternRealizationV1::OutputTiledMKN && realization != SourcePatternRealizationV1::OutputTiledPeelNMKN)
    reject("scalar schedule does not accept a tile request");
  OutputTileRequest result;
  result.realization = realization;
  const auto comma = text.find(',');
  auto parse = [](const std::string &field, std::int64_t &value) {
    if (field.empty() || field.front() == '0' ||
        field.find_first_not_of("0123456789") != std::string::npos) return false;
    const auto parsed = std::from_chars(field.data(), field.data() + field.size(), value);
    return parsed.ec == std::errc{} && parsed.ptr == field.data() + field.size();
  };
  std::string error;
  if (comma == std::string::npos || !parse(text.substr(0, comma), result.m) ||
      !parse(text.substr(comma + 1), result.n) ||
      !matcore::mdslc::gemm_pattern::validateOutputTilePatternV1({result.m, result.n}, error))
    reject(option + " requires canonical decimal M,N in [1,64], without leading zeros");
  return result;
}
void validateSourcePatternInvocation(codegen::ClosedCpuPolicy policy,
    codegen::ClosedHostOptimization optimization, bool compile_only,
    SourcePatternRealizationV1 realization, codegen::ExperimentalCompilerPipeline pipeline) {
  const std::string option = sourcePatternOption(realization);
  const bool native = pipeline == codegen::ExperimentalCompilerPipeline::MlirNative;
  const bool pair = realization == SourcePatternRealizationV1::StrictFusedPair;
  const bool avx2 = realization == SourcePatternRealizationV1::StrictAvx2;
  const bool tensorOpt = codegen::isGeneralTensorOptimization(optimization);
  const bool mathOpt = codegen::isSourceMathOptimization(optimization);
  if (optimization == codegen::ClosedHostOptimization::CarryReductions &&
      (!native || policy != codegen::ClosedCpuPolicy::GeneratedStrict ||
       (realization != SourcePatternRealizationV1::ScalarMNK && !isSourceMath(realization))))
    reject("carry-reductions requires baseline MLIR-native generated-strict ranked mathematics");
  // ScalarMNK is the CLI's provisional unscheduled request. The issuer must
  // independently select GeneralTensor from the authenticated Program below.
  if (tensorOpt && (!native || policy != codegen::ClosedCpuPolicy::GeneratedStrict ||
                    (realization != SourcePatternRealizationV1::ScalarMNK &&
                     realization != SourcePatternRealizationV1::GeneralTensor)))
    reject(std::string(codegen::closedHostOptimizationName(optimization)) +
           " requires baseline MLIR-native generated-strict general tensor math");
  if (avx2 && (!native || policy != codegen::ClosedCpuPolicy::GeneratedStrictAvx2 ||
               optimization != codegen::ClosedHostOptimization::None))
    reject("MLIR-native forced AVX2 requires its exact candidate and optimization none");
  if (isSourceMath(realization) &&
      (!native || policy != codegen::ClosedCpuPolicy::GeneratedStrict ||
       (optimization != codegen::ClosedHostOptimization::None && !mathOpt)))
    reject("ranked mathematics requires baseline MLIR-native generated-strict and optimization none");
  if (pair && (!native || optimization != codegen::ClosedHostOptimization::StrictFusedPair))
    reject("source pair requires MLIR-native and the source-bound strict-fused-pair optimization");
  if (!native && (pipeline != codegen::ExperimentalCompilerPipeline::Hybrid ||
                  realization == SourcePatternRealizationV1::ScalarMNK))
    reject("invalid compiler pipeline for source-issued schedule");
  if (!avx2 && policy != codegen::ClosedCpuPolicy::GeneratedStrict)
    reject(option + " requires explicit --candidate generated-strict");
  if (compile_only) reject(option + " is unavailable with -c; its private DSO requires complete executable linking");
  if (!pair && !mathOpt && optimization != codegen::ClosedHostOptimization::None &&
      optimization != codegen::ClosedHostOptimization::PublicationReadForwarding)
    reject(option + " is incompatible with strict-fused-pair");
  if (native) {
#if !defined(__linux__) || !defined(__x86_64__)
    reject("MLIR-native pipeline is qualified only for native Linux x64");
#endif
    if (std::string_view(REGION_STOCK_GEMM_SCHEDULE) != "scalar")
      reject("MLIR-native experiment requires the matching scalar stock schedule");
  }
}

SourcePatternBundle::SourcePatternBundle(const fs::path &output)
    : output_(output), path_(output.string() + ".mdslc-private") {
  if (!output.is_absolute()) reject("source-pattern output must be an absolute new path");
  if (::mkdir(path_.c_str(), 0700) != 0)
    reject("source-pattern private bundle must be new: " + path_.string() + ": " + std::strerror(errno));
  std::string error;
  ownership_ = support::capture_file_snapshot_v1(path_, error);
  if (!error.empty() || !ownership_.identity) {
    // Do not perform a recursive cleanup without a proven directory owner.
    reject("cannot capture newly created source-pattern bundle: " + error);
  }
  try {
    unchangedOwnership();
    fs::create_directory(path_ / "tool-tmp");
  } catch (...) {
    try {
      unchangedOwnership();
      std::error_code ignored;
      fs::remove_all(path_, ignored);
    } catch (const std::exception &) {
      // A substituted path must not become a recursive deletion target.
    }
    throw;
  }
}
void SourcePatternBundle::unchangedOwnership() const {
  std::string error;
  const auto now = support::capture_file_snapshot_v1(path_, error);
  const auto status = fs::symlink_status(path_);
  if (!error.empty() || !now.exists || status.type() != fs::file_type::directory ||
      status.permissions() != fs::perms::owner_all ||
      !support::same_file_identity_v1(ownership_.identity, now.identity) ||
      ownership_.path_identity_chain != now.path_identity_chain)
    reject("source-pattern private bundle ownership/path changed: " + path_.string());
}
SourcePatternBundle::~SourcePatternBundle() {
  if (retained_) return;
  try {
    unchangedOwnership();
    std::error_code error;
    fs::remove_all(path_, error);
    if (error) std::cerr << "mdslc-region: cannot remove owned failed source-pattern bundle: " << error.message() << '\n';
  } catch (const std::exception &error) {
    std::cerr << "mdslc-region: preserved unverified source-pattern bundle path: " << error.what() << '\n';
  }
}

SourcePatternInstance SourcePatternInstance::issue(const Installation &installation,
    SourcePatternBundle &bundle, const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const std::string &region, codegen::ClosedCpuPolicy policy,
    codegen::ClosedHostOptimization optimization, OutputTileRequest tiles, codegen::TensorLifetime lifetime,
    codegen::MappedSumOrder order) {
  return SourcePatternInstance(installation, bundle, evidence, region, policy, optimization, tiles, {}, lifetime, order);
}
SourcePatternInstance SourcePatternInstance::issueForTesting(const Installation &installation,
    SourcePatternBundle &bundle, const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const std::string &region, codegen::ClosedCpuPolicy policy,
    codegen::ClosedHostOptimization optimization, OutputTileRequest tiles,
    const SourcePatternTestHooks &hooks, codegen::TensorLifetime lifetime, codegen::MappedSumOrder order) {
  return SourcePatternInstance(installation, bundle, evidence, region, policy, optimization, tiles, hooks, lifetime, order);
}
SourcePatternInstance::SourcePatternInstance(const Installation &installation,
    SourcePatternBundle &bundle, const frontend::AuthenticatedClosedRegionEvidence &evidence,
    const std::string &region, codegen::ClosedCpuPolicy policy,
    codegen::ClosedHostOptimization optimization, OutputTileRequest tiles,
    const SourcePatternTestHooks &hooks, codegen::TensorLifetime lifetime, codegen::MappedSumOrder order)
    : installation_(&installation), bundle_(&bundle),
      host_(frontend::detail::ClosedRegionCompilationAccess::host(evidence)),
      exports_(Artifact::capture(installation.installed.build_tree ? fs::path(REGION_BUILD_EXPORTS) :
          installation.installed.candidates.parent_path() / REGION_EXPORTS_FILENAME, REGION_EXPORTS_SHA)) {
  if (!host_ || !evidence.entryBinding() || evidence.program().regions.size() != 1 ||
      evidence.program().regions.front().name != region)
    reject("source-pattern instance requires its authenticated named source closure");
  if (host_->regionLibrary() && (tiles.pipeline!=codegen::ExperimentalCompilerPipeline::MlirNative ||
      tiles.realization!=SourcePatternRealizationV1::ScalarMNK || tiles.m || tiles.n))
    reject("shared region requires the baseline MLIR-native recipe");
  if (!host_->regionLibrary()) executable_runpath_ = runtimeSearchPath(installation, bundle.path());
  if (isSourceMath(tiles.realization))
    reject("typed mathematics is derived from source, not a submitted schedule");
  if (tiles.pipeline != codegen::ExperimentalCompilerPipeline::MlirNative && evidence.hasMatrixViewParameter())
    reject("hybrid execution cannot issue a source pattern for matrix views");
  const auto &source = evidence.program().regions.front();
  const auto &body = source.body;
  closed_region::VerifiedProgramTypes facts;
  std::string typeError;
  if (!closed_region::verifyProgram(evidence.program(),typeError,&facts)) reject(typeError);
  // Independently derive the smallest qualified kit from semantic signatures.
  // A rank-three capture alone still selects the original rank-three closure.
  // A fused map recipe needs the general kit. Its source operations
  // considered in isolation may each fit an older kit. No implicit upgrade
  // for those sources without a requested and legally derived pair.
  const bool fuseMap = codegen::fusesTensorMap(optimization);
  const bool inputOrder = order == codegen::MappedSumOrder::Input;
  if (order != codegen::MappedSumOrder::Default && !inputOrder)
    reject("unknown mapped sum order");
  if (inputOrder && !fuseMap)
    reject("--mapped-sum-input-order requires --optimization fuse-map-sum, fuse-map-chain or fuse-broadcast-reduction");
  const bool general=fuseMap || codegen::tensor::required(source,facts.regions.front());
  const bool tensorOpt = codegen::isGeneralTensorOptimization(optimization);
  const bool carry = optimization == codegen::ClosedHostOptimization::CarryReductions;
  if (carry && (lifetime != codegen::TensorLifetime::Standard || !installation.accelerators.empty()))
    reject("carry-reductions requires CPU-only math without retirement");
  if (codegen::borrowsInputs(lifetime) &&
      (!general || !installation.accelerators.empty() ||
       tiles.pipeline != codegen::ExperimentalCompilerPipeline::MlirNative ||
       policy != codegen::ClosedCpuPolicy::GeneratedStrict ||
       !codegen::supportsReadLoans(optimization)))
    reject("--borrow-inputs requires CPU-only MLIR-native generated-strict general math with none, fuse-map-sum, fuse-map-chain, fuse-broadcast-reduction, unroll-iterate or vectorize-iterate");
  if (!codegen::validLifetime(lifetime)) reject("unknown tensor lifetime request");
  if (codegen::retiresTemporaries(lifetime) && (!general || !installation.accelerators.empty() ||
      tiles.pipeline != codegen::ExperimentalCompilerPipeline::MlirNative))
    reject("--retire-temporaries requires general tensor math on a CPU-only MLIR-native installation");
  if (tensorOpt && (!general || !installation.accelerators.empty()))
    reject(std::string(codegen::closedHostOptimizationName(optimization)) +
           " requires source-derived general tensor math and a CPU-only installation");
  const bool denseMath=!general && llvm::any_of(body,[&](const auto &op) {
    using namespace closed_region;
    if (op.kind != Operation::Kind::ElementwiseBinary) return false;
    const auto &types = facts.regions.front();
    const auto rank = types.at(op.lhs).shape.extents.size();
    const bool scalar = types.at(op.rhs) == ValueType::scalar(ElementType::F32);
    return (rank == 2 && ((op.elementwise == ElementwiseKind::Add && !scalar) ||
                         (op.elementwise == ElementwiseKind::Mul && scalar))) ||
           (rank == 3 && (op.elementwise == ElementwiseKind::Mul ||
                         (op.elementwise == ElementwiseKind::Add && scalar)));
  });
  const bool matrixMath=!general && llvm::any_of(body,[&](const auto &op) {
    return (op.kind==closed_region::Operation::Kind::ElementwiseBinary || op.kind==closed_region::Operation::Kind::Sum) &&
        facts.regions.front().at(op.lhs).shape.extents.size()==2;
  });
  const bool rank3Math=!general && llvm::any_of(source.resources,[](const auto &r) {
    return r.type==closed_region::ValueType::tensor(closed_region::ElementType::F32,3);
  });
  const bool vectorMath = !general && (rank3Math || containsMath(body,true));
  const bool scalarMath = general || vectorMath || !source.scalar_parameters.empty() || containsMath(body,false) ||
      llvm::any_of(source.resources, [](const auto &r) {
        return r.type.kind == closed_region::ValueKind::Tensor && (r.type.shape.extents.empty() || r.type.shape.extents.size()>3);
      });
  const bool math = scalarMath || std::any_of(body.begin(), body.end(),
      [](const auto &op) { return op.kind == closed_region::Operation::Kind::Gemv; });
  if (math) {
    if (tiles.realization != SourcePatternRealizationV1::ScalarMNK || tiles.m || tiles.n)
      reject(vectorMath ? "source vector math is unavailable with tiled, paired or ISA-specific requests" :
             scalarMath ? "source scalar math is unavailable with tiled, paired or ISA-specific requests" :
                          "source GEMV is unavailable with tiled, paired or ISA-specific requests");
    tiles.realization = general ? SourcePatternRealizationV1::GeneralTensor :
                       denseMath ? SourcePatternRealizationV1::DenseMath :
                       matrixMath ? SourcePatternRealizationV1::MatrixMath :
                       rank3Math ? SourcePatternRealizationV1::Rank3Math :
                       vectorMath ? SourcePatternRealizationV1::VectorMath :
                       scalarMath ? SourcePatternRealizationV1::ScalarMath : SourcePatternRealizationV1::RankedMath;
  }
  validateSourcePatternInvocation(policy, optimization, false, tiles.realization, tiles.pipeline);
  kit_ = captureKit(installation, tiles.realization);
  realization_ = tiles.realization;
  verifyKit(kit_, tiles.realization);
  unchanged();
  mlir::MLIRContext context;
  const bool peel_n = tiles.realization == SourcePatternRealizationV1::OutputTiledPeelNMKN;
  const bool scalar = tiles.realization == SourcePatternRealizationV1::ScalarMNK;
  const bool pair = tiles.realization == SourcePatternRealizationV1::StrictFusedPair;
  const bool avx2 = tiles.realization == SourcePatternRealizationV1::StrictAvx2;
  const bool native = tiles.pipeline == codegen::ExperimentalCompilerPipeline::MlirNative;
  const auto schedule = avx2 ? candidate::StrictGemmScheduleV1::RowContiguousMKN :
      (scalar || pair || math) ? candidate::StrictGemmScheduleV1::ScalarMNK :
      peel_n ? candidate::StrictGemmScheduleV1::OutputTiledPeelNMKN : candidate::StrictGemmScheduleV1::OutputTiledMKN;
  if (native) {
    std::string error;
    mlir_native_ = codegen::MlirNativeRegion::issue(evidence, optimization,
        bool(REGION_SANITIZED), error, schedule, {tiles.m, tiles.n}, policy, lifetime, order);
    if (!mlir_native_) reject(error);
    if (inputOrder != !mlir_native_->mappedInputSites().empty())
      reject("issued mapped sum sites differ from --mapped-sum-input-order request");
    if (lifetime != mlir_native_->tensorLifetime())
      reject("issued tensor lifetimes differ from the requested policy");
    if (bool(mlir_native_->generalLeaf()) != general || mlir_native_->hasRankedMath() != math || mlir_native_->hasScalarMath() != scalarMath ||
        mlir_native_->hasVectorMath() != vectorMath || mlir_native_->hasRank3Math()!=rank3Math ||
        mlir_native_->hasMatrixMath()!=matrixMath || mlir_native_->hasDenseMath()!=denseMath)
      reject("source math derivation and required strong relink slots disagree");
  }
  auto artifact = native ? mlir_native_->leaf() :
      candidate::issueStrictGemmArtifactV1(context, bool(REGION_SANITIZED), schedule, target,
      candidate::StrictCpuIsaV1::Baseline, {tiles.m, tiles.n});
  if (pair) {
    const auto &issued = mlir_native_->fusedPairLeaf();
    artifact = {issued.llvm_ir, issued.semantic_ir, issued.structured_ir, issued.bufferized_ir,
                issued.scheduled_ir, issued.transform_ir, issued.manifest, issued.error};
  }
  if (!artifact) reject(artifact.error);
  if (avx2 && digest(artifact.llvm_ir) != REGION_AVX2_IR_SHA)
    reject("issued AVX2 LLVM differs from the target-qualified strict recipe");
  std::vector<std::pair<std::string, std::string>> stages;
  auto appendLeaf = [&](const std::string &stem, const candidate::GemmArtifactV1 &leaf) {
    if (!leaf || leaf.manifest.empty() || leaf.structured_ir.empty() || leaf.bufferized_ir.empty())
      reject("source-issued math leaf lacks its real structured, bufferized or owning LLVM stages");
    stages.emplace_back(stem, leaf.llvm_ir); stages.emplace_back(stem + ".manifest", leaf.manifest);
    if (stem=="tensor.ll") {
      // Only mapped sums and map pairs cross Linalg fusion and One-Shot Bufferize.
      // Other recipes start as scalar SSA or operate directly on memrefs.
      stages.emplace_back(stem + ".sites.txt", leaf.semantic_ir);
      stages.emplace_back(stem + ".structured.mlir", leaf.structured_ir);
      if (fuseMap) {
        if (leaf.bufferized_ir == leaf.structured_ir)
          reject("mapped operation has no fused structured stage");
        stages.emplace_back(stem + ".fused.mlir", leaf.bufferized_ir);
      }
      stages.emplace_back(stem + ".scheduled.mlir", leaf.scheduled_ir);
      return;
    }
    stages.emplace_back(stem + ".semantic.mlir", leaf.semantic_ir);
    stages.emplace_back(stem + ".structured.mlir", leaf.structured_ir);
    stages.emplace_back(stem + ".bufferized.mlir", leaf.bufferized_ir);
    stages.emplace_back(stem + ".scheduled.mlir", leaf.scheduled_ir);
    stages.emplace_back(stem + ".transform.mlir", leaf.transform_ir);
  };
  appendLeaf("gemm.ll",artifact);
  if (math) {
    if (general) appendLeaf("tensor.ll",mlir_native_->generalLeaf());
    appendLeaf("gemv-normal.ll", mlir_native_->gemvLeaf(closed_region::MatrixOrientation::Normal));
    appendLeaf("gemv-transpose.ll", mlir_native_->gemvLeaf(closed_region::MatrixOrientation::Transpose));
    if (scalarMath) {
      using P = candidate::StrictScalarPrimitiveV1;
      appendLeaf("dot.ll", mlir_native_->scalarLeaf(P::Dot));
      appendLeaf("scalar-mul.ll", mlir_native_->scalarLeaf(P::Mul));
      appendLeaf("scalar-add.ll", mlir_native_->scalarLeaf(P::Add));
    }
    if (vectorMath) for (auto v : candidate::kStrictVectorPrimitivesV1)
      appendLeaf(candidate::strictVectorStageV1(v),mlir_native_->vectorLeaf(v));
    if (rank3Math || matrixMath || denseMath) for (auto v : candidate::kStrictRank3PrimitivesV1)
      appendLeaf(candidate::strictVectorStageV1(v),mlir_native_->vectorLeaf(v));
    if (matrixMath || denseMath) for (auto v : candidate::kStrictMatrixPrimitivesV1)
      appendLeaf(candidate::strictVectorStageV1(v),mlir_native_->vectorLeaf(v));
    if (denseMath) for (auto v : candidate::kStrictDensePrimitivesV1)
      appendLeaf(candidate::strictVectorStageV1(v),mlir_native_->vectorLeaf(v));
    stages.emplace_back("math.ll", mlir_native_->mathLLVM());
    stages.emplace_back("math.leaves.manifest", mlir_native_->mathManifests());
  }
  if (native) {
    stages.emplace_back("region.executable.mlir", mlir_native_->structuredRegion());
    stages.emplace_back("region.control.ll", mlir_native_->controlLLVM());
  }
  for (const auto &[name, bytes] : stages) {
    const auto path = bundle.path() / name;
    newPrivateOutput(path);
    write(path, bytes);
    const auto sha = digest(bytes);
    issued_.push_back(Artifact::capture(path, sha.c_str()));
  }
  if (hooks.after_issue) hooks.after_issue(bundle.path());
  unchanged();
  const auto object_path = bundle.path() / (math ? "math.o" : "gemm.o");
  object_ = object_path;
  newPrivateOutput(object_path);
  auto process = compilerProcess(bundle.path());
  process.argv = {REGION_CLANG, "--no-default-config", "-resource-dir=" REGION_RESOURCE_DIR,
      "-c", "-x", "ir", (bundle.path() / (math ? "math.ll" : "gemm.ll")).string(), "-O2", "-fPIC", "-ffp-contract=off",
      "--target=" + std::string(candidate::cpuTargetTripleV1(target)), "-o", object_path.string()};
  if (pair || math) process.argv.push_back("-march=x86-64");
  // AVX2 already links into the stock DSO without a PIC override. Use that
  // exact object recipe, including ASan flags, then require the qualified bytes.
  if (avx2) process.argv = {REGION_CLANG, "--no-default-config", "-resource-dir=" REGION_RESOURCE_DIR,
      "-c", "-x", "ir", (bundle.path() / "gemm.ll").string(), "-O3", "-ffp-contract=off", "-o", object_path.string()};
  if (REGION_SANITIZED) {
    if (pair) process.argv.insert(process.argv.end(), {"-O1", "-g"});
    if (avx2) process.argv.push_back("-g");
    process.argv.push_back("-fsanitize=address");
  }
  runCompiler(process, "leaf compilation");
  issued_.push_back(avx2 ? Artifact::capture(object_path, REGION_AVX2_OBJECT_SHA) : Artifact::capture(object_path));
  const bool source_exp = llvm::any_of(body,[](const auto &op) {
    return op.kind==closed_region::Operation::Kind::Exp &&
           op.numerical_profile==closed_region::NumericalProfile::HostLibmF32;
  });
  verifyLeafObject(issued_.back(), bool(REGION_SANITIZED), tiles.realization, source_exp);
  if (hooks.after_object) hooks.after_object(bundle.path());
  unchanged();

  std::string manifest = general ?
      "schema=matcore-source-mlir-native-general-tensor-v1\nsource_authority=authenticated_in_process_source_closure\n" : denseMath ?
      "schema=matcore-source-mlir-native-dense-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : matrixMath ?
      "schema=matcore-source-mlir-native-matrix-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : rank3Math ?
      "schema=matcore-source-mlir-native-rank3-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : vectorMath ?
      "schema=matcore-source-mlir-native-vector-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : scalarMath ?
      "schema=matcore-source-mlir-native-scalar-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : math ?
      "schema=matcore-source-mlir-native-ranked-math-v1\nsource_authority=authenticated_in_process_source_closure\n" : avx2 ?
      "schema=matcore-source-mlir-native-strict-avx2-v1\nsource_authority=authenticated_in_process_source_closure\n" : pair ?
      "schema=matcore-source-mlir-native-fused-pair-v1\nsource_authority=authenticated_in_process_source_closure\n" : native && !scalar ?
      "schema=matcore-source-mlir-native-output-schedule-v1\nsource_authority=authenticated_in_process_source_closure\n" : native ?
      "schema=matcore-source-mlir-native-region-v1\nsource_authority=authenticated_in_process_source_closure\n" : peel_n ?
      "schema=matcore-source-output-peel-n-v1\nsource_authority=authenticated_in_process_source_closure\n" :
      "schema=matcore-source-output-pattern-v1\nsource_authority=authenticated_in_process_source_closure\n";
  auto add = [&](const std::string &key, const std::string &value) { manifest += key + "=" + value + "\n"; };
  add("source_context_sha256", host_->identity());
  add("region_name_hex", llvm::toHex(llvm::arrayRefFromStringRef(region), true));
  add("candidate", avx2 ? "generated-strict-avx2" : "generated-strict");
  if (native) {
    add("compiler_pipeline", "mlir-native-v1");
    add("region_derivation_sha256", mlir_native_->identity());
    add("region_structured_sha256", digest(mlir_native_->structuredRegion()));
    add("region_control_llvm_sha256", digest(mlir_native_->controlLLVM()));
  }
  if (source_exp) add("unary_exp_profile","explicit_host_libm_f32");
  if (math) add("realization",source_exp ? "source-general-tensor-with-host-expf" : general ? "source-general-tensor-strict-f32" : denseMath ? "source-dense-strict-f32" : matrixMath ? "source-matrix-strict-f32" : rank3Math ? "source-rank3-strict-f32" : vectorMath ? "source-vector-strict-f32" :
                scalarMath ? "source-scalar-strict-f32" : "source-ranked-strict-f32");
  else if (avx2) add("realization", "strict-avx2-row-contiguous-mkn");
  else if (pair) add("realization", "strict-fused-pair-row-panel-4");
  else if (peel_n || (native && !scalar)) add("realization", peel_n ? "output-tiled-peel-n-mkn" : "output-tiled-mkn");
  add("optimization", codegen::closedHostOptimizationName(optimization));
  if (carry) {
    if (!mlir_native_ || mlir_native_->carriedReductions().empty())
      reject("carry-reductions requires at least one scheduled source reduction");
    add("carried_reduction_frontiers", mlir_native_->carriedReductions());
  }
  if (codegen::retiresTemporaries(lifetime)) add("retired_tensor_handles", mlir_native_->retiredHandles());
  if (codegen::borrowsInputs(lifetime)) add("borrowed_tensor_reads", mlir_native_->borrowedReads());
  if (tensorOpt) {
    codegen::TensorFrontiers sites;
    std::string siteError;
    if (!codegen::deriveTensorFrontiers(evidence.program(), facts.regions.front(), optimization, lifetime, sites, siteError))
      reject(siteError);
    const auto bindSites = [&](const char *key, const auto &selected) {
      std::string frontiers;
      for (const auto f : selected)
        frontiers += (frontiers.empty() ? "" : ",") + std::to_string(f);
      if (!frontiers.empty()) add(key, frontiers);
    };
    if (!sites.unrolled.empty()) {
      std::string ledger;
      for (const auto &[site, count] : sites.unrolled)
        ledger += (ledger.empty() ? "" : ",") + std::to_string(site) + ":" + std::to_string(count);
      add("unrolled_iteration_sites", ledger);
    }
    bindSites("vectorized_iteration_sites", sites.vectorized);
    bindSites("sliced_iteration_sites", sites.sliced);
    bindSites("streamed_contract_sites", sites.streamed);
    bindSites("projected_broadcast_frontiers", sites.projected);
    bindSites("bridged_broadcast_frontiers", sites.bridged);
    bindSites("reuse_lhs_frontiers", sites.consumed);
    bindSites("fused_map_frontiers", sites.mapped);
    // Fusion lists guarded producers; this schedule applies to issued terminals.
    if (inputOrder) add("mapped_input_frontiers", mlir_native_->mappedInputSites());
  }
  add("pattern_parameters", inputOrder ? "none;mapped-sum-input-order-v1" :
      optimization == codegen::ClosedHostOptimization::StreamColumns ? "none;stream-columns-v1" :
      optimization == codegen::ClosedHostOptimization::SliceIterate ? "none;slice-iterate-right-v1" :
      optimization == codegen::ClosedHostOptimization::VectorizeIterate ? "none;vectorize-iterate-x4-v1" :
      optimization == codegen::ClosedHostOptimization::UnrollIterate ? "none;unroll-iterate-v1" :
      carry ? "none;strict-reduction-carry-v1" : math ? "none;baseline-only" : avx2 ? "none;row-contiguous-mkn" : pair ? "none;serial-row-panel-4" : scalar ? "none;scalar-mnk" :
      "M:" + std::to_string(tiles.m) + ",N:" + std::to_string(tiles.n) + ",K:untiled");
  add("toolchain", "21.1.8"); add("target", candidate::cpuTargetTripleV1(target));
  add("address_sanitizer", REGION_SANITIZED ? "function_attributes_and_object" : "off");
  add("clang_sha256", installation.clang.sha); add("linker_sha256", installation.linker.sha);
  add("relink_kit_sha256", kit_.sha); add("exports_sha256", exports_.sha);
  add("canonical_runtime_sha256", installation.runtime.sha); add("stock_candidates_sha256", installation.candidates.sha);
  add("public_header_sha256", installation.public_header.sha);
  add("storage_header_sha256", installation.storage_header.sha);
  add("private_header_sha256", installation.private_header.sha);
  add("provider_sha256", installation.provider ? installation.provider->sha : "none");
  add("accelerator_count", std::to_string(installation.accelerators.size()));
  for (std::size_t index = 0; index < installation.accelerators.size(); ++index)
    add("accelerator_" + std::to_string(index) + "_sha256", installation.accelerators[index].sha);
  if (math) {
    // The selected kit's private slots form one link-closed object. Actual source
    // usage remains bound by the checked graph; an unused companion is not
    // presented as an executed source site or as a callable public kernel.
    add("issuer_manifest_sha256", digest(mlir_native_->mathManifests()));
    add("stage_count", std::to_string(stages.size()));
    for (std::size_t i = 0; i < stages.size(); ++i) {
      auto prefix = "stage_" + std::to_string(i);
      add(prefix + "_name",stages[i].first); add(prefix + "_sha256",digest(stages[i].second));
    }
    add("llvm_sha256", digest(mlir_native_->mathLLVM()));
  } else {
    add("issuer_manifest_sha256", digest(artifact.manifest)); add("semantic_sha256", digest(artifact.semantic_ir));
    add("structured_sha256", digest(artifact.structured_ir)); add("bufferized_sha256", digest(artifact.bufferized_ir));
    add("transform_sha256", digest(artifact.transform_ir)); add("scheduled_sha256", digest(artifact.scheduled_ir));
    add("llvm_sha256", digest(artifact.llvm_ir));
  }
  add("object_sha256", issued_.back().sha);
  std::string binding;
  boundField(binding, general ? "matcore-source-mlir-native-general-tensor-binding-v1" :
                     denseMath ? "matcore-source-mlir-native-dense-math-binding-v1" :
                     matrixMath ? "matcore-source-mlir-native-matrix-math-binding-v1" :
                     rank3Math ? "matcore-source-mlir-native-rank3-math-binding-v1" :
                     vectorMath ? "matcore-source-mlir-native-vector-math-binding-v1" :
                     scalarMath ? "matcore-source-mlir-native-scalar-math-binding-v1" :
                     math ? "matcore-source-mlir-native-ranked-math-binding-v1" :
                     avx2 ? "matcore-source-mlir-native-strict-avx2-binding-v1" :
                     pair ? "matcore-source-mlir-native-fused-pair-binding-v1" :
                     native && !scalar ? "matcore-source-mlir-native-output-schedule-binding-v1" :
                     native ? "matcore-source-mlir-native-region-binding-v1" :
                     peel_n ? "matcore-source-output-peel-n-binding-v1" :
                              "matcore-source-output-pattern-binding-v1");
  boundField(binding, manifest);
  const auto identity = digest(binding);
  add("binding_sha256", identity);
  soname_ = "libmdslc-pattern-" + identity + ".so";
  add("candidate_soname", soname_);
  const auto dso_path = bundle.path() / soname_;
  newPrivateOutput(dso_path);
  process = compilerProcess(bundle.path());
  process.argv = {REGION_CLANG, "--no-default-config", "-resource-dir=" REGION_RESOURCE_DIR,
      "--ld-path=" REGION_LINKER, "--target=" + std::string(candidate::cpuTargetTripleV1(target)),
      "-shared", "-o", dso_path.string(), "-Xlinker", "--whole-archive", kit_.path.string(),
      "-Xlinker", "--no-whole-archive", object_path.string(), "-Xlinker", "-Bsymbolic",
      "-Xlinker", "--version-script=" + exports_.path.string(), "-Xlinker", "-soname",
      "-Xlinker", soname_, "-Xlinker", "--push-state", "-Xlinker", "--no-as-needed",
      installation.runtime.path.string(), "-Xlinker", "--pop-state", "-lm", "-pthread"};
  // Retain Runtime as an explicit owner without leaking a new as-needed
  // policy over -lm, accelerators or Clang's implicit C++/unwind libraries.
  // In particular the ARM FP scope uses FPCR/FPSR assembly, not libm calls;
  // the trailing dependency policy must still match the pinned stock DSO.
  if (!REGION_SANITIZED) {
    process.argv.insert(process.argv.end(), {"-Xlinker", "--no-undefined"});
  }
  for (const auto &accelerator : installation.accelerators) process.argv.push_back(accelerator.path.string());
  runCompiler(process, "private candidate link");
  candidates_ = Artifact::capture(dso_path);
  runtime_soname_ = verifyCandidate(candidates_, installation, soname_, tiles.realization);
  if (hooks.after_dso) hooks.after_dso(bundle.path());
  unchanged();
  add("dso_sha256", candidates_.sha);
  add("manifest_authority", "inspection_only_never_imported");
  const auto manifest_path = bundle.path() / "source-pattern.manifest";
  newPrivateOutput(manifest_path);
  write(manifest_path, manifest);
  const auto manifest_sha = digest(manifest);
  issued_.push_back(Artifact::capture(manifest_path, manifest_sha.c_str()));
  compilation_binding_ = std::shared_ptr<const codegen::SourcePatternCompilationBinding>(
      new codegen::SourcePatternCompilationBinding(evidence, candidates_.sha, policy, optimization,
          !installation.accelerators.empty(), bool(REGION_SANITIZED), mlir_native_));
  unchanged();
}

void SourcePatternInstance::unchanged() const {
  bundle_->unchangedOwnership();
  std::string error;
  if (!host_ || !host_->unchanged(error)) reject(error.empty() ? "source-pattern closure is missing" : error);
  installation_->unchanged(); kit_.unchanged(); exports_.unchanged();
  for (const auto &artifact : issued_) artifact.unchanged();
  if (!candidates_.path.empty()) candidates_.unchanged();
}
codegen::ExperimentalCompilerInputs SourcePatternInstance::compilerInputs(const fs::path &staging,
    const frontend::AuthenticatedClosedRegionEvidence &evidence) const {
  unchanged();
  auto inputs = installation_->compilerInputs(staging);
  for (auto &artifact : inputs.symbol_artifacts)
    if (artifact.owner == codegen::SymbolArtifactOwner::PrivateCandidates)
      artifact.bytes = llvm::MemoryBufferRef(candidates_.bytes, "source-issued isolated private candidates");
  inputs.source_pattern_binding = compilation_binding_;
  if (mlir_native_) inputs.pipeline = codegen::ExperimentalCompilerPipeline::MlirNative;
  if (mlir_native_ && !mlir_native_->mappedInputSites().empty())
    inputs.mapped_sum_order = codegen::MappedSumOrder::Input;
  if (mlir_native_) inputs.tensor_lifetime = mlir_native_->tensorLifetime();
  std::string error;
  if (!compilation_binding_ || !compilation_binding_->matches(evidence, inputs,
          compilation_binding_->policy_,
          // The immutable binding independently rejects a later compiler call
          // with another optimization. Here it checks the actual source seal.
          compilation_binding_->optimization_, error))
    reject(error.empty() ? "source-pattern compilation binding is missing" : error);
  return inputs;
}
void SourcePatternInstance::verifyCompilation(const codegen::ExperimentalLLVMCompilation &compilation) const {
  unchanged();
  std::string error;
  if (!compilation.source_pattern_compilation ||
      !compilation.source_pattern_compilation->matches(compilation, compilation_binding_, error))
    reject(error.empty() ? "source-pattern publication lacks its compiler-produced pairing" : error);
}
// The public C++ owner surface is the exact subset already present in the
// authenticated adapter. The rest of that DSO's symbols (notably Session and
// Value) must never be interposable between independently compiled regions.
static Exports librarySymbols(const Artifact &adapter, const std::string &entry) {
  const auto parsed = nativeObject(adapter, llvm::ELF::ET_DYN);
  Exports result;
  for (const auto &[name, info] : exportSet(*llvm::cast<ElfObject>(parsed.get()))) {
    if (name.starts_with("_ZN7matcore4mdsl6Result") || name.starts_with("_ZNK7matcore4mdsl6Result") ||
        name.starts_with("_ZN7matcore4mdsl11Observation") || name.starts_with("_ZNK7matcore4mdsl11Observation") ||
        name == "_ZN7matcore5mdslc7runtime14closed_host_v17messageENS2_4CodeE")
      result.emplace(name, info);
  }
  if (result.size() != 22 || !entry.starts_with("_Z") ||
      !llvm::all_of(entry, [](char c) { return llvm::isAlnum(c) || c=='_'; }) ||
      !result.emplace(entry, std::tuple{llvm::ELF::STB_GLOBAL, llvm::ELF::STT_FUNC,
                                       llvm::ELF::STV_DEFAULT}).second)
    reject("unsupported shared region C++ entry or adapter surface");
  return result;
}

void SourcePatternInstance::publishLibrary(const Staging &stage,
    const codegen::ExperimentalLLVMCompilation &compilation) const {
  verifyCompilation(compilation);
  if (!host_->regionLibrary() || !compilation.helper->regionLibrary() || !mlir_native_ ||
      compilation_binding_->policy_!=codegen::ClosedCpuPolicy::GeneratedStrict ||
      (compilation_binding_->optimization_!=codegen::ClosedHostOptimization::None &&
       !(codegen::isGeneralTensorOptimization(compilation_binding_->optimization_) &&
         realization_==SourcePatternRealizationV1::GeneralTensor) &&
       !(compilation_binding_->optimization_==codegen::ClosedHostOptimization::CarryReductions &&
         isSourceMath(realization_) && !mlir_native_->carriedReductions().empty())) ||
      !installation_->accelerators.empty())
    reject("shared region requires an authenticated PIC producer and baseline CPU-only installation");
  const auto &output = bundle_->output_;
  const auto name = output.filename().string();
  if (!name.starts_with("lib") || !name.ends_with(".so") || name.size()<=6 ||
      name.starts_with("libmatcore") || name.starts_with("libmdslc") ||
      !llvm::all_of(name, [](char c) {return llvm::isAlnum(c) || c=='_' || c=='.' || c=='-';}))
    reject("shared region output must be a distinct libNAME.so basename");
  const auto &entry = compilation_binding_->evidence_.entryBinding()->mangled_name;
  auto symbols = librarySymbols(candidates_,entry);
  const auto script = stage.path/"exports", binary = stage.path/"result";
  std::string exports = "{ global:\n";
  for (const auto &[symbol, info] : symbols) exports += symbol+";\n";
  exports += "local: *; };\n";
  newPrivateOutput(script);
  write(script,exports);
  write(stage.path/"host.ll",compilation.llvm_ir);
  auto frozenScript = Artifact::capture(script,digest(exports).c_str());
  const auto frozenIR = stage.captureHostIR(compilation.llvm_ir);
  auto unchanged = [&] {
    verifyCompilation(compilation);
    frozenScript.unchanged(); frozenIR.unchanged();
  };
  unchanged();
  // Reuse the issuer's checked object and archive, not a caller-supplied
  // object or a second lookup of libmdslc-pattern. The producer is a single
  // sealed entry; compiler shell internals were isolated before LLVM linking.
  const auto runpath = runtimeSearchPath(*installation_, {});
  auto process = compilerProcess(stage.path);
  process.argv = {REGION_CLANG, "--no-default-config", "-resource-dir=" REGION_RESOURCE_DIR,
      "--ld-path=" REGION_LINKER, "-x", "ir", frozenIR.path.string(), "-O2", "-fPIC", "-ffp-contract=off",
      "-shared", "-o", binary.string(), "-x", "none", "-Xlinker", "--whole-archive",
      kit_.path.string(), "-Xlinker", "--no-whole-archive", object_.string(), "-Xlinker", "-Bsymbolic",
      "-Xlinker", "--version-script="+script.string(), "-Xlinker", "-soname", "-Xlinker", name,
      "-Xlinker", "--push-state", "-Xlinker", "--no-as-needed", installation_->runtime.path.string(),
      "-Xlinker", "--enable-new-dtags",
      "-Xlinker", "-rpath", "-Xlinker", installation_->runtime.path.parent_path().string()};
  if (installation_->provider) {
    const auto &path = installation_->provider->path;
    process.argv.insert(process.argv.end(), {path.string(),"-Xlinker","-rpath","-Xlinker",path.parent_path().string()});
  }
  process.argv.insert(process.argv.end(), {"-Xlinker", "--pop-state", "-lm", "-pthread"});
  if (REGION_SANITIZED) process.argv.push_back("-fsanitize=address,undefined");
  else process.argv.insert(process.argv.end(), {"-Xlinker", "--no-undefined"});
  runCompiler(process, "shared region link");
  unchanged();
  const auto library = Artifact::capture(binary);
  const auto parsed = nativeObject(library, llvm::ELF::ET_DYN);
  const auto &elf = *llvm::cast<ElfObject>(parsed.get());
  auto headers = elf.getELFFile().program_headers();
  if (!headers) reject("invalid shared region headers: "+llvm::toString(headers.takeError()));
  if (elf.getELFFile().getHeader().e_entry != 0 ||
      llvm::any_of(*headers, [](const auto &p){return p.p_type==llvm::ELF::PT_INTERP;}) ||
      exportSet(elf)!=symbols)
    reject("shared region entry, public ABI or symbol ownership differs from its source");
  auto expected = dynamicInfo(*llvm::cast<ElfObject>(nativeObject(candidates_,llvm::ELF::ET_DYN).get())).needed;
  if (installation_->provider) {
    auto provider = nativeObject(*installation_->provider,llvm::ELF::ET_DYN);
    expected.insert(dynamicInfo(*llvm::cast<ElfObject>(provider.get())).soname);
  }
  auto actual = dynamicInfo(elf);
  if (!actual.symbolic || actual.legacy_rpath || actual.runpath!=runpath || actual.soname!=name || expected.contains(name) || actual.needed!=expected)
    reject("shared region dependency or ownership mismatch: expected="+dependencyNames(expected)+
           "; observed="+dependencyNames(actual.needed));
  verifyLocalLeaves(elf,realization_);
  std::string receipt = "schema=matcore-region-library-v1\nentry="+entry+"\nsoname="+name+
      "\nsource_candidate_sha256="+candidates_.sha+"\nllvm_sha256="+frozenIR.sha+
      "\nexports_sha256="+frozenScript.sha+"\nlibrary_sha256="+library.sha+
      "\nauthority=inspection_only_never_imported\n";
  auto path = bundle_->path()/"shared-region.manifest";
  newPrivateOutput(path);
  write(path, receipt);
  auto frozen = Artifact::capture(path, digest(receipt).c_str());
  unchanged(); frozen.unchanged(); library.unchanged();
  fs::create_hard_link(binary, output);
}

void SourcePatternInstance::verifyExecutable(const Artifact &artifact) const {
  auto parsed = llvm::object::ObjectFile::createObjectFile(
      llvm::MemoryBufferRef(artifact.bytes, "source-pattern final executable"));
  if (!parsed) reject("invalid source-pattern executable: " + llvm::toString(parsed.takeError()));
  const auto *elf = llvm::dyn_cast<ElfObject>(parsed->get());
  if (!elf || elf->getELFFile().getHeader().e_machine != machine)
    reject("source-pattern executable target does not match its private candidate");
  const auto dynamic = dynamicInfo(*elf);
  if (executable_runpath_.empty() || dynamic.legacy_rpath || dynamic.runpath != executable_runpath_)
    reject("source-pattern executable RUNPATH differs from its pinned runtime search directories");
  // The executable's RUNPATH is not inherited by the private candidate.
  if (!dynamic.needed.contains(runtime_soname_))
    reject("source-pattern executable lacks its direct Runtime dependency");
  unsigned selected = 0;
  for (const auto &needed : dynamic.needed) {
    selected += needed == soname_;
    if (needed == installation_->installed.candidates.filename().string() ||
        (needed.starts_with("libmdslc-pattern-") && needed != soname_))
      reject("source-pattern executable links a stock or foreign candidate DSO");
  }
  if (selected != 1) reject("source-pattern executable does not own exactly its requested candidate DSO");
}
} // namespace matcore::mdslc::driver
