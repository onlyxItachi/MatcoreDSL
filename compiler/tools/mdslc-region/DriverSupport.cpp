#include "DriverSupport.h"
#include "SourcePattern.h"
#include "region_driver_paths.h"
#include "region_driver_identity.h"
#include "ExperimentalRegionCompiler.h"
#include "ClosedRegionAdmission.h"
#include "platform_support.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Object/ELFObjectFile.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/SHA256.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace matcore::mdslc::driver {
[[noreturn]] void reject(const std::string &message) { throw std::runtime_error(message); }

std::string digest(const std::string &bytes) {
  return llvm::toHex(llvm::SHA256::hash(llvm::arrayRefFromStringRef(bytes)), true);
}
bool same(const support::FileSnapshotV1 &a, const support::FileSnapshotV1 &b) {
  return a.version == b.version && a.exists == b.exists && a.regular_file == b.regular_file &&
    a.normalized_path == b.normalized_path && a.size_bytes == b.size_bytes &&
    a.last_write_time_ticks == b.last_write_time_ticks &&
    support::same_file_identity_v1(a.identity, b.identity) && a.path_identity_chain == b.path_identity_chain;
}
Artifact Artifact::capture(const fs::path &path, const char *expected) {
    std::string error;
    auto before = support::capture_file_snapshot_v1(path, error);
    if (!error.empty() || !before.exists || !before.regular_file || !before.identity ||
        before.size_bytes > 512ULL * 1024 * 1024)
      reject("invalid or oversized compiler artifact: " + path.string() + ": " + error);
    auto buffer = llvm::MemoryBuffer::getFile(path.string());
    if (!buffer) reject("cannot read compiler input: " + path.string());
    auto bytes = (*buffer)->getBuffer().str();
    auto sha = digest(bytes);
    auto after = support::capture_file_snapshot_v1(path, error);
    if (!error.empty() || !same(before, after) || (expected && sha != expected))
      reject("compiler artifact changed or differs from its compiled identity: " + path.string());
    return {path, std::move(after), std::move(sha), std::move(bytes)};
  }
void Artifact::unchanged() const {
    auto now = capture(path);
    if (!same(snapshot, now.snapshot) || sha != now.sha)
      reject("compiler artifact changed during compilation: " + path.string());
  }
void verifyOutput(const Artifact &artifact, bool compile_only) {
  auto parsed = llvm::object::ObjectFile::createObjectFile(
      llvm::MemoryBufferRef(artifact.bytes, "issued compiler output"));
  if (!parsed) reject("compiler output is not an object: " + llvm::toString(parsed.takeError()));
  const auto *elf = llvm::dyn_cast<llvm::object::ELF64LEObjectFile>(parsed->get());
#if defined(__linux__) && defined(__x86_64__)
  constexpr auto machine = llvm::ELF::EM_X86_64;
#elif defined(__linux__) && defined(__aarch64__) && !defined(__AARCH64EB__)
  constexpr auto machine = llvm::ELF::EM_AARCH64;
#else
#error "Experimental source output verification requires native little-endian Linux x86-64 or AArch64"
#endif
  if (!elf || elf->getELFFile().getHeader().e_machine != machine)
    reject("compiler output is not a Linux ELF64 artifact matching this native compiler target");
  const auto &file = elf->getELFFile();
  const auto &header = file.getHeader();
  if (compile_only) {
    if (header.e_type != llvm::ELF::ET_REL)
      reject("compiler object output is not relocatable ELF");
    return;
  }
  if ((header.e_type != llvm::ELF::ET_EXEC && header.e_type != llvm::ELF::ET_DYN) ||
      !header.e_entry || (fs::status(artifact.path).permissions() & fs::perms::owner_exec) == fs::perms::none)
    reject("compiler executable output lacks executable ELF identity");
  auto segments = file.program_headers();
  if (!segments) reject("compiler executable has invalid segments: " + llvm::toString(segments.takeError()));
  for (const auto &segment : *segments)
    if (segment.p_type == llvm::ELF::PT_LOAD && (segment.p_flags & llvm::ELF::PF_X) &&
        header.e_entry >= segment.p_vaddr && header.e_entry - segment.p_vaddr < segment.p_memsz)
      return;
  reject("compiler executable entry is not in an executable load segment");
}
Layout layout() {
  std::string error;
  auto executable = support::current_executable_path_v1(error);
  if (!executable) reject(error);
  // Build-tree use is available only at the exact configured executable path.
  // A copied/installed driver must never fall back into the source checkout.
  if (support::paths_refer_to_same_location_v1(*executable, REGION_BUILD_DRIVER, error))
    return {REGION_BUILD_INCLUDE, REGION_BUILD_PRIVATE_HEADER, REGION_BUILD_CANDIDATES, REGION_BUILD_RUNTIME, true};
  if (!error.empty()) reject(error);
  const auto prefix = (executable->parent_path() / REGION_PREFIX_FROM_BIN).lexically_normal();
  const auto private_dir = prefix / REGION_INSTALL_PRIVATE;
  return {prefix / REGION_INSTALL_INCLUDE, private_dir / "include/closed_host_v1.h",
          private_dir / REGION_CANDIDATES_FILENAME,
          prefix / REGION_INSTALL_LIB / REGION_RUNTIME_FILENAME};
}

Staging::Staging(const fs::path &parent) {
    auto pattern = (parent / ".mdslc-region-XXXXXX").string();
    std::vector<char> bytes(pattern.begin(), pattern.end()); bytes.push_back('\0');
    auto *created = ::mkdtemp(bytes.data());
    if (!created) reject("cannot create private output staging: " + std::string(std::strerror(errno)));
    path = created;
    fs::create_directory(path / "helper");
    fs::create_directory(path / "tool-tmp");
  }
Staging::~Staging() { std::error_code ignored; fs::remove_all(path, ignored); }
Artifact Staging::captureHostIR(const std::string &issued) const {
  // The first snapshot must match the compiler's bytes, not merely remain
  // unchanged from whatever reached the staging directory.
  return Artifact::capture(path / "host.ll", digest(issued).c_str());
}

void write(const fs::path &path, const std::string &bytes) {
  std::ofstream out(path, std::ios::binary); out << bytes; out.close();
  if (!out) reject("cannot write compiler-owned artifact: " + path.string());
}

void validateNewOutput(const fs::path &output) {
  std::string error;
  if (!support::prospective_output_path_supported_v1(output, error)) reject(error);
  if (!fs::is_directory(output.parent_path())) reject("output parent does not exist");
  if (fs::symlink_status(output).type() != fs::file_type::not_found)
    reject("output already exists; use a new output path (no overwrite is performed)");
}
codegen::ClosedCpuPolicy parseCandidatePolicy(const std::string &name) {
  if (name == "automatic") return codegen::ClosedCpuPolicy::Automatic;
  if (name == "native-strict") return codegen::ClosedCpuPolicy::NativeStrict;
  if (name == "generated-strict") return codegen::ClosedCpuPolicy::GeneratedStrict;
  if (name == "generated-reassociate") return codegen::ClosedCpuPolicy::GeneratedReassociate;
  if (name == "generated-strict-avx") return codegen::ClosedCpuPolicy::GeneratedStrictAvx;
  if (name == "generated-strict-avx2") return codegen::ClosedCpuPolicy::GeneratedStrictAvx2;
  if (name == "generated-strict-avx512f") return codegen::ClosedCpuPolicy::GeneratedStrictAvx512f;
  if (name == "generated-nvvm") return codegen::ClosedCpuPolicy::GeneratedNvvm;
  if (name == "generated-rocdl") return codegen::ClosedCpuPolicy::GeneratedRocdl;
  if (name == "existing-native") return codegen::ClosedCpuPolicy::ExistingNative;
  if (name == "openblas") return codegen::ClosedCpuPolicy::OpenBLAS;
  reject("unknown built-in candidate: " + name);
}
const char *candidatePolicyUsage() {
  return "automatic|native-strict|generated-strict|generated-strict-avx|generated-strict-avx2|generated-strict-avx512f|generated-reassociate|generated-nvvm|generated-rocdl|existing-native|openblas";
}
codegen::ClosedHostOptimization parseOptimization(const std::string &name) {
  if (name == "none") return codegen::ClosedHostOptimization::None;
  if (name == "publication-read-forwarding")
    return codegen::ClosedHostOptimization::PublicationReadForwarding;
  if (name == "strict-fused-pair")
    return codegen::ClosedHostOptimization::StrictFusedPair;
  if (name == "reuse-last-use")
    return codegen::ClosedHostOptimization::ReuseLastUse;
  if (name == "project-broadcast")
    return codegen::ClosedHostOptimization::ProjectBroadcast;
  if (name == "project-then-reuse")
    return codegen::ClosedHostOptimization::ProjectThenReuse;
  if (name == "stream-columns")
    return codegen::ClosedHostOptimization::StreamColumns;
  if (name == "slice-iterate")
    return codegen::ClosedHostOptimization::SliceIterate;
  if (name == "vectorize-iterate")
    return codegen::ClosedHostOptimization::VectorizeIterate;
  if (name == "unroll-iterate")
    return codegen::ClosedHostOptimization::UnrollIterate;
  if (name == "carry-reductions")
    return codegen::ClosedHostOptimization::CarryReductions;
  if (name == "fuse-map-sum")
    return codegen::ClosedHostOptimization::FuseMapSum;
  if (name == "fuse-map-chain")
    return codegen::ClosedHostOptimization::FuseMapChain;
  if (name == "fuse-broadcast-reduction")
    return codegen::ClosedHostOptimization::FuseBroadcastReduction;
  reject("unknown region optimization: " + name);
}
const char *optimizationUsage() {
  return "none|publication-read-forwarding|strict-fused-pair|reuse-last-use|project-broadcast|project-then-reuse|fuse-map-sum|carry-reductions|fuse-map-chain|fuse-broadcast-reduction|unroll-iterate|vectorize-iterate|slice-iterate|stream-columns";
}
Installation::Installation() : Installation(layout()) {}
Installation Installation::pinnedBuildTreeForTesting() {
  return Installation({REGION_BUILD_INCLUDE, REGION_BUILD_PRIVATE_HEADER,
      REGION_BUILD_CANDIDATES, REGION_BUILD_RUNTIME, true});
}
Installation::Installation(Layout selected_layout)
    : installed(std::move(selected_layout)), clang(Artifact::capture(REGION_CLANG, REGION_CLANG_SHA)),
      linker(Artifact::capture(REGION_LINKER, REGION_LINKER_SHA)),
      candidates(Artifact::capture(installed.candidates,
          installed.build_tree ? REGION_CANDIDATES_SHA : REGION_INSTALLED_CANDIDATES_SHA)),
      runtime(Artifact::capture(installed.runtime,
          installed.build_tree ? REGION_RUNTIME_SHA : REGION_INSTALLED_RUNTIME_SHA)),
      provider(std::strlen(REGION_PROVIDER_PATH)
          ? std::optional<Artifact>(Artifact::capture(REGION_PROVIDER_PATH, REGION_PROVIDER_SHA))
          : std::nullopt),
      public_header(Artifact::capture(installed.include / "matcore/region.h")),
      storage_header(Artifact::capture(installed.include / "matcore/detail/region_storage.h")),
      private_header(Artifact::capture(installed.header)) {
  if (std::strlen(REGION_CUDA_DRIVER_PATH))
    accelerators.push_back(Artifact::capture(REGION_CUDA_DRIVER_PATH, REGION_CUDA_DRIVER_SHA));
  if (std::strlen(REGION_HIP_RUNTIME_PATH))
    accelerators.push_back(Artifact::capture(REGION_HIP_RUNTIME_PATH, REGION_HIP_RUNTIME_SHA));
}
std::vector<codegen::TrustedSymbolArtifact> Installation::symbolArtifacts() const {
  std::vector<codegen::TrustedSymbolArtifact> result{
      {codegen::SymbolArtifactOwner::MatcoreRuntime,
       llvm::MemoryBufferRef(runtime.bytes, "canonical Matcore Runtime")},
      {codegen::SymbolArtifactOwner::PrivateCandidates,
       llvm::MemoryBufferRef(candidates.bytes, "isolated private candidates"),
       !accelerators.empty()}};
  if (provider) result.push_back({codegen::SymbolArtifactOwner::ExternalProvider,
      llvm::MemoryBufferRef(provider->bytes, "canonical OpenBLAS provider")});
  for (const auto &artifact : accelerators)
    result.push_back({codegen::SymbolArtifactOwner::ExternalProvider,
        llvm::MemoryBufferRef(artifact.bytes, "pinned GPU driver/runtime")});
  return result;
}
void Installation::unchanged() const {
  for (const auto *artifact : {&candidates, &runtime, &public_header, &storage_header, &private_header, &clang, &linker})
    artifact->unchanged();
  if (provider) provider->unchanged();
  for (const auto &artifact : accelerators) artifact.unchanged();
}
frontend::Options Installation::options(const fs::path &source, const std::vector<std::string> &host_options) const {
  frontend::Options result;
  result.input_path = source.string(); result.clang_path = REGION_CLANG;
  result.clang_resource_directory = REGION_RESOURCE_DIR;
  result.compiler_arguments = host_options;
  result.compiler_arguments.push_back("-I" + installed.include.string());
  if (REGION_SANITIZED) result.compiler_arguments.push_back("-fsanitize=address,undefined");
  return result;
}
codegen::ExperimentalCompilerInputs Installation::compilerInputs(const fs::path &staging) const {
  return {REGION_CLANG, REGION_RESOURCE_DIR, installed.include, installed.header,
          staging, bool(REGION_SANITIZED), symbolArtifacts()};
}
static void compileAndPublishImpl(const Installation &installation, const Staging &staging,
    const fs::path &output, bool compile_only, const std::string &derived_ir,
    const std::function<void()> &inputs_unchanged,
    const SourcePatternInstance *source_pattern) {
  const auto &installed = installation.installed;
  const auto &provider = installation.provider;
  const auto binary = staging.path / "result";
  auto unchanged = [&] {
    inputs_unchanged(); installation.unchanged();
    if (source_pattern) source_pattern->unchanged();
  };
  unchanged();
  write(staging.path / "host.ll", derived_ir);
  const auto issued_ir = staging.captureHostIR(derived_ir);
  support::ProcessRequestV1 process;
  process.working_directory = staging.path;
  process.environment = support::compiler_environment_sanitization_v1();
  // Clang may create/delete a temporary object when linking LLVM input. An
  // inherited TMPDIR can be the captured host working/include directory; our
  // own compilation would then invalidate its metadata. This pre-created
  // private child is outside the source input set, without exempting any input
  // directory from unchanged verification.
  process.environment.push_back({"TMPDIR", (staging.path / "tool-tmp").string()});
  // These are tool/library search inputs, not source semantics. Only configured
  // system-toolchain paths and explicit Matcore artifacts may reach final link.
  for (const auto *name : {"COMPILER_PATH", "GCC_EXEC_PREFIX", "LIBRARY_PATH",
       "LD_RUN_PATH", "LDEMULATION", "GNUTARGET", "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"})
    process.environment.push_back({name, std::nullopt});
  process.argv = {REGION_CLANG, "--no-default-config", "-resource-dir=" REGION_RESOURCE_DIR,
                  "-x", "ir", issued_ir.path.string(), "-O2", "-o", binary.string()};
  if (REGION_SANITIZED) process.argv.push_back("-fsanitize=address,undefined");
  if (compile_only) process.argv.push_back("-c");
  else {
    process.argv.push_back("--ld-path=" REGION_LINKER);
    if (source_pattern)
      process.argv.insert(process.argv.end(), {"-Xlinker", "--enable-new-dtags"});
    // Both owning DSOs are explicit dependencies. Runtime is not an indirect
    // RUNPATH search through the private library's installation directory.
    process.argv.insert(process.argv.end(), {"-x", "none", "-Xlinker", "--no-as-needed",
      (source_pattern ? source_pattern->candidatePath() : installed.candidates).string(),
      installed.runtime.string(),
      "-lm", "-pthread", "-Xlinker", "-rpath", "-Xlinker", installed.runtime.parent_path().string(),
      "-Xlinker", "-rpath", "-Xlinker",
      (source_pattern ? source_pattern->candidatePath() : installed.candidates).parent_path().string()});
    // Runtime's installed image has no RPATH. Bind its already-authenticated
    // provider as a direct dependency too: executable RUNPATH does not cover
    // a transitive Runtime -> provider lookup. Never rediscover it with -l.
    if (provider)
      process.argv.insert(process.argv.end(), {provider->path.string(),
        "-Xlinker", "-rpath", "-Xlinker", provider->path.parent_path().string()});
    for (const auto &artifact : installation.accelerators)
      process.argv.insert(process.argv.end(), {artifact.path.string(),
        "-Xlinker", "-rpath", "-Xlinker", artifact.path.parent_path().string()});
  }
  auto linked = support::run_process_v1(process);
  std::cerr << linked.stderr_text;
  if (!linked.launched || linked.exit_code != 0) reject("ordinary Clang artifact compilation/link failed: " + linked.error);
  issued_ir.unchanged(); unchanged();
  const auto final = Artifact::capture(binary);
  verifyOutput(final, compile_only);
  if (source_pattern) source_pattern->verifyExecutable(final);
  // Same filesystem, atomic no-clobber publication. An output racing into
  // existence is never overwritten; failed compiles leave no published file.
  unchanged();
  final.unchanged();
  fs::create_hard_link(binary, output);
}
void compileAndPublish(const Installation &installation, const Staging &staging,
    const fs::path &output, bool compile_only, const std::string &derived_ir,
    const std::function<void()> &inputs_unchanged) {
  compileAndPublishImpl(installation, staging, output, compile_only, derived_ir, inputs_unchanged, nullptr);
}
void compileSourcePatternAndPublish(const Installation &installation, const Staging &staging,
    const fs::path &output, const codegen::ExperimentalLLVMCompilation &compilation,
    const SourcePatternInstance &source_pattern) {
  if (source_pattern.installation_ != &installation)
    reject("source-pattern publication installation differs from its issuance owner");
  if (source_pattern.bundle_->output_ != output)
    reject("source-pattern publication output differs from its owned private bundle association");
  auto unchanged = [&] { source_pattern.verifyCompilation(compilation); };
  unchanged();
  compileAndPublishImpl(installation, staging, output, false, compilation.llvm_ir, unchanged, &source_pattern);
}
} // namespace matcore::mdslc::driver
