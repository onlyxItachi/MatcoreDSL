// Noninstalled deterministic attack controls. Each hook runs after capture,
// so a valid foreign leaf/object/DSO cannot borrow this source request's seal.
#include "SourcePattern.h"
#include "../../lib/support/platform_support.h"
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace dr = matcore::mdslc::driver;
namespace fe = matcore::mdslc::frontend;
namespace cg = matcore::mdslc::codegen;
namespace support = matcore::mdslc::support;
namespace fs = std::filesystem;
namespace {
unsigned checks = 0, failures = 0;
void check(bool okay, const std::string &label) {
  ++checks;
  if (!okay) { ++failures; std::cerr << "FAIL source pattern mutation: " << label << '\n'; }
}
std::string read(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("missing independent fixture artifact");
  return {std::istreambuf_iterator<char>(input), {}};
}
constexpr auto helper = R"cpp(#pragma once
#include <matcore/region.h>
namespace helper {
inline matcore::mdsl::Value product(matcore::mdsl::Value a,
                                   matcore::mdsl::Value b) noexcept {
  return matcore::mdsl::gemm(a,b,matcore::mdsl::Numerics::strict_f32);
}
}
)cpp";
constexpr auto source = R"cpp(#include "math.h"
namespace md = matcore::mdsl;
MATCORE_REGION md::Result pipeline(md::Storage A,md::Storage C) noexcept {
  auto a=md::read(A,1,1);
  auto c=helper::product(a,a);
  md::publish(c,C);
  md::observe(C);
  return md::complete();
}
int main(){float a=3,c=-1;auto r=pipeline({&a,1,1,1},{&c,1,1,1,md::Access::read_write});return !r||c!=9;}
)cpp";
struct Fixture {
  std::optional<support::TempDirectoryV1> inputs;
  std::optional<support::TempDirectoryV1> outputs;
  fs::path main, header, output;
  explicit Fixture(const std::string &label) {
    std::string error;
    inputs = support::create_temp_directory_v1("mdslc-source-pattern-input-" + label, error);
    outputs = support::create_temp_directory_v1("mdslc-source-pattern-output-" + label, error);
    if (!inputs || !outputs) throw std::runtime_error(error);
    main = inputs->path() / "source.mdsl";
    header = inputs->path() / "math.h";
    output = outputs->path() / "issued-executable";
    dr::write(main, source); dr::write(header, helper);
  }
  fe::ClosedRegionAdmissionResult admit(const dr::Installation &installation,
                                       const std::string &region = "pipeline") {
    return fe::admitExperimentalRegionHost(installation.options(main, {}), inputs->path().string(),
        {installation.public_header.path.string(), installation.storage_header.path.string()}, region);
  }
};
struct Donor { std::string llvm, object, dso, manifest, issuer_manifest; };
Donor captureDonor(const dr::SourcePatternBundle &bundle,
                   const dr::SourcePatternInstance &issued) {
  issued.unchanged();
  return {read(bundle.path() / "gemm.ll"), read(bundle.path() / "gemm.o"),
          read(issued.candidatePath()), read(bundle.path() / "source-pattern.manifest"),
          read(bundle.path() / "gemm.ll.manifest")};
}
Donor donor(const dr::Installation &installation, dr::OutputTileRequest tiles) {
  Fixture fixture("donor");
  dr::SourcePatternBundle bundle(fixture.output);
  auto admitted = fixture.admit(installation);
  if (!admitted) throw std::runtime_error(admitted.error);
  auto issued = dr::SourcePatternInstance::issue(installation, bundle, *admitted.evidence,
      "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles);
  return captureDonor(bundle, issued);
}
struct MutationTrace {
  enum class Kind { CapturedInput, ChangedArtifact, PreexistingIssuedOutput };
  Kind kind = Kind::ChangedArtifact;
  bool completed = false;
  fs::path changed_path;
  bool expectedRefusal(const std::string &error) const {
    if (!completed || changed_path.empty() || !error.ends_with(changed_path.string())) return false;
    switch (kind) {
    case Kind::CapturedInput: return error.starts_with("captured ") && error.find("changed") != std::string::npos;
    case Kind::ChangedArtifact: return error.starts_with("compiler artifact changed");
    case Kind::PreexistingIssuedOutput: return error.starts_with("source-pattern issued output already exists:");
    }
    return false;
  }
};
template<class MakeHook>
void reject(const dr::Installation &installation, dr::OutputTileRequest tiles,
            const char *label, MakeHook make_hook) {
  Fixture fixture(label);
  fs::path bundle_path;
  MutationTrace trace;
  bool rejected = false;
  std::string error;
  {
    dr::SourcePatternBundle bundle(fixture.output);
    bundle_path = bundle.path();
    auto admitted = fixture.admit(installation);
    check(bool(admitted), std::string(label) + " authentic source control: " + admitted.error);
    if (!admitted) return;
    dr::SourcePatternTestHooks hooks;
    make_hook(hooks, fixture, trace);
    try {
      auto instance = dr::SourcePatternInstance::issueForTesting(installation, bundle,
          *admitted.evidence, "pipeline", cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, tiles, hooks);
      instance.unchanged();
    } catch (const std::exception &failure) { rejected = true; error = failure.what(); }
    check(rejected && trace.expectedRefusal(error),
          std::string(label) + " completed mutation and reached its expected captured-path refusal: " + error);
    check(!fs::exists(fixture.output), std::string(label) + " did not publish executable");
  }
  check(!fs::exists(bundle_path), std::string(label) + " removed only its failed owned bundle");
}
std::string manifestField(const std::string &manifest, const std::string &key) {
  const auto prefix = key + "=";
  const auto position = manifest.find("\n" + prefix);
  const auto begin = manifest.starts_with(prefix) ? prefix.size() :
      position == std::string::npos ? std::string::npos : position + 1 + prefix.size();
  if (begin == std::string::npos) throw std::runtime_error("missing issued manifest field: " + key);
  const auto end = manifest.find('\n', begin);
  if (end == std::string::npos || end == begin || manifest.find("\n" + prefix, begin) != std::string::npos)
    throw std::runtime_error("ambiguous issued manifest field: " + key);
  return manifest.substr(begin, end - begin);
}
void crossRealizationControls(const dr::Installation &installation, std::int64_t m,
                              std::int64_t n) {
  const auto parameters = std::to_string(m) + "x" + std::to_string(n);
  Fixture fixture("same-source-realizations-" + parameters), other("different-source-" + parameters);
  const auto peeled_output = fixture.outputs->path() / "peeled-executable";
  dr::SourcePatternBundle old_bundle(fixture.output), peeled_bundle(peeled_output);
  dr::Staging old_stage(fixture.outputs->path()), peeled_stage(fixture.outputs->path());
  for (const auto *stage : {&old_stage, &peeled_stage}) {
    dr::write(stage->path / "host.ll", "");
    dr::write(stage->path / "result", "");
  }
  const auto control_stage = [&](const std::string &direction, const char *kind) {
    return fixture.outputs->path() / (direction + "-" + kind);
  };
  // Admission freezes the actual source context. Do not let directory creation
  // impersonate a typed source/request/compilation rejection later in this test.
  for (const auto *direction : {"old", "peeled"})
    for (const auto *kind : {"bytes", "binding", "source", "factory"})
      fs::create_directory(control_stage(direction, kind));
  auto admitted = fixture.admit(installation), stale = other.admit(installation);
  if (!admitted || !stale) throw std::runtime_error(admitted.error + stale.error);
  const dr::OutputTileRequest old_request{m, n, dr::SourcePatternRealizationV1::OutputTiledMKN};
  const dr::OutputTileRequest peeled_request{m, n, dr::SourcePatternRealizationV1::OutputTiledPeelNMKN};
  auto old_instance = dr::SourcePatternInstance::issue(installation, old_bundle, *admitted.evidence,
      "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, old_request);
  auto peeled_instance = dr::SourcePatternInstance::issue(installation, peeled_bundle, *admitted.evidence,
      "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, peeled_request);
  const auto old = captureDonor(old_bundle, old_instance), peeled = captureDonor(peeled_bundle, peeled_instance);
  check(manifestField(old.manifest, "source_context_sha256") ==
            manifestField(peeled.manifest, "source_context_sha256") &&
            manifestField(old.manifest, "pattern_parameters") == manifestField(peeled.manifest, "pattern_parameters") &&
            manifestField(old.manifest, "region_name_hex") == manifestField(peeled.manifest, "region_name_hex"),
        parameters + " opposite realizations share the exact source, entry and tile request");
  check(manifestField(old.manifest, "schema") == "matcore-source-output-pattern-v1" &&
            manifestField(peeled.manifest, "schema") == "matcore-source-output-peel-n-v1" &&
            manifestField(peeled.manifest, "realization") == "output-tiled-peel-n-mkn" &&
            old.issuer_manifest != peeled.issuer_manifest &&
            manifestField(old.manifest, "binding_sha256") != manifestField(peeled.manifest, "binding_sha256") &&
            manifestField(old.manifest, "candidate_soname") != manifestField(peeled.manifest, "candidate_soname") &&
            old.dso != peeled.dso,
        parameters + " source/issuer manifests and request-bound SONAME/DSO distinguish realizations");
  if (n == 1)
    check(old.llvm == peeled.llvm && old.object == peeled.object &&
              manifestField(old.manifest, "llvm_sha256") == manifestField(peeled.manifest, "llvm_sha256") &&
              manifestField(old.manifest, "object_sha256") == manifestField(peeled.manifest, "object_sha256"),
          parameters + " no-tail identity has equal LLVM/object bytes without equal execution authority");
  else
    check(old.llvm != peeled.llvm && old.object != peeled.object,
          parameters + " both valid same-tile donors actually differ in scheduled code");
  auto old_inputs = old_instance.compilerInputs(old_stage.path / "helper", *admitted.evidence);
  auto peeled_inputs = peeled_instance.compilerInputs(peeled_stage.path / "helper", *admitted.evidence);
  auto old_compiled = cg::compileExperimentalRegionToLLVM(*admitted.evidence, old_inputs,
      cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
  auto peeled_compiled = cg::compileExperimentalRegionToLLVM(*admitted.evidence, peeled_inputs,
      cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
  if (!old_compiled || !peeled_compiled) throw std::runtime_error(old_compiled.error + peeled_compiled.error);
  old_instance.verifyCompilation(*old_compiled.compilation);
  peeled_instance.verifyCompilation(*peeled_compiled.compilation);
  check(true, parameters + " both source/instance/compilation pairs pass independent positive controls");
  const std::string bytes_error = "source-pattern artifact bytes differ from the immutable issued candidate binding";
  const std::string source_error = "source-pattern artifact differs from the authenticated source/entry/policy binding";
  const std::string pairing_error = "source-pattern publication differs from its compiler-produced source/instance/LLVM pairing";
  const auto typed = [&](const char *direction, const dr::SourcePatternInstance &instance,
      const cg::ExperimentalCompilerInputs &inputs, const cg::ExperimentalCompilerInputs &opposite_inputs,
      const Donor &opposite, const cg::ExperimentalLLVMCompilation &compiled,
      const cg::ExperimentalLLVMCompilation &opposite_compiled, const dr::Staging &stage,
      const fs::path &output) {
    const auto refuse_input = [&](cg::ExperimentalCompilerInputs changed,
        const fe::AuthenticatedClosedRegionEvidence &evidence, const char *kind,
        const std::string &expected) {
      changed.staging_directory = control_stage(direction, kind);
      const auto result = cg::compileExperimentalRegionToLLVM(evidence, changed,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      check(!result && result.error == expected &&
                !fs::exists(changed.staging_directory / "region-helper.cpp"),
            parameters + " " + direction + " typed " + kind + " swap reaches its exact pre-helper refusal: " + result.error);
    };
    auto foreign_bytes = inputs;
    for (auto &artifact : foreign_bytes.symbol_artifacts)
      if (artifact.owner == cg::SymbolArtifactOwner::PrivateCandidates)
        artifact.bytes = llvm::MemoryBufferRef(opposite.dso, "valid same-tile opposite realization");
    refuse_input(foreign_bytes, *admitted.evidence, "bytes", bytes_error);
    auto foreign_binding = inputs;
    foreign_binding.source_pattern_binding = opposite_inputs.source_pattern_binding;
    refuse_input(foreign_binding, *admitted.evidence, "binding", bytes_error);
    refuse_input(inputs, *stale.evidence, "source", source_error);
    bool factory_refused = false;
    std::string factory_error;
    try { (void)instance.compilerInputs(control_stage(direction, "factory"), *stale.evidence); }
    catch (const std::exception &failure) { factory_refused = true; factory_error = failure.what(); }
    check(factory_refused && factory_error == source_error,
          parameters + " " + direction + " input factory refuses another authenticated source at the typed seal");
    const auto refuse_compilation = [&](const cg::ExperimentalLLVMCompilation &changed, const char *kind) {
      bool refused = false;
      std::string error;
      try { dr::compileSourcePatternAndPublish(installation, stage, output, changed, instance); }
      catch (const std::exception &failure) { refused = true; error = failure.what(); }
      check(refused && error == pairing_error && !fs::exists(output) &&
                read(stage.path / "host.ll").empty() && read(stage.path / "result").empty(),
            parameters + " " + direction + " " + kind + " swap reaches exact pre-link pairing refusal: " + error);
    };
    refuse_compilation(opposite_compiled, "complete compiled-result");
    auto transferred_seal = compiled;
    transferred_seal.source_pattern_compilation = opposite_compiled.source_pattern_compilation;
    refuse_compilation(transferred_seal, "compiled-result seal only");
    instance.verifyCompilation(compiled);
    check(true, parameters + " " + direction + " original typed compilation remains valid after refusals");
  };
  typed("old", old_instance, old_inputs, peeled_inputs, peeled, *old_compiled.compilation,
        *peeled_compiled.compilation, old_stage, fixture.output);
  typed("peeled", peeled_instance, peeled_inputs, old_inputs, old, *peeled_compiled.compilation,
        *old_compiled.compilation, peeled_stage, peeled_output);
  // Foreign code is always produced by the closed issuer, not caller IR. For
  // unit N, equal LLVM/object bytes are not mutations; DSO and manifest seals
  // are still different and must fail in both directions.
  const auto phases = [&](dr::OutputTileRequest request, const Donor &replacement,
                          const std::string &direction) {
    const auto label = "same-tiles-" + parameters + "-" + direction;
    if (n != 1) {
      reject(installation, request, (label + "-llvm").c_str(), [&](auto &hooks, auto &, MutationTrace &trace) {
        hooks.after_issue = [&](const fs::path &path) {
          dr::write(path / "gemm.ll", replacement.llvm);
          trace.changed_path = path / "gemm.ll"; trace.completed = true;
        };
      });
      reject(installation, request, (label + "-object").c_str(), [&](auto &hooks, auto &, MutationTrace &trace) {
        hooks.after_object = [&](const fs::path &path) {
          dr::write(path / "gemm.o", replacement.object);
          trace.changed_path = path / "gemm.o"; trace.completed = true;
        };
      });
    }
    reject(installation, request, (label + "-dso").c_str(), [&](auto &hooks, auto &, MutationTrace &trace) {
      hooks.after_dso = [&](const fs::path &path) {
        for (const auto &entry : fs::directory_iterator(path))
          if (entry.path().extension() == ".so") {
            if (trace.completed) throw std::runtime_error("ambiguous issued candidate DSO");
            dr::write(entry.path(), replacement.dso);
            trace.changed_path = entry.path(); trace.completed = true;
          }
      };
    });
    reject(installation, request, (label + "-manifest").c_str(), [&](auto &hooks, auto &, MutationTrace &trace) {
      trace.kind = MutationTrace::Kind::PreexistingIssuedOutput;
      hooks.after_dso = [&](const fs::path &path) {
        dr::write(path / "source-pattern.manifest", replacement.manifest);
        trace.changed_path = path / "source-pattern.manifest"; trace.completed = true;
      };
    });
  };
  phases(old_request, peeled, "old-replaced-by-peeled");
  phases(peeled_request, old, "peeled-replaced-by-old");
}
}
int main(int argc, char **argv) {
  try {
    const bool peel_n = argc == 2 && std::string(argv[1]) == "--peel-n";
    if (argc != 1 && !peel_n)
      throw std::runtime_error("usage: source-pattern-mutations [--peel-n]");
    const auto realization = peel_n ? dr::SourcePatternRealizationV1::OutputTiledPeelNMKN :
                                     dr::SourcePatternRealizationV1::OutputTiledMKN;
    const auto tiles = [realization](std::int64_t m, std::int64_t n) {
      return dr::OutputTileRequest{m, n, realization};
    };
    const auto unknown = static_cast<dr::SourcePatternRealizationV1>(-1);
    bool unknown_parse_refused = false, unknown_invocation_refused = false;
    try { (void)dr::parseOutputTileRequest("3,5", unknown); }
    catch (const std::exception &failure) {
      unknown_parse_refused = std::string(failure.what()) == "unknown source-pattern realization";
    }
    try {
      dr::validateSourcePatternInvocation(cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, false, unknown);
    } catch (const std::exception &failure) {
      unknown_invocation_refused = std::string(failure.what()) == "unknown source-pattern realization";
    }
    check(unknown_parse_refused, "tile parser refuses an unknown typed realization instead of selecting the old route");
    check(unknown_invocation_refused, "source invocation refuses an unknown typed realization before issuance");
    const auto rejects_known_non_tile = [](dr::SourcePatternRealizationV1 kind) {
      try { (void)dr::parseOutputTileRequest("3,5", kind); }
      catch (const std::exception &failure) {
        return std::string(failure.what()) == "scalar schedule does not accept a tile request";
      }
      return false;
    };
    check(rejects_known_non_tile(dr::SourcePatternRealizationV1::ScalarMNK), "scalar schedule refuses tile request");
    check(rejects_known_non_tile(dr::SourcePatternRealizationV1::StrictFusedPair), "strict pair refuses tile request");
    check(rejects_known_non_tile(dr::SourcePatternRealizationV1::StrictAvx2), "strict AVX2 refuses tile request");
    // Synthetic refusal-classifier controls are separate from the real issue
    // mutations below. A partial hook or path-prefix coincidence cannot pass.
    MutationTrace classifier;
    classifier.changed_path = "/synthetic-independent-control/gemm.ll";
    const auto correct_reason = "compiler artifact changed during compilation: " + classifier.changed_path.string();
    check(!classifier.expectedRefusal(correct_reason), "unfinished hook cannot satisfy its expected exception");
    classifier.completed = true;
    check(classifier.expectedRefusal(correct_reason), "finished mutation has an exact positive diagnostic control");
    check(!classifier.expectedRefusal(correct_reason + ".manifest") &&
              !classifier.expectedRefusal("unrelated exception: " + classifier.changed_path.string()),
          "path prefix or unrelated exception cannot satisfy a changed-artifact control");
    const auto installation = dr::Installation::pinnedBuildTreeForTesting();
    const auto foreign = donor(installation, tiles(5, 3));
    const auto stale = donor(installation, tiles(3, 5));
    check(foreign.llvm != stale.llvm && foreign.object != stale.object && foreign.dso != stale.dso,
          "independent valid source donors differ in tile realization");
    {
      Fixture bound("consumer-binding"), other("other-source-binding");
      dr::SourcePatternBundle bundle(bound.output);
      const auto stage = [&](const char *name) { return bound.outputs->path() / name; };
      for (const auto *name : {"positive", "wrong-source-factory", "other-source-direct-consumer",
                              "candidate-policy-change", "optimization-change", "sanitizer-profile-change",
                              "valid-candidate-bytes-change", "worker-contract-change",
                              "lifetime-control-change", "unknown-lifetime"})
        fs::create_directory(stage(name));
      auto a = bound.admit(installation), b = other.admit(installation);
      if (!a || !b) throw std::runtime_error(a.error + b.error);
      auto instance = dr::SourcePatternInstance::issue(installation, bundle, *a.evidence,
          "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(3, 5));
      auto inputs = instance.compilerInputs(stage("positive"), *a.evidence);
      const auto positive = cg::compileExperimentalRegionToLLVM(*a.evidence, inputs,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      check(bool(positive), "exact source-bound consumer compiles: " + positive.error);
      bool factory_rejected = false;
      try { (void)instance.compilerInputs(stage("wrong-source-factory"), *b.evidence); }
      catch (const std::exception &error) {
        factory_rejected = std::string(error.what()).find("source-pattern") != std::string::npos;
      }
      check(factory_rejected, "private input factory refuses another authenticated physical source");
      const auto reject_consumer = [&](const fe::AuthenticatedClosedRegionEvidence &evidence,
          cg::ExperimentalCompilerInputs changed, cg::ClosedCpuPolicy policy,
          cg::ClosedHostOptimization optimization, const char *label) {
        changed.staging_directory = stage(label);
        const auto result = cg::compileExperimentalRegionToLLVM(evidence, changed, policy, optimization);
        check(!result && result.error.find("source-pattern") != std::string::npos &&
                  !fs::exists(changed.staging_directory / "region-helper.cpp"),
              std::string("compileRegion independently refuses ") + label + ": " + result.error);
      };
      reject_consumer(*b.evidence, inputs, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, "other-source-direct-consumer");
      reject_consumer(*a.evidence, inputs, cg::ClosedCpuPolicy::NativeStrict,
          cg::ClosedHostOptimization::None, "candidate-policy-change");
      reject_consumer(*a.evidence, inputs, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::PublicationReadForwarding, "optimization-change");
      auto lifetime = inputs;
      lifetime.tensor_lifetime = cg::TensorLifetime::Retire;
      reject_consumer(*a.evidence, lifetime, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, "lifetime-control-change");
      lifetime.source_pattern_binding.reset();
      lifetime.pipeline = cg::ExperimentalCompilerPipeline::Hybrid;
      lifetime.staging_directory = stage("unknown-lifetime");
      lifetime.tensor_lifetime = static_cast<cg::TensorLifetime>(99);
      auto denied = cg::compileExperimentalRegionToLLVM(*a.evidence, lifetime,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      check(!denied && denied.error == "unknown tensor lifetime" &&
            fs::is_empty(lifetime.staging_directory), "unknown lifetime ignored before emission");
      auto profile = inputs;
      profile.address_undefined_sanitizers = !profile.address_undefined_sanitizers;
      reject_consumer(*a.evidence, profile, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, "sanitizer-profile-change");
      auto bytes = inputs, workers = inputs;
      for (auto &artifact : bytes.symbol_artifacts)
        if (artifact.owner == cg::SymbolArtifactOwner::PrivateCandidates)
          artifact.bytes = llvm::MemoryBufferRef(foreign.dso, "valid foreign candidate DSO");
      for (auto &artifact : workers.symbol_artifacts)
        if (artifact.owner == cg::SymbolArtifactOwner::PrivateCandidates)
          artifact.requires_worker_threads = !artifact.requires_worker_threads;
      reject_consumer(*a.evidence, bytes, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, "valid-candidate-bytes-change");
      reject_consumer(*a.evidence, workers, cg::ClosedCpuPolicy::GeneratedStrict,
          cg::ClosedHostOptimization::None, "worker-contract-change");
    }
    {
      // The two entries share the exact physical source/header closure, so a
      // source-file digest alone cannot distinguish their execution authority.
      Fixture fixture("same-source-different-entry");
      std::string two_entries = source;
      const auto insertion = two_entries.find("int main()");
      if (insertion == std::string::npos) throw std::runtime_error("missing ordinary fixture main");
      two_entries.insert(insertion, R"cpp(MATCORE_REGION md::Result alternate(md::Storage A,md::Storage C) noexcept {
  auto a=md::read(A,1,1);
  auto c=helper::product(a,a);
  md::publish(c,C);
  md::observe(C);
  return md::complete();
}
)cpp");
      dr::write(fixture.main, two_entries);
      dr::SourcePatternBundle bundle(fixture.output);
      const auto staging = fixture.outputs->path() / "entry-consumer";
      fs::create_directory(staging);
      auto a = fixture.admit(installation), b = fixture.admit(installation, "alternate");
      if (!a || !b) throw std::runtime_error(a.error + b.error);
      auto instance = dr::SourcePatternInstance::issue(installation, bundle, *a.evidence,
          "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(3, 5));
      auto inputs = instance.compilerInputs(staging, *a.evidence);
      const auto changed = cg::compileExperimentalRegionToLLVM(*b.evidence, inputs,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      check(!changed && changed.error.find("source-pattern") != std::string::npos &&
                !fs::exists(staging / "region-helper.cpp"),
            "compileRegion refuses same physical source but different selected entry");
      bool refused = false;
      try { (void)instance.compilerInputs(staging, *b.evidence); }
      catch (const std::exception &error) {
        refused = std::string(error.what()).find("source-pattern") != std::string::npos;
      }
      check(refused, "private input factory refuses a different entry from the same source");
    }
    {
      // Create every source, bundle and helper/publication stage before either
      // admission. A generic CWD/directory-change refusal is not evidence that
      // the typed publication boundary rejects a cross-wired compilation.
      Fixture a_fixture("publish-A"), b_fixture("publish-B");
      const auto tiles_output = a_fixture.outputs->path() / "other-tiles-executable";
      dr::SourcePatternBundle a_bundle(a_fixture.output), b_bundle(b_fixture.output), tiles_bundle(tiles_output);
      dr::Staging a_stage(a_fixture.outputs->path()), b_stage(b_fixture.outputs->path()),
          tiles_stage(a_fixture.outputs->path());
      for (const auto *stage : {&a_stage, &b_stage, &tiles_stage}) {
        dr::write(stage->path / "host.ll", "");
        dr::write(stage->path / "result", "");
      }
      auto a = a_fixture.admit(installation), b = b_fixture.admit(installation);
      if (!a || !b) throw std::runtime_error(a.error + b.error);
      auto a_instance = dr::SourcePatternInstance::issue(installation, a_bundle, *a.evidence,
          "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(3, 5));
      auto b_instance = dr::SourcePatternInstance::issue(installation, b_bundle, *b.evidence,
          "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(3, 5));
      auto tiles_instance = dr::SourcePatternInstance::issue(installation, tiles_bundle, *a.evidence,
          "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(5, 3));
      auto inputs = a_instance.compilerInputs(a_stage.path / "helper", *a.evidence);
      auto compiled = cg::compileExperimentalRegionToLLVM(*a.evidence, inputs,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      if (!compiled) throw std::runtime_error(compiled.error);
      auto b_inputs = b_instance.compilerInputs(b_stage.path / "helper", *b.evidence);
      auto b_compiled = cg::compileExperimentalRegionToLLVM(*b.evidence, b_inputs,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      auto tiles_inputs = tiles_instance.compilerInputs(tiles_stage.path / "helper", *a.evidence);
      auto tiles_compiled = cg::compileExperimentalRegionToLLVM(*a.evidence, tiles_inputs,
          cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None);
      if (!b_compiled || !tiles_compiled) throw std::runtime_error(b_compiled.error + tiles_compiled.error);
      a_instance.verifyCompilation(*compiled.compilation);
      b_instance.verifyCompilation(*b_compiled.compilation);
      tiles_instance.verifyCompilation(*tiles_compiled.compilation);
      check(true, "all three independent instance/compilation pairs satisfy positive typed controls");
      const auto refuse_publication = [&](const dr::Staging &stage, const fs::path &output,
          const cg::ExperimentalLLVMCompilation &compilation,
          const dr::SourcePatternInstance &instance, const char *label) {
        bool refused = false;
        std::string error;
        try { dr::compileSourcePatternAndPublish(installation, stage, output, compilation, instance); }
        catch (const std::exception &failure) { error = failure.what(); refused = true; }
        check(refused && error.find("source-pattern") != std::string::npos && !fs::exists(output) &&
                  read(stage.path / "host.ll").empty() && read(stage.path / "result").empty(),
              std::string("typed publisher refuses before native linkage: ") + label + ": " + error);
      };
      refuse_publication(b_stage, b_fixture.output, *compiled.compilation, b_instance,
                          "A compilation with B physical-source instance");
      refuse_publication(tiles_stage, tiles_output, *compiled.compilation, tiles_instance,
                          "A compilation with same-source different-tile instance");
      auto altered = *compiled.compilation;
      altered.llvm_ir += "\n; caller-substituted but well-formed emitted LLVM\n";
      refuse_publication(a_stage, a_fixture.output, altered, a_instance,
                          "same instance but changed emitted LLVM bytes");
      auto other_installation = installation;
      bool installation_refused = false;
      std::string installation_error;
      try {
        dr::compileSourcePatternAndPublish(other_installation, a_stage, a_fixture.output,
                                          *compiled.compilation, a_instance);
      } catch (const std::exception &failure) { installation_refused = true; installation_error = failure.what(); }
      check(installation_refused && installation_error.find("installation differs from its issuance owner") != std::string::npos &&
                !fs::exists(a_fixture.output) && read(a_stage.path / "host.ll").empty() && read(a_stage.path / "result").empty(),
            "typed publisher refuses a byte-identical but different Installation object before linkage");
      const auto wrong_output = a_fixture.outputs->path() / "unowned-output";
      bool output_refused = false;
      std::string output_error;
      try {
        dr::compileSourcePatternAndPublish(installation, a_stage, wrong_output,
                                          *compiled.compilation, a_instance);
      } catch (const std::exception &failure) { output_refused = true; output_error = failure.what(); }
      check(output_refused && output_error.find("output differs from its owned private bundle association") != std::string::npos &&
                !fs::exists(wrong_output) && read(a_stage.path / "host.ll").empty() && read(a_stage.path / "result").empty(),
            "typed publisher refuses a different output/bundle association before linkage");
      // Keep the sealed compilation intact but substitute the staged file
      // before the first snapshot. An unchanged() recheck alone cannot tell.
      const auto host_ir = a_stage.path / "host.ll";
      dr::write(host_ir, altered.llvm_ir);
      std::string staged_error;
      try { (void)a_stage.captureHostIR(compiled.compilation->llvm_ir); }
      catch (const std::exception &failure) { staged_error = failure.what(); }
      check(staged_error == "compiler artifact changed or differs from its compiled identity: " + host_ir.string() &&
                !fs::exists(a_fixture.output) && read(a_stage.path / "result").empty(),
            "first staged LLVM snapshot refuses different well-formed bytes");
      dr::compileSourcePatternAndPublish(installation, a_stage, a_fixture.output,
                                        *compiled.compilation, a_instance);
      check(fs::is_regular_file(a_fixture.output), "exact typed compilation/instance publishes its executable");
      // Change only the private directory in a copy of the executable.
      // DT_NEEDED still names the correct instance.
      auto redirected = dr::Artifact::capture(a_fixture.output);
      a_instance.verifyExecutable(redirected);
      const auto directory = a_bundle.path().string();
      const auto offset = redirected.bytes.find(directory);
      if (offset == std::string::npos) throw std::runtime_error("missing private directory in executable");
      redirected.bytes[offset + directory.size() - 1] = 'x';
      std::string runpath_error;
      try { a_instance.verifyExecutable(redirected); }
      catch (const std::exception &failure) { runpath_error = failure.what(); }
      check(runpath_error.starts_with("source-pattern executable RUNPATH differs"),
            "correct candidate SONAME cannot substitute for the pinned private directory");
      auto missing = dr::Artifact::capture(a_fixture.output);
      const auto needed = missing.bytes.find("libmatcore_runtime.so.0");
      if (needed == std::string::npos) throw std::runtime_error("missing Runtime SONAME in executable");
      missing.bytes[needed] = 'x';
      std::string runtime_error;
      try { a_instance.verifyExecutable(missing); }
      catch (const std::exception &failure) { runtime_error = failure.what(); }
      check(runtime_error == "source-pattern executable lacks its direct Runtime dependency",
            "candidate dependency cannot substitute for executable's direct Runtime dependency");
      support::ProcessRequestV1 request;
      request.argv = {a_fixture.output.string()};
      request.working_directory = a_fixture.outputs->path();
      request.environment = support::compiler_environment_sanitization_v1();
      const auto executed = support::run_process_v1(request);
      check(executed.launched && executed.exit_code == 0 && executed.stderr_text.empty(),
            "exact typed publication executes the original source's independent 1x1 expectation");
    }
    if (peel_n) {
      crossRealizationControls(installation, 3, 5);
      crossRealizationControls(installation, 5, 1);
    }
    for (const auto phase : {0, 1, 2}) {
      const auto source_label = "main-after-phase-" + std::to_string(phase);
      reject(installation, tiles(3, 5), source_label.c_str(), [&](auto &hooks, auto &fixture, MutationTrace &trace) {
        trace.kind = MutationTrace::Kind::CapturedInput;
        auto change = [&](const fs::path &) {
          dr::write(fixture.main, std::string(source) + "\n// stale closure\n");
          trace.changed_path = fixture.main; trace.completed = true;
        };
        if (phase == 0) hooks.after_issue = change;
        else if (phase == 1) hooks.after_object = change;
        else hooks.after_dso = change;
      });
      const auto header_label = "header-after-phase-" + std::to_string(phase);
      reject(installation, tiles(3, 5), header_label.c_str(), [&](auto &hooks, auto &fixture, MutationTrace &trace) {
        trace.kind = MutationTrace::Kind::CapturedInput;
        auto change = [&](const fs::path &) {
          dr::write(fixture.header, std::string(helper) + "\n// stale physical inclusion\n");
          trace.changed_path = fixture.header; trace.completed = true;
        };
        if (phase == 0) hooks.after_issue = change;
        else if (phase == 1) hooks.after_object = change;
        else hooks.after_dso = change;
      });
    }
    reject(installation, tiles(3, 5), "valid-other-tiles-llvm", [&](auto &hooks, auto &, MutationTrace &trace) {
      hooks.after_issue = [&](const fs::path &path) {
        dr::write(path / "gemm.ll", foreign.llvm);
        trace.changed_path = path / "gemm.ll"; trace.completed = true;
      };
    });
    reject(installation, tiles(3, 5), "valid-other-tiles-object", [&](auto &hooks, auto &, MutationTrace &trace) {
      hooks.after_object = [&](const fs::path &path) {
        dr::write(path / "gemm.o", foreign.object);
        trace.changed_path = path / "gemm.o"; trace.completed = true;
      };
    });
    const auto replace_dso = [&](const Donor &replacement, const char *label) {
      reject(installation, tiles(3, 5), label, [&](auto &hooks, auto &, MutationTrace &trace) {
        hooks.after_dso = [&](const fs::path &path) {
          bool found = false;
          for (const auto &entry : fs::directory_iterator(path))
            if (entry.path().extension() == ".so") {
              dr::write(entry.path(), replacement.dso);
              found = true; trace.changed_path = entry.path();
            }
          if (!found) throw std::runtime_error("DSO hook did not reach an issued candidate");
          trace.completed = true;
        };
      });
    };
    replace_dso(foreign, "valid-other-tiles-dso");
    replace_dso(stale, "valid-stale-source-dso");
    reject(installation, tiles(3, 5), "forged-issued-MLIR", [&](auto &hooks, auto &, MutationTrace &trace) {
      hooks.after_issue = [&](const fs::path &path) {
        dr::write(path / "gemm.ll.semantic.mlir", read(path / "gemm.ll.semantic.mlir") + "\n// submitted authority\n");
        trace.changed_path = path / "gemm.ll.semantic.mlir"; trace.completed = true;
      };
    });
    reject(installation, tiles(3, 5), "stale-manifest-prepopulation", [&](auto &hooks, auto &, MutationTrace &trace) {
      trace.kind = MutationTrace::Kind::PreexistingIssuedOutput;
      hooks.after_dso = [&](const fs::path &path) {
        dr::write(path / "source-pattern.manifest", stale.manifest);
        trace.changed_path = path / "source-pattern.manifest"; trace.completed = true;
      };
    });
    // A racing symlink must neither obtain authority nor become a recursive
    // cleanup target. All directories here are exact task-created temp roots.
    Fixture raced("directory-race");
    const auto foreign_directory = raced.outputs->path() / "foreign";
    fs::create_directory(foreign_directory);
    dr::write(foreign_directory / "sentinel", "caller bytes must survive\n");
    fs::path original_bundle;
    bool hook_ran = false, race_rejected = false;
    std::string race_error;
    {
      dr::SourcePatternBundle bundle(raced.output);
      original_bundle = bundle.path();
      auto admitted = raced.admit(installation);
      if (!admitted) throw std::runtime_error(admitted.error);
      dr::SourcePatternTestHooks hooks;
      hooks.after_issue = [&](const fs::path &path) {
        fs::rename(path, path.string() + ".moved");
        fs::create_directory_symlink(foreign_directory, path);
        hook_ran = true;
      };
      try {
        auto instance = dr::SourcePatternInstance::issueForTesting(installation, bundle, *admitted.evidence,
            "pipeline", cg::ClosedCpuPolicy::GeneratedStrict, cg::ClosedHostOptimization::None, tiles(3, 5), hooks);
        instance.unchanged();
      } catch (const std::exception &failure) { race_rejected = true; race_error = failure.what(); }
    }
    check(hook_ran && race_rejected && !fs::exists(raced.output) &&
              race_error.starts_with("source-pattern private bundle ownership/path changed:") &&
              race_error.ends_with(original_bundle.string()),
          "completed bundle path race reached its ownership-path refusal without publication: " + race_error);
    check(read(foreign_directory / "sentinel") == "caller bytes must survive\n" &&
              fs::exists(original_bundle.string() + ".moved"),
          "path substitution did not delete foreign or moved owned bytes");
    std::cout << (peel_n ? "Source pattern peel-N phase controls: " : "Source pattern phase controls: ")
              << checks << " checks; " << failures << " failures\n";
    return failures ? 1 : 0;
  } catch (const std::exception &failure) {
    std::cerr << "independent source-pattern setup failed: " << failure.what() << '\n';
    return 2;
  }
}
