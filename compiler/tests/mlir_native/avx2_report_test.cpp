// Noninstalled observer: actual issued control and unchanged source-private
// production DSO, separately linked test shell. No production probe or issuer
// hook, no substitute leaf, no GPR/ISA assumptions about the host executable.
#include "DriverSupport.h"
#include "SourcePattern.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include "../../lib/frontend/frontend.h"
#include "../../lib/platform/closed_cpu_isa_v1.h"
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace dr = matcore::mdslc::driver;
namespace cg = matcore::mdslc::codegen;
namespace fe = matcore::mdslc::frontend;
namespace pl = matcore::mdslc::platform;
namespace cpu = matcore::mdslc::cpu_candidate;
namespace fs = std::filesystem;
namespace {
void check(bool ok, const std::string &why) { if (!ok) throw std::runtime_error(why); }
int run(const fs::path &root, bool sanitized) {
  auto installation = dr::Installation::pinnedBuildTreeForTesting();
  const auto source = root/"tests/mlir_native/avx2_wide.mdsl";
  std::string error;
  auto scratch = dr::support::create_temp_directory_v1("mdslc-avx2-report", error);
  check(bool(scratch), error);
  const auto dir = scratch->path();
  fs::create_directory(dir/"tool-tmp");
  dr::SourcePatternBundle bundle(dir/"published");
  auto admitted = fe::admitExperimentalRegionHost(installation.options(source, {}), source.parent_path().string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, "avx2_pipeline");
  check(bool(admitted), admitted.error);
  const auto &e = *admitted.evidence;
  constexpr auto avx2 = cg::ClosedCpuPolicy::GeneratedStrictAvx2, scalar = cg::ClosedCpuPolicy::GeneratedStrict;
  constexpr auto none = cg::ClosedHostOptimization::None;
  auto instance = dr::SourcePatternInstance::issue(installation, bundle, e, "avx2_pipeline", avx2, none,
      {0,0,dr::SourcePatternRealizationV1::StrictAvx2,cg::ExperimentalCompilerPipeline::MlirNative});
  auto in = instance.compilerInputs(dir,e);
  auto &binding = *in.source_pattern_binding;
  const auto &native = *binding.nativeRegion();
  check(binding.matches(e,in,avx2,none,error),error);
  check(!binding.matches(e,in,scalar,none,error), "crossed scalar request was accepted");
  in.optimize_native_shims = true;
  check(!binding.matches(e,in,avx2,none,error), "unqualified shim profile was accepted");
  in.optimize_native_shims = false;
  in.symbol_artifacts = installation.symbolArtifacts();
  check(!binding.matches(e,in,avx2,none,error), "substituted stock DSO was accepted");
  check(!cg::emitExperimentalRegion(e,scalar,none,&native), "AVX2 outline entered a scalar shell");
  const auto baseline = cg::MlirNativeRegion::issue(e,none,sanitized,error);
  check(bool(baseline),error);
  check(!cg::emitExperimentalRegion(e,avx2,none,baseline.get()) && baseline->identity()!=native.identity() &&
        baseline->structuredRegion()==native.structuredRegion() && baseline->controlLLVM()==native.controlLLVM(),
        "candidate identity mixed with the original source-frontier graph");
  check(!cg::MlirNativeRegion::issue(e,none,sanitized,error,cpu::StrictGemmScheduleV1::ScalarMNK,{},avx2) &&
        !cg::MlirNativeRegion::issue(e,none,sanitized,error,cpu::StrictGemmScheduleV1::RowContiguousMKN,{5,3},avx2),
        "wrong AVX2 realization entered native issuer");
  auto shell = cg::emitExperimentalRegion(e,avx2,none,&native);
  check(bool(shell),shell.error);
  auto body = shell.emission->helper_cpp;
  const std::string marker = "return s->gemm(";
  auto pos = body.find(marker);
  check(pos!=body.npos && body.find(marker,pos+1)==body.npos, "ambiguous checked GEMM shim");
  // RAII observes after the original unmodified Session call at each real site.
  body.insert(pos,"avx_report::AfterGemm capture{*s}; ");
  body.insert(0,R"cpp(
#include <closed_host_v1.h>
#include <stdexcept>
namespace avx_report {
namespace ch = matcore::mdslc::runtime::closed_host_v1;
unsigned used = 0;
ch::CandidateReport reports[2];
struct AfterGemm {
  ch::Session &session;
  ~AfterGemm() { if (used<2) reports[used]=session.candidateReport(); ++used; }
};
void verify(bool available) {
  if (used!=(available?2U:1U)) throw std::runtime_error("wrong number of real AVX2 GEMM entries");
  for (unsigned i=0; i<used; ++i) {
    const auto &r=reports[i];
    if (r.requested!=ch::Candidate::generated_strict_avx2 || r.frontier!=6+i ||
        r.numeric!=ch::Numeric::strict_f32 || r.code!=(available?ch::Code::ok:ch::Code::candidate_unavailable) ||
        r.actual!=(available?ch::Implementation::generated_strict_avx2:ch::Implementation::none) ||
        r.invocation_attempted!=available || r.value_issued!=available || r.actual_threads!=(available?1U:0U))
      throw std::runtime_error("wrong real requested/actual leaf, frontier or issuance");
  }
}
}
)cpp");
  body += "\n#define AVX2_ENTRY " + shell.emission->helper_symbol +
      "\n#define AVX2_REPORT_CHECK avx_report::verify\n#include \"avx2_case.h\"\n";
  dr::write(dir/"shell.cpp",body);
  dr::write(dir/"control.ll",native.controlLLVM());
  dr::support::ProcessRequestV1 p;
  p.working_directory = dir;
  p.environment = dr::support::compiler_environment_sanitization_v1();
  p.environment.push_back({"TMPDIR",(dir/"tool-tmp").string()});
  for (auto name : {"LD_PRELOAD","LD_AUDIT","LD_LIBRARY_PATH","LIBRARY_PATH","COMPILER_PATH"})
    p.environment.push_back({name,std::nullopt});
  p.argv = {installation.clang.path.string(),"--no-default-config","--ld-path="+installation.linker.path.string(),
      "-std=c++20","-O0","-ffp-contract=off","-fno-fast-math","-frounding-math",
      "-I"+source.parent_path().string(),"-I"+(root/"lib/runtime").string(),"-I"+(root/"include").string(),
      "shell.cpp","control.ll","-Xlinker","--no-as-needed",instance.candidatePath().string(),installation.runtime.path.string(),
      "-Wl,-rpath,"+bundle.path().string(),"-Wl,-rpath,"+installation.runtime.path.parent_path().string(),
      "-pthread","-lm","-o","report"};
  if (installation.provider) p.argv.insert(p.argv.end(), {installation.provider->path.string(),
      "-Xlinker","-rpath","-Xlinker",installation.provider->path.parent_path().string()});
  for (const auto &a : installation.accelerators) p.argv.insert(p.argv.end(), {a.path.string(),
      "-Xlinker","-rpath","-Xlinker",a.path.parent_path().string()});
  if (sanitized) p.argv.push_back("-fsanitize=address,undefined");
  auto execute = [&] {
    const auto r=dr::support::run_process_v1(p);
    check(r.launched && r.exit_code==0,r.error+"\n"+r.stderr_text);
    std::cout<<r.stdout_text;
  };
  execute();
  const bool available=pl::closedCpuIsaSupportedV1(pl::StrictCpuIsaV1::AVX2,pl::discoverClosedCpuIsaFactsV1());
  p.argv = {(dir/"report").string(),available?"available":"unavailable"};
  instance.unchanged();
  execute();
  instance.unchanged();
  if (!available) std::cout<<"SKIP physical AVX2; actual unavailable report verified\n";
  return available ? 0 : 77;
}
} // namespace
int main(int argc,char **argv) {
  try {
    check(argc==2 || (argc==3 && std::string(argv[2])=="--sanitized"),"expected compiler directory [--sanitized]");
    return run(fs::canonical(argv[1]),argc==3);
  } catch (const std::exception &e) { std::cerr<<e.what()<<'\n'; return 1; }
}
