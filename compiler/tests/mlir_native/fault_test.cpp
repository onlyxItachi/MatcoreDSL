// Noninstalled harness. No original host, imported IR, DSO or shim is supplied
// to an execution issuer. The ordinary public executable is tested separately.
#include "DriverSupport.h"
#include "../../lib/frontend/frontend.h"
#include "../../lib/codegen/MlirNativeRegion.h"
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace dr = matcore::mdslc::driver;
namespace cg = matcore::mdslc::codegen;
namespace fe = matcore::mdslc::frontend;
namespace support = matcore::mdslc::support;
namespace fs = std::filesystem;
namespace {
void require(bool ok, const std::string &why) {
  if (!ok) throw std::runtime_error(why);
}
void insertBefore(std::string &s, const std::string &anchor, const std::string &test) {
  const auto pos = s.find(anchor);
  require(pos != s.npos && s.find(anchor, pos+anchor.size()) == s.npos,
          "missing/ambiguous test-only shell insertion point: " + anchor);
  s.insert(pos, test);
}
struct Counts { std::uint64_t total, lateRead; };
std::optional<Counts> run(const fs::path &root, const fs::path &testingArchive, bool sanitized,
    bool lateReadSource = false, bool forward = false) {
  auto install = dr::Installation::pinnedBuildTreeForTesting();
  auto sample = root / (lateReadSource ? "tests/mlir_native/forward.mdsl" : "examples/experimental/two_gemm.mdsl");
  auto options = install.options(sample, {});
  auto admitted = fe::admitExperimentalRegionHost(options, sample.parent_path().string(),
      {install.public_header.path.string(), install.storage_header.path.string()}, "pipeline");
  require(bool(admitted), admitted.error);
  std::string error;
  const auto opt = forward ? cg::ClosedHostOptimization::PublicationReadForwarding : cg::ClosedHostOptimization::None;
  auto selected = cg::MlirNativeRegion::issue(*admitted.evidence, opt, sanitized, error);
  require(bool(selected), error);
  auto shell = cg::emitExperimentalRegion(*admitted.evidence, cg::ClosedCpuPolicy::GeneratedStrict,
                                          opt, selected.get());
  require(bool(shell), shell.error);
  auto scratch = support::create_temp_directory_v1("mdslc-b1-fault-probe", error);
  require(bool(scratch), error);
  const auto dir = scratch->path();
  auto cpp = shell.emission->helper_cpp;
  // Observe entry into each real shim (even if Session would be sticky) and
  // arm only this test variant. No source, CFG, branch or issued math is edited.
  insertBefore(cpp, "void *__mdsl_native_read_v1(", R"(
void b1Arm(mch::Session&) noexcept;
void b1Record(mch::Session&) noexcept;
void b1Trace(char,std::uint64_t) noexcept;
)");
  for (const auto &[marker, kind] : {std::pair{"return s->read(", 'r'}, {"return s->gemm(", 'g'},
         {"return s->publish(", 'p'}, {"return s->observe(", 'o'}, {"(void)s->complete(f);", 'c'}})
    insertBefore(cpp, marker, std::string("b1Trace('") + kind + "', f); ");
  if (forward) insertBefore(cpp, "return s->readForwarded(", "b1Trace('f', f); ");
  const std::string constructor = "mch::Session session(mch::Options{mch::Candidate::generated_strict});";
  insertBefore(cpp, constructor, "/* test-only configuration follows construction */ ");
  cpp.insert(cpp.find(constructor)+constructor.size(), "\n  b1Arm(session);");
  insertBefore(cpp, "return static_cast<mch::Session&&>(session).takeResult(location);", "b1Record(session); ");
  cpp += "\n#define B1_TEST_ENTRY " + shell.emission->helper_symbol;
  cpp += forward ? "\n#define B1_TEST_FORWARD 1\n" : "\n#define B1_TEST_FORWARD 0\n";
  cpp += lateReadSource ? "#include \"forward_fault_probe.h\"\n" : "#include \"fault_probe.h\"\n";
  dr::write(dir / "shell.cpp", cpp);
  dr::write(dir / "control.ll", selected->controlLLVM());
  dr::write(dir / "leaf.ll", selected->leaf().llvm_ir);
  support::ProcessRequestV1 p;
  p.working_directory = dir;
  p.environment = support::compiler_environment_sanitization_v1();
  for (auto name : {"LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH", "LIBRARY_PATH", "COMPILER_PATH"})
    p.environment.push_back({name, std::nullopt});
  p.argv = {install.clang.path.string(), "--no-default-config", "--ld-path=" + install.linker.path.string(),
      "-std=c++20", "-O2", "-fno-fast-math", "-frounding-math", "-ffp-contract=off",
      "-DMDSLC_CLOSED_HOST_TESTING", "-I" + (root / "tests/mlir_native").string(),
      "-I" + (root / "lib/runtime").string(), "-I" + (root / "include").string(),
      "shell.cpp", "control.ll", "leaf.ll", testingArchive.string(), install.runtime.path.string(),
      "-Wl,-rpath," + install.runtime.path.parent_path().string(), "-pthread", "-lm", "-o", "fault-probe"};
  for (const auto &a : install.accelerators) p.argv.push_back(a.path.string());
  if (sanitized) p.argv.push_back("-fsanitize=address,undefined");
  auto checked = [&](const char *stage) {
    auto result = support::run_process_v1(p);
    std::cout << result.stdout_text;
    require(result.launched && result.exit_code == 0, std::string(stage) + ": " +
            result.error + "\n" + result.stderr_text);
    return result.stdout_text;
  };
  checked("compile/link real control plus test adapter");
  p.argv = {(dir / "fault-probe").string()};
  const auto text = checked("fault execution");
  if (!lateReadSource) return std::nullopt;
  std::istringstream read(text);
  Counts counts{};
  std::string tag, extra;
  require(bool(read >> tag >> counts.total >> counts.lateRead) && tag == "observed_allocations" &&
          !(read >> extra), "missing actual allocation counts: " + text);
  return counts;
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3 || (argc == 4 && std::string(argv[3]) == "--sanitized"),
            "usage: fault_test <compiler dir> <candidate TESTING archive> [--sanitized]");
    const auto root = fs::canonical(argv[1]), archive = fs::canonical(argv[2]);
    run(root, archive, argc == 4);
    const auto ordinary = run(root, archive, argc == 4, true, false).value();
    const auto forwarded = run(root, archive, argc == 4, true, true).value();
    require(ordinary.lateRead > 0 && forwarded.lateRead == 0 &&
            ordinary.total == forwarded.total + ordinary.lateRead,
            "measured allocation reduction did not equal the original late snapshot cost");
    std::cout << "Original snapshot attempts " << ordinary.lateRead << " -> 0; all measured prefixes preserved\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "MLIR-native fault test: " << e.what() << '\n';
    return 1;
  }
}
