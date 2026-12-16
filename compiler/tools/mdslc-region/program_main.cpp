#include "program_main.h"
#include "DriverSupport.h"
#include "ExperimentalProgramCompiler.h"
#include <iostream>

namespace matcore::mdslc::driver {
namespace {
struct ProgramInvocation {
  struct Source { fs::path path; std::string region; };
  std::vector<Source> sources;
  fs::path output;
  codegen::ClosedCpuPolicy policy = codegen::ClosedCpuPolicy::Automatic;
  codegen::ClosedHostOptimization optimization = codegen::ClosedHostOptimization::None;
  std::vector<std::string> host_options;
  bool compile_only = false;
  bool optimization_seen = false;
  bool candidate_seen = false;
};
ProgramInvocation parseProgram(int argc, char **argv) {
  ProgramInvocation result;
  for (int i = 2; i < argc; ++i) {
    const std::string argument = argv[i];
    auto next = [&] {
      if (++i >= argc || std::string(argv[i]).empty()) reject("missing value for " + argument);
      return std::string(argv[i]);
    };
    if (argument == "--host") result.sources.push_back({fs::absolute(next()), ""});
    else if (argument == "--region") {
      auto source = fs::absolute(next());
      result.sources.push_back({source, next()});
    } else if (argument == "-o") {
      if (!result.output.empty()) reject("duplicate -o");
      result.output = fs::absolute(next());
    } else if (argument == "-c") result.compile_only = true;
    else if (argument == "--candidate") {
      if (result.candidate_seen) reject("duplicate --candidate; select one candidate per invocation");
      result.candidate_seen = true;
      result.policy = parseCandidatePolicy(next());
    }
    else if (argument == "--gemm-output-tiles" || argument == "--gemm-output-tiles-peel-n")
      reject(argument + " is unavailable for --program; use a single-source executable invocation");
    else if (argument == "--optimization") {
      if (result.optimization_seen) reject("duplicate --optimization");
      result.optimization_seen = true;
      result.optimization = parseOptimization(next());
      if (codegen::isGeneralTensorOptimization(result.optimization))
        reject(std::string(codegen::closedHostOptimizationName(result.optimization)) +
               " is unavailable for --program; use one MLIR-native source");
    }
    else if (argument == "--") {
      for (++i; i < argc; ++i) {
        const std::string option = argv[i];
        if (option.starts_with("-fsanitize")) reject("sanitizer profile belongs to this compiler installation");
        result.host_options.push_back(option);
      }
    } else reject("unknown or unsupported program argument: " + argument);
  }
  if (result.sources.size() < 2 || result.sources.size() > 8 || result.output.empty())
    reject(std::string("usage: mdslc-region --program --host SOURCE --region SOURCE NAME "
      "[--host SOURCE | --region SOURCE NAME ...] [-c] [--candidate ") +
      candidatePolicyUsage() + "] [--optimization none|publication-read-forwarding|strict-fused-pair] -o NEW_OUTPUT [-- bounded C++ include/macro options]; 2..8 TUs");
  return result;
}
} // namespace

int runProgram(int argc, char **argv) {
  if (argc == 3 && std::string(argv[2]) == "--help") {
    std::cout
        << "usage: mdslc-region --program --host SOURCE --region SOURCE NAME "
           "[--host SOURCE | --region SOURCE NAME ...] -o NEW_OUTPUT\n"
        << "  [-c] [--candidate " << candidatePolicyUsage() << "]\n"
        << "  [--optimization none|publication-read-forwarding|strict-fused-pair]\n"
        << "  [-- bounded C++ include/macro options]\n"
        << "Hybrid only; 2..8 translation units. For general tensor math, issue a\n"
        << "single --shared-region and link ordinary host objects (see mdslc-region --help).\n";
    return 0;
  }
  auto args = parseProgram(argc, argv);
  validateNewOutput(args.output);
  Staging staging(args.output.parent_path());
  write(staging.path / "host.ll", ""); write(staging.path / "result", "");
  const Installation installation;
  std::vector<codegen::ExperimentalProgramSource> sources;
  for (const auto &source : args.sources)
    sources.push_back({installation.options(source.path, args.host_options), source.region});
  auto compilation = codegen::compileExperimentalProgramToLLVM(sources, fs::current_path().string(),
      installation.compilerInputs(staging.path / "helper"), args.policy, args.optimization);
  if (!compilation) reject(compilation.error);
  auto unchanged = [&] {
    std::string error;
    if (!compilation.compilation->inputsUnchanged(error)) reject(error);
  };
  compileAndPublish(installation, staging, args.output, args.compile_only,
      compilation.compilation->llvm_ir, unchanged);
  std::cout << "PUBLISHED authenticated multi-source program\n";
  return 0;
}
} // namespace matcore::mdslc::driver
