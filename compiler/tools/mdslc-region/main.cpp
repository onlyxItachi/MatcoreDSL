#include "region_driver_paths.h"
#include "DriverSupport.h"
#include "SourcePattern.h"
#include "program_main.h"
#include <iostream>

namespace {
using namespace matcore::mdslc::driver;
struct Invocation {
  fs::path source, output;
  std::string region;
  codegen::ClosedCpuPolicy policy = codegen::ClosedCpuPolicy::Automatic;
  codegen::ClosedHostOptimization optimization = codegen::ClosedHostOptimization::None;
  std::vector<std::string> host_options;
  bool compile_only = false;
  bool shared_region = false;
  bool optimization_seen = false;
  bool pipeline_seen = false;
  bool mlir_native = false;
  bool native_shims_seen = false;
  bool optimize_native_shims = false;
  codegen::TensorLifetime lifetime = codegen::TensorLifetime::Standard;
  codegen::MappedSumOrder mapped_sum_order = codegen::MappedSumOrder::Default;
  unsigned candidate_count = 0;
  std::optional<OutputTileRequest> output_tiles;
};
Invocation parse(int argc, char **argv) {
  Invocation args;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    auto value = [&] {
      if (++i >= argc || std::string(argv[i]).empty()) reject("missing value for " + argument);
      return std::string(argv[i]);
    };
    if (argument == "-o") { if (!args.output.empty()) reject("duplicate -o"); args.output = value(); }
    else if (argument == "--region") { if (!args.region.empty()) reject("duplicate --region"); args.region = value(); }
    else if (argument == "-c") args.compile_only = true;
    else if (argument == "--retire-temporaries" || argument == "--borrow-inputs") {
      const auto choice = argument == "--retire-temporaries" ? codegen::TensorLifetime::Retire
                                                            : codegen::TensorLifetime::Borrow;
      if (args.lifetime == choice) reject("duplicate " + std::string(argument));
      if (args.lifetime != codegen::TensorLifetime::Standard)
        reject("--borrow-inputs does not combine with --retire-temporaries");
      args.lifetime = choice;
    }
    else if (argument == "--mapped-sum-input-order") {
      if (args.mapped_sum_order != codegen::MappedSumOrder::Default)
        reject("duplicate --mapped-sum-input-order");
      args.mapped_sum_order = codegen::MappedSumOrder::Input;
    }
    else if (argument == "--shared-region") {
      if (args.shared_region) reject("duplicate --shared-region");
      args.shared_region = true;
    }
    else if (argument == "--pipeline") {
      if (args.pipeline_seen) reject("duplicate --pipeline");
      args.pipeline_seen = true;
      const auto pipeline = value();
      if (pipeline != "hybrid" && pipeline != "mlir-native")
        reject("unknown compiler pipeline; expected hybrid or mlir-native");
      args.mlir_native = pipeline == "mlir-native";
    }
    else if (argument == "--native-shims") {
      if (args.native_shims_seen) reject("duplicate --native-shims");
      args.native_shims_seen = true;
      const auto profile = value();
      if (profile != "baseline" && profile != "optimized")
        reject("unknown native shim profile; expected baseline or optimized");
      args.optimize_native_shims = profile == "optimized";
    }
    else if (argument == "--candidate") {
      ++args.candidate_count;
      args.policy = parseCandidatePolicy(value());
    } else if (argument == "--gemm-output-tiles" || argument == "--gemm-output-tiles-peel-n") {
      const auto realization = argument == "--gemm-output-tiles" ?
          SourcePatternRealizationV1::OutputTiledMKN : SourcePatternRealizationV1::OutputTiledPeelNMKN;
      if (args.output_tiles) {
        if (args.output_tiles->realization == realization) reject("duplicate " + argument);
        reject("--gemm-output-tiles and --gemm-output-tiles-peel-n are mutually exclusive");
      }
      args.output_tiles = parseOutputTileRequest(value(), realization);
    } else if (argument == "--optimization") {
      if (args.optimization_seen) reject("duplicate --optimization");
      args.optimization_seen = true;
      args.optimization = parseOptimization(value());
    } else if (argument == "--") {
      for (++i; i < argc; ++i) {
        const std::string option = argv[i];
        if (option.starts_with("-fsanitize")) reject("sanitizer profile belongs to this compiler installation");
        args.host_options.push_back(option);
      }
    } else if (!argument.starts_with('-') && args.source.empty()) args.source = argument;
    else reject("unknown or unsupported argument: " + argument);
  }
  if (args.source.empty() || args.output.empty() || args.region.empty())
    reject(std::string("usage: mdslc-region source.mdsl --region qualified_name [-c | --shared-region] "
           "[--pipeline hybrid|mlir-native] [--native-shims baseline|optimized] [--candidate ") +
           candidatePolicyUsage() + "] [--optimization " + optimizationUsage() +
           "] [--mapped-sum-input-order] [--gemm-output-tiles M,N | --gemm-output-tiles-peel-n M,N] "
           "-o NEW_OUTPUT [-- bounded C++ include/macro options]");
  const bool baselineMath = args.mlir_native && args.candidate_count == 1 &&
      args.policy == codegen::ClosedCpuPolicy::GeneratedStrict && !args.compile_only &&
      !args.output_tiles && !args.optimize_native_shims;
  if (args.mapped_sum_order == codegen::MappedSumOrder::Input &&
      (!baselineMath || !codegen::fusesTensorMap(args.optimization)))
    reject("--mapped-sum-input-order requires --optimization fuse-map-sum or fuse-map-chain "
           "with baseline MLIR-native generated-strict, no tiles and no -c");
  const bool tensorOpt = codegen::isGeneralTensorOptimization(args.optimization);
  if (args.lifetime == codegen::TensorLifetime::Borrow &&
      (!baselineMath || args.mapped_sum_order != codegen::MappedSumOrder::Default ||
       (args.optimization != codegen::ClosedHostOptimization::None &&
        args.optimization != codegen::ClosedHostOptimization::FuseMapSum)))
    reject("--borrow-inputs requires baseline MLIR-native generated-strict with none or fuse-map-sum");
  if (args.lifetime == codegen::TensorLifetime::Retire && (!baselineMath ||
      (!tensorOpt && args.optimization != codegen::ClosedHostOptimization::None)))
    reject("--retire-temporaries requires baseline MLIR-native generated-strict general tensor math");
  const bool sourceMathOpt = codegen::isSourceMathOptimization(args.optimization);
  if (sourceMathOpt && !baselineMath)
    reject(std::string(codegen::closedHostOptimizationName(args.optimization)) +
           " requires --pipeline mlir-native --candidate generated-strict with baseline shims, no tiles and no -c");
  if (args.shared_region && (!args.mlir_native || args.compile_only || args.output_tiles ||
      args.policy!=codegen::ClosedCpuPolicy::GeneratedStrict || args.optimize_native_shims ||
      (args.optimization!=codegen::ClosedHostOptimization::None && !sourceMathOpt)))
    reject("--shared-region requires the baseline MLIR-native generated-strict profile without -c");
  if (args.native_shims_seen && !args.mlir_native)
    reject("--native-shims requires --pipeline mlir-native");
  if (args.mlir_native) {
    if (args.candidate_count != 1)
      reject("--pipeline mlir-native requires exactly one --candidate generated-strict or generated-strict-avx2");
    const bool avx2 = args.policy == codegen::ClosedCpuPolicy::GeneratedStrictAvx2;
    if (avx2 && args.optimize_native_shims) reject("MLIR-native forced AVX2 requires baseline shims");
    if (!args.output_tiles)
      args.output_tiles = OutputTileRequest{0, 0, avx2 ? SourcePatternRealizationV1::StrictAvx2 :
          args.optimization == codegen::ClosedHostOptimization::StrictFusedPair ?
              SourcePatternRealizationV1::StrictFusedPair : SourcePatternRealizationV1::ScalarMNK};
    validateSourcePatternInvocation(args.policy, args.optimization, args.compile_only, args.output_tiles->realization,
        codegen::ExperimentalCompilerPipeline::MlirNative);
    args.output_tiles->pipeline = codegen::ExperimentalCompilerPipeline::MlirNative;
  }
  else if (args.output_tiles) {
    const std::string option = args.output_tiles->realization == SourcePatternRealizationV1::OutputTiledMKN ?
        "--gemm-output-tiles" : "--gemm-output-tiles-peel-n";
    if (args.candidate_count != 1) reject(option + " requires exactly one --candidate generated-strict");
    validateSourcePatternInvocation(args.policy, args.optimization, args.compile_only,
        args.output_tiles->realization);
  } else if (args.candidate_count > 1) {
    reject("duplicate --candidate; select one candidate per invocation");
  }
  return args;
}

int run(int argc, char **argv) {
  if (argc == 2 && std::string(argv[1]) == "--help") {
    std::cout
        << "MDSLC experimental C++ regions (<matcore/region.h>)\n"
        << "usage: mdslc-region SOURCE --region QUALIFIED_NAME -o NEW_OUTPUT [options]\n"
        << "       mdslc-region --program --help   (multi-source hybrid)\n\n"
        << "  --pipeline hybrid|mlir-native  (default hybrid)\n"
        << "  --candidate " << candidatePolicyUsage() << "  (default automatic in hybrid)\n"
        << "  --optimization " << optimizationUsage() << "  (default none)\n"
        << "  --mapped-sum-input-order  (fused sums over non-final axes; "
           "requires fuse-map-sum or fuse-map-chain)\n"
        << "  --borrow-inputs  (general MLIR-native; checked reads ending before any write)\n"
        << "  --retire-temporaries  (general tensor MLIR-native; release dead private handles)\n"
        << "  --native-shims baseline|optimized  (MLIR-native only)\n"
        << "  --gemm-output-tiles M,N | --gemm-output-tiles-peel-n M,N  (eligible GEMMs only)\n"
        << "  -c  (hybrid object without source tiling) | --shared-region  (MLIR-native library)\n"
        << "  --  bounded C++ include/macro options\n\n"
        << "General tensor math requires Linux x86-64, the scalar stock schedule and\n"
        << "  --pipeline mlir-native --candidate generated-strict\n"
        << "For a shared producer use --shared-region -o libNAME.so (baseline shims).\n"
        << "Use a fresh output path; retain any .mdslc-private directory beside it.\n"
        << "Installed stock schedule: " << REGION_STOCK_GEMM_SCHEDULE << ". Listed choices are\n"
        << "subject to source, build and hardware checks. See --version for the build profile.\n";
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--version") {
#if defined(__aarch64__)
    std::cout << "MDSLC experimental regions: native Linux AArch64 strict-only candidates, Clang/MLIR 21.1.8, "
#else
    std::cout << "MDSLC experimental regions: native Linux x86-64, Clang/MLIR 21.1.8, "
#endif
              << (REGION_SANITIZED ? "ASan+UBSan" : "uninstrumented") << "; API/ABI not frozen\n";
    return 0;
  }
  auto args = parse(argc, argv);
  const auto cwd = fs::current_path();
  // Preserve OS traversal: symlink/../file is not equivalent to lexical ../
  // cancellation. Admission already records each traversed path identity.
  args.source = fs::absolute(args.source);
  args.output = fs::absolute(args.output);
  validateNewOutput(args.output);
  std::optional<SourcePatternBundle> bundle;
  if (args.output_tiles) bundle.emplace(args.output); // Before host directory capture.
  Staging staging(args.output.parent_path()); // Before any host directory capture.
  write(staging.path / "host.ll", ""); write(staging.path / "result", "");
  const Installation installation;
  auto options = installation.options(args.source, args.host_options);
  options.region_library = args.shared_region;
  auto admitted = frontend::admitExperimentalRegionHost(options, cwd.string(),
      {installation.public_header.path.string(), installation.storage_header.path.string()}, args.region);
  if (!admitted) reject(admitted.error);
  std::optional<SourcePatternInstance> source_pattern;
  if (args.output_tiles)
    source_pattern.emplace(SourcePatternInstance::issue(installation, *bundle,
        *admitted.evidence, args.region, args.policy, args.optimization,
        *args.output_tiles, args.lifetime, args.mapped_sum_order));
  auto compiler_inputs = source_pattern ? source_pattern->compilerInputs(staging.path / "helper", *admitted.evidence)
                                       : installation.compilerInputs(staging.path / "helper");
  compiler_inputs.optimize_native_shims = args.optimize_native_shims;
  compiler_inputs.tensor_lifetime = args.lifetime;
  auto compilation = codegen::compileExperimentalRegionToLLVM(*admitted.evidence,
      compiler_inputs, args.policy, args.optimization);
  if (!compilation) {
    // Only the single-source driver can offer this alternative. Do not
    // change the selected pipeline or imply the source is already eligible.
    if (!args.mlir_native && compilation.error.starts_with("hybrid execution "))
      reject(compilation.error + "\nFor general tensor math see mdslc-region --help "
             "(--pipeline mlir-native --candidate generated-strict on a matching scalar installation).");
    reject(compilation.error);
  }
  auto unchanged = [&] {
    std::string error;
    if (!compilation.compilation->inputsUnchanged(error)) reject(error);
  };
  if (args.shared_region)
    source_pattern->publishLibrary(staging, *compilation.compilation);
  else if (source_pattern)
    compileSourcePatternAndPublish(installation, staging, args.output,
        *compilation.compilation, *source_pattern);
  else
    compileAndPublish(installation, staging, args.output, args.compile_only,
        compilation.compilation->llvm_ir, unchanged);
  if (bundle) bundle->retain();
  return 0;
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc > 1 && std::string(argv[1]) == "--program") return runProgram(argc, argv);
    return run(argc, argv);
  }
  catch (const std::exception &error) { std::cerr << "mdslc-region: " << error.what() << '\n'; return 1; }
}
