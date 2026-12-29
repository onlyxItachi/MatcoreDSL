#include "ExperimentalRegionEmitter.h"
#include "MlirNativeRegion.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/SHA256.h"

#include <algorithm>
#include <map>
#include <sstream>

namespace matcore::mdslc::codegen {
namespace {
std::string literal(const std::string &bytes) {
  std::string result = "\"";
  for (const unsigned char byte : bytes) {
    if (byte >= 32 && byte <= 126 && byte != '\\' && byte != '"') {
      result += static_cast<char>(byte);
    } else {
      result += '\\';
      result += static_cast<char>('0' + (byte >> 6));
      result += static_cast<char>('0' + ((byte >> 3) & 7));
      result += static_cast<char>('0' + (byte & 7));
    }
  }
  return result + "\"";
}
const char *candidate(ClosedCpuPolicy policy) {
  switch (policy) {
  case ClosedCpuPolicy::Automatic: return "automatic";
  case ClosedCpuPolicy::NativeStrict: return "native_strict";
  case ClosedCpuPolicy::GeneratedStrict: return "generated_strict";
  case ClosedCpuPolicy::GeneratedReassociate: return "generated_reassociate";
  case ClosedCpuPolicy::GeneratedStrictAvx: return "generated_strict_avx";
  case ClosedCpuPolicy::GeneratedStrictAvx2: return "generated_strict_avx2";
  case ClosedCpuPolicy::GeneratedStrictAvx512f: return "generated_strict_avx512f";
  case ClosedCpuPolicy::GeneratedNvvm: return "generated_nvvm";
  case ClosedCpuPolicy::GeneratedRocdl: return "generated_rocdl";
  case ClosedCpuPolicy::ExistingNative: return "existing_native";
  case ClosedCpuPolicy::OpenBLAS: return "authenticated_openblas";
  }
  return nullptr;
}
} // namespace

ExperimentalRegionEmissionResult emitExperimentalRegion(
    const frontend::AuthenticatedClosedRegionEvidence &evidence,
    ClosedCpuPolicy policy, ClosedHostOptimization optimization,
    const MlirNativeRegion *native, MappedSumOrder order) {
  ExperimentalRegionEmissionResult result;
  if (!evidence.hasHostContext() || !evidence.entryBinding() || !candidate(policy)) {
    result.error = "experimental implementation requires a sealed named entry and known candidate policy";
    return result;
  }
  if (!evidence.entryBinding()->iteration_steps.empty() &&
      (!native || policy != ClosedCpuPolicy::GeneratedStrict ||
       (optimization != ClosedHostOptimization::None && !isIterationSchedule(optimization) &&
        optimization != ClosedHostOptimization::CarryReductions))) {
    result.error = "iterate requires --pipeline mlir-native --candidate generated-strict; "
                   "use --optimization none for all supported steps";
    return result;
  }
  if (!native && order != MappedSumOrder::Default) {
    result.error = "mapped sum traversal requires a source-issued MLIR-native region";
    return result;
  }
  if (native && !native->matches(evidence, optimization, result.error, policy, order)) {
    return result;
  }
  if (optimization == ClosedHostOptimization::CarryReductions &&
      (!native || native->carriedReductions().empty() || policy != ClosedCpuPolicy::GeneratedStrict)) {
    result.error = "carry-reductions requires source-issued MLIR-native generated-strict math";
    return result;
  }
  if (isGeneralTensorOptimization(optimization) &&
      (!native || !native->generalLeaf() || policy != ClosedCpuPolicy::GeneratedStrict)) {
    result.error = std::string(closedHostOptimizationName(optimization)) +
                   " requires source-issued MLIR-native generated-strict general tensor math";
    return result;
  }
  if (optimization == ClosedHostOptimization::StrictFusedPair) {
    if (policy != ClosedCpuPolicy::GeneratedStrict &&
        policy != ClosedCpuPolicy::GeneratedNvvm && policy != ClosedCpuPolicy::GeneratedRocdl) {
      result.error = "strict-fused-pair requires explicit --candidate generated-strict, generated-nvvm or generated-rocdl; automatic and other candidates are incompatible";
      return result;
    }
#if !defined(__linux__) || !defined(__x86_64__)
    result.error = "strict-fused-pair is available only on the checked Linux x64 generated routes";
    return result;
#endif
  }
  // This replays the complete original host/semantic witness. No caller-provided
  // mutable graph, source range, symbol binding or certificate is accepted.
  auto derived = deriveClosedHostPlan(evidence, optimization,
                                      native ? native->tensorLifetime() : TensorLifetime::Standard);
  if (!derived) { result.error = derived.error; return result; }
  auto closed = native ? collectClosedHostFrontiers(evidence, *derived.plan)
                       : emitClosedHostV1(evidence, *derived.plan);
  if (!closed) {
    result.error = closed.error;
    return result;
  }
  const auto &binding = *evidence.entryBinding();
  const auto &region = evidence.program().regions.front();
  if (binding.mangled_name.empty() || binding.signature_sha256.size() != 64 ||
      binding.parameters.size() != region.resources.size() + region.shape_parameters.size() + region.scalar_parameters.size()) {
    result.error = "sealed named entry is missing its complete ABI/parameter binding";
    return result;
  }
  using Kind = frontend::ClosedRegionParameterBinding::Kind;
  const auto matrix = closed_region::ValueType::tensor(closed_region::ElementType::F32, 2);
  std::map<std::uint64_t, Kind> kinds;
  for (const auto &resource : region.resources) {
    if (resource.parameter_index >= binding.parameters.size() ||
        binding.parameters[resource.parameter_index].type != resource.type ||
        resource.type.shape.extents.size() > closed_region::maxDenseRank ||
        resource.type != closed_region::ValueType::tensor(closed_region::ElementType::F32,
                                                         resource.type.shape.extents.size())) {
      result.error = "sealed ABI resource rank/type differs from verified semantic bindings";
      return result;
    }
    const auto kind = binding.parameters[resource.parameter_index].kind;
    if (!((kind == Kind::Storage && resource.type == matrix) ||
          (kind == Kind::TensorView && native))) {
      result.error = "sealed C++ storage class is not qualified for the semantic tensor type";
      return result;
    }
    kinds.emplace(resource.parameter_index, kind);
  }
  for (const auto &scalar : region.scalar_parameters) {
    if (scalar.parameter_index >= binding.parameters.size() ||
        binding.parameters[scalar.parameter_index].type != scalar.type ||
        scalar.type != closed_region::ValueType::scalar(closed_region::ElementType::F32)) {
      result.error = "sealed ABI scalar type differs from verified semantic bindings";
      return result;
    }
    kinds.emplace(scalar.parameter_index, Kind::Scalar);
  }
  for (const auto &shape : region.shape_parameters)
    kinds.emplace(shape.parameter_index, Kind::Shape);
  for (std::size_t index = 0; index < binding.parameters.size(); ++index) {
    if (!kinds.contains(index) || kinds.at(index) != binding.parameters[index].kind) {
      result.error = "sealed ABI parameters differ from the verified semantic bindings";
      return result;
    }
  }

  ExperimentalRegionEmission emission;
  emission.contract = std::move(*closed.emission);
  emission.host_symbol = binding.mangled_name;
  const auto identity = emission.contract.semantic_sha256 + ":" +
                        binding.signature_sha256 + ":" + candidate(policy) + ":" +
                        closedHostOptimizationName(optimization) + ":" +
                        emission.contract.plan_sha256 + (native ? ":mlir-native:" + native->identity() : "");
  emission.helper_symbol = "__matcore_region_" + llvm::toHex(
      llvm::SHA256::hash(llvm::arrayRefFromStringRef(identity)), true);
  // Helper removal names are copied from sealed frontend bindings, never
  // discovered by a pattern match in arbitrary LLVM IR.
  for (const auto &helper : binding.value_helpers)
    emission.retired_value_helpers.push_back(helper.mangled_name);
  for (const auto &step : binding.iteration_steps)
    emission.retired_value_helpers.push_back(step.mangled_name);

  std::ostringstream cpp;
  cpp << "#include <matcore/region.h>\n"
      << (native ? native->shellDeclarations() : emission.contract.implementation)
      // C linkage supplies only the deterministic internal symbol. Both sides
      // use the exact checked C++ return ABI; this is not a public C interface.
      << "#pragma clang diagnostic ignored \"-Wreturn-type-c-linkage\"\n"
      << "extern \"C\" ::matcore::mdsl::Result " << emission.helper_symbol << '(';
  for (std::size_t index = 0; index < binding.parameters.size(); ++index) {
    if (index) cpp << ", ";
    const auto &param = binding.parameters[index];
    switch (param.kind) {
    case Kind::Storage: cpp << "::matcore::mdsl::Storage"; break;
    case Kind::Shape: cpp << "::matcore::mdsl::Shape"; break;
    case Kind::Scalar: cpp << "float"; break;
    case Kind::TensorView:
      cpp << "::matcore::mdsl::tensor_view<float," << param.type.shape.extents.size() << '>';
      break;
    }
    cpp << " arg_" << index;
  }
  cpp << ") noexcept {\n"
      << "  namespace mch = ::matcore::mdslc::runtime::closed_host_v1;\n"
      << "  mch::Session session(mch::Options{mch::Candidate::" << candidate(policy) << "});\n";
  if (native) {
    cpp << native->shellInvocation();
  } else {
    cpp << "  const auto status = ::matcore::mdslc::generated_closed_host_v1::"
        << emission.contract.symbol << "(session";
    for (std::size_t index = 0; index < binding.parameters.size(); ++index) {
      const auto arg = "arg_" + std::to_string(index);
      cpp << ", ";
      if (binding.parameters[index].kind == Kind::Shape) {
        cpp << arg;
      } else if (binding.parameters[index].kind == Kind::Storage) {
        cpp << "mch::ResourceView{" << arg << ".data, " << arg << ".rows, "
            << arg << ".columns, " << arg << ".capacity_elements, " << arg << ".access}";
      } else {
        result.error = "hybrid execution cannot emit a typed scalar or tensor-view parameter";
        return result;
      }
    }
    cpp << ");\n";
  }
  cpp << "  ::matcore::mdsl::SourceLocation location{};\n"
      << "  switch (status.failed_frontier) {\n";
  const auto source_path = literal(evidence.program().source_identity);
  for (const auto &frontier : emission.contract.frontiers) {
    const auto &site = frontier.helper_calls.empty() ? frontier.source
                                                    : frontier.helper_calls.front();
    const auto file = literal(evidence.program().source_files.at(site.file_id - 1).path);
    cpp << "  case " << frontier.id << ": location = {" << file << ", "
        << site.line << ", " << site.column << "}; break;\n";
  }
  cpp << "  case " << emission.contract.completion_frontier << ": location = {"
      << source_path << ", " << binding.completion.line << ", "
      << binding.completion.column << "}; break;\n"
      << "  default: break;\n  }\n"
      << "  return static_cast<mch::Session&&>(session).takeResult(location);\n}\n";
  emission.helper_cpp = cpp.str();
  result.emission = std::move(emission);
  return result;
}
} // namespace matcore::mdslc::codegen
