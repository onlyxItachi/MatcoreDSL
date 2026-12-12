#pragma once
#include "../ir/ClosedRegionProgram.h"
#include "../mlir/MatcoreCpuGemmCandidate.h"
#include "../runtime/StrictTensorSpec.h"
#include <map>

namespace matcore::mdslc::codegen::tensor {
namespace cr = closed_region;
namespace abi = runtime::closed_host_v1;
using Recipes = std::map<std::uint64_t, std::vector<std::uint64_t>>;

inline std::string name(std::uint64_t spec) { return "__mdsl_tensor_body_" + std::to_string(spec); }
inline std::string checked(std::uint64_t spec) { return "__mdsl_native_checked_tensor_" + std::to_string(spec); }
inline std::string bridge(std::uint64_t spec) { return "__mdsl_native_tensor_" + std::to_string(spec); }

bool operation(cr::Operation::Kind);
bool required(const cr::Region &, const cr::RegionValueTypes &);
std::uint64_t signature(const cr::Operation &, const cr::RegionValueTypes &);
bool seed(mlir::ModuleOp, const Recipes &, std::string &);
std::string shim(std::uint64_t spec);
cpu_candidate::GemmArtifactV1 lower(mlir::ModuleOp, const Recipes &, bool sanitized);
} // namespace matcore::mdslc::codegen::tensor
