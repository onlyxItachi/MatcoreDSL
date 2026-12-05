#ifndef MATCORE_MDSLC_MLIR_CPU_GEMM_CANDIDATE_INTERNAL_H
#define MATCORE_MDSLC_MLIR_CPU_GEMM_CANDIDATE_INTERNAL_H

#include "llvm/ADT/StringRef.h"
#include <string>
namespace llvm { class Function; }
namespace matcore::mdslc::cpu_candidate::detail {
// Apply only to an already verified, disposable bufferized payload; each
// issuer independently checks the complete result against its own recipe.
inline constexpr llvm::StringLiteral rowContiguousTransform = R"mlir(
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %matmul = transform.structured.match ops{["linalg.matmul"]} in %root : (!transform.any_op) -> !transform.any_op
    %generic = transform.structured.generalize %matmul : (!transform.any_op) -> !transform.any_op
    %scheduled = transform.structured.interchange %generic iterator_interchange = [0, 2, 1] : (!transform.any_op) -> !transform.any_op
    transform.yield
  }
}
)mlir";

// Only after each closed issuer verifies its own exact module/body/intrinsics.
// Shared private descriptor mapping check; not module or execution authority.
bool preserveGemmOutputData(llvm::Function &leaf, llvm::Function &wrapper,
                            std::string &error);
}
#endif
