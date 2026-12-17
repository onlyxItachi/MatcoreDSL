#ifndef MATCORE_MDSLC_MLIR_STRICT_REDUCTION_CARRY_H
#define MATCORE_MDSLC_MLIR_STRICT_REDUCTION_CARRY_H

#include "llvm/ADT/ArrayRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include <string>

namespace matcore::mdslc::cpu_candidate {

// Internal, compiler-owned SCF after Linalg-to-loops and lower-affine. Each
// input maps physical axes to output IVs followed by the one reduction IV.
// Empty rhs denotes a sum. The caller owns source/ABI binding, checked shapes
// and a fresh, disjoint destination unobserved until return. Inputs may alias.
// On failure discard the derivation; this is not an IR import boundary.
bool carryStrictReduction(mlir::func::FuncOp fn, llvm::ArrayRef<unsigned> lhs,
                          llvm::ArrayRef<unsigned> rhs, std::string &error);
bool verifyCarriedReduction(mlir::func::FuncOp fn, llvm::ArrayRef<unsigned> lhs,
                            llvm::ArrayRef<unsigned> rhs, std::string &error);

} // namespace matcore::mdslc::cpu_candidate
#endif
