#ifndef MATCORE_MDSLC_MLIR_CLOSED_REGION_H
#define MATCORE_MDSLC_MLIR_CLOSED_REGION_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "../ir/ClosedRegionProgram.h"

namespace matcore::mdslc::closed_region {

struct Result {
  mlir::OwningOpRef<mlir::ModuleOp> module;
  std::string error;
  explicit operator bool() const { return static_cast<bool>(module); }
};

// Read denotes immutable contents at the ordered resource frontier, not a
// live pointer view. All resources MAY alias. A global resource-state token
// conservatively orders publications and subsequent reads; it is not storage
// identity, noalias evidence, an allocation strategy or a transaction.
// Reads/publications request a bounded dense row-major f32 resource view; the
// adapter's layout/capacity compatibility is required, never proved here.
// Every GEMM retains an ordered check even when its result is dead. Each
// result rounds to f32; within-GEMM reassociation never authorizes cross-GEMM
// reassociation. Publication/observation remain ordered, potentially fallible
// effects, with partial mutation and no rollback explicitly possible.
void registerDialects(mlir::MLIRContext &context);
Result buildModule(const Program &program, mlir::MLIRContext &context);
bool verifyModule(mlir::ModuleOp module, std::string &error);
// Exact untransformed admission seam only. This authenticates nothing by
// itself: callers must obtain `program` from sealed/re-admitted source.
bool verifyModuleMatchesProgram(const Program &program, mlir::ModuleOp module,
                                std::string &error);
std::string printModule(mlir::ModuleOp module);

} // namespace matcore::mdslc::closed_region
#endif
