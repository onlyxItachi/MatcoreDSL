#ifndef MATCORE_MDSLC_IR_CLOSED_REGION_PROGRAM_CHECKS_H
#define MATCORE_MDSLC_IR_CLOSED_REGION_PROGRAM_CHECKS_H

#include "ClosedRegionProgram.h"

// Private, shared predicates for the semantic verifier and representations
// consuming it. No target layout, MLIR dimension sentinel or execution proof.
namespace matcore::mdslc::closed_region::detail {
bool fail(std::string &error, const std::string &message);
bool digest(const std::string &value);
bool filesValid(const std::vector<SourceFile> &files, const std::string &main_path,
                const std::string &main_digest);
bool siteValid(const SourceSite &site, const std::vector<SourceFile> &files);
bool verifyIterationOperands(const ValueType &seed, const ValueType &invariant, std::string &error);
bool verifyIterationBody(const Iteration &iteration, const std::vector<SourceFile> &files,
                         std::string &error);
bool extentProduct(const TensorShape &shape, std::string &error);
bool selectResultType(const ValueType &lhs, const ValueType &rhs, const ValueType &onTrue,
                      const ValueType &onFalse, ValueType &result, std::string &error);
bool arithmeticResultType(const Operation &op, const ValueType &lhs,
                          const ValueType *rhs, ValueType &result, std::string &error);
bool productType(bool vector, MatrixOrientation orientation, const ValueType &matrix,
                 const ValueType &rhs, ValueType &result, std::string &error);
} // namespace matcore::mdslc::closed_region::detail
#endif
