#include "ClosedRegionProgram.h"
#include <initializer_list>

namespace cr = matcore::mdslc::closed_region;
int main() {
  // A sealed Program is issued by the frontend. This synthetic model tests
  // only verifier/link independence and owns no source or execution authority.
  cr::Program p;
  p.source_identity = "independent-test";
  p.source_sha256 = p.header_sha256 = std::string(64, 'a');
  p.compiler_identity = "test";
  p.source_files = {{1, p.source_identity, p.source_sha256, 20}};
  cr::Region region;
  region.name = "test";
  region.site = {0, 20, 1, 1, 1};
  region.resources = {{1, "A", 0}, {2, "x", 1, cr::ValueType::tensor(cr::ElementType::F32, 1)}};
  const auto read = [&](cr::Id id, std::initializer_list<std::uint64_t> sizes) {
    cr::Operation op;
    op.site = region.site;
    op.result = op.resource = id;
    for (auto dim : sizes) op.read_extents.push_back({cr::Dimension::Kind::Literal, dim, 0});
    return op;
  };
  cr::Operation gemv;
  gemv.site = region.site;
  gemv.kind = cr::Operation::Kind::Gemv;
  gemv.result = 3;
  gemv.lhs = 1;
  gemv.rhs = 2;
  region.body = {read(1, {2, 3}), read(2, {3}), gemv};
  p.regions.push_back(region);
  std::string error;
  if (!cr::verifyProgram(p, error)) return 1;
  p.regions[0].body.back().orientation = cr::MatrixOrientation::Transpose;
  if (cr::verifyProgram(p, error) || error.empty()) return 2;
  p.regions[0].body.back().orientation = cr::MatrixOrientation::Normal;
  auto &late = p.regions[0].body.emplace_back(read(2, {0}));
  late.result = 4;
  late.read_extents[0] = {cr::Dimension::Kind::ValueAxis, 0, 3, 0};
  if (!cr::verifyProgram(p, error)) return 3;
  for (auto kind : {cr::Dimension::Kind::ValueRows, cr::Dimension::Kind::ValueColumns}) {
    late.read_extents[0].kind = kind;
    if (cr::verifyProgram(p, error) || error.empty()) return 4;
  }
  return 0;
}
