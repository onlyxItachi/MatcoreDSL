#include "ClosedRegionProgram.h"
#include <initializer_list>

namespace cr = matcore::mdslc::closed_region;

static bool checkWholeState(cr::Program p) {
  using K = cr::Operation::Kind;
  using D = cr::Dimension::Kind;
  using Domain = cr::Iteration::Domain;
  auto &r = p.regions.front();
  r.shape_parameters = {{1, "s", 2}, {2, "m", 3}, {3, "n", 4}, {4, "count", 5}};
  r.scalar_parameters = {{20, "scalar", 6}};
  auto &matrix = r.body[0], &seed = r.body[1], &loop = r.body[2];
  matrix.result = 10; seed.result = 11;
  loop.kind = K::Iterate; loop.site = {15, 1, 2, 4, 1};
  loop.lhs = 11; loop.rhs = 10; loop.result = 12;
  auto &s = loop.iteration.emplace();
  s.domain = Domain::WholeState;
  s.site = {1, 10, 1, 2, 1}; s.yield_site = {9, 1, 1, 10, 1};
  auto &op = s.body.emplace_back();
  op.kind = K::Contract; op.site = {3, 2, 1, 4, 1}; op.result = s.yield = 3;
  std::string error;
  cr::VerifiedProgramTypes types;
  const auto verify = [&](bool expected) {
    if (cr::verifyProgram(p, error, &types) != expected) return false;
    if (!expected) // The reads themselves must not be responsible.
      return types.regions.empty() && error.starts_with(p.source_identity + ":2:4:");
    return types.regions.size() == 1 && types.regions[0].size() == 4 &&
           types.regions[0].at(12) == types.regions[0].at(11);
  };
  // The selected state edge, contracted matrix axis and replacement axis
  // must all agree. Test each known pair with the third extent unknown;
  // zero is known, and three unknowns refer to independent parameters.
  const auto dim = [](int size, cr::Id parameter) -> cr::Dimension {
    if (size < 0) return {D::ShapeParameter, 0, parameter};
    return {D::Literal, static_cast<unsigned>(size)};
  };
  const auto agree = [](int i, int j) { return i < 0 || j < 0 || i == j; };
  for (unsigned rank = 1; rank <= cr::maxDenseRank; ++rank) {
    r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    seed.read_extents.resize(rank);
    for (bool left : {false, true}) {
      for (unsigned axis = 0; axis < rank; ++axis)
        seed.read_extents[axis] = {D::Literal, axis + 4};
      const auto edge = left ? 0 : rank - 1;
      op.lhs = left ? 2 : 1; op.rhs = left ? 1 : 2;
      for (unsigned k : {0u, 1u}) {
        op.axis = left ? k : edge; op.axis2 = left ? edge : k;
        for (int x : {-1, 0, 2, 3})
          for (int a : {-1, 0, 2, 3})
            for (int b : {-1, 0, 2, 3}) {
              seed.read_extents[edge] = dim(x, 1);
              matrix.read_extents = {dim(a, 2), dim(b, 3)};
              if (!verify(agree(x, a) && agree(a, b) && agree(b, x))) return false;
            }
      }
    }
  }

  // Square, equal state and matrix: wrong axes and roles would otherwise
  // pass ordinary contraction type inference. Even zero checks its body.
  r.resources[1].type = r.resources[0].type;
  seed.read_extents = matrix.read_extents = {{D::Literal, 3}, {D::Literal, 3}};
  op.lhs = 2; op.rhs = 1; op.axis = 1; op.axis2 = 0;
  if (!verify(true)) return false;
  for (unsigned rank : {1u, 3u}) {
    r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    matrix.read_extents.assign(rank, {D::Literal, 3});
    op.axis = 0; // valid contracted axis, but not a matrix
    if (!verify(false)) return false;
  }
  r.resources[0].type = r.resources[1].type;
  matrix.read_extents = seed.read_extents;
  op.axis = 1;
  const auto reject = [&](auto change) {
    auto bad = p;
    auto &outer = bad.regions[0].body[2];
    auto &body = *outer.iteration;
    change(outer, body, body.body.front());
    return !cr::verifyProgram(bad, error, &types) && !error.empty() && types.regions.empty();
  };
  const auto badStep = [&](auto change) {
    return reject([&](auto &, auto &, auto &step) { change(step); });
  };
  for (auto edge : {&cr::Operation::lhs, &cr::Operation::rhs})
    if (!reject([&](auto &outer, auto &, auto &) { outer.*edge = 20; })) return false;
  for (auto kind : {K::ScalarAdd, K::Gemm, K::ElementwiseBinary, K::Publish, K::Iterate})
    if (!badStep([&](auto &step) { step.kind = kind; })) return false;
  for (std::uint64_t axis : {2ULL, 1ULL << 32, ~0ULL})
    if (!badStep([&](auto &step) { step.axis = axis; })) return false;
  if (!badStep([](auto &step) { step.axis2 = 1; }) ||
      !badStep([](auto &step) { step.lhs = 1; step.rhs = 2; step.axis = 0; }) ||
      !badStep([](auto &step) { step.lhs = 1; }) ||
      !badStep([](auto &step) { step.rhs = 2; }) ||
      !badStep([](auto &step) { step.rhs = 11; }) ||
      !badStep([](auto &step) { step.resource = 2; }) ||
      !badStep([](auto &step) { step.numerical_profile = cr::NumericalProfile::ReassociateF32; }) ||
      !reject([](auto &, auto &body, auto &) { body.domain = Domain::Pointwise; }) ||
      !reject([](auto &, auto &body, auto &) { body.domain = static_cast<Domain>(99); }) ||
      !reject([](auto &, auto &body, auto &) { body.yield = 1; }) ||
      !reject([](auto &, auto &body, auto &step) {
        auto next = step;
        next.rhs = 3; next.result = body.yield = 4;
        body.body.push_back(next);
      })) return false;
  s.count = {D::ShapeParameter, 0, 4};
  loop.rhs = loop.lhs; // distinct step roles may share an immutable input
  if (!verify(true)) return false;
  op.kind = K::ScalarMul; op.axis = 0;
  s.domain = Domain::Pointwise;
  if (!verify(true)) return false;
  s.domain = static_cast<Domain>(99); // cannot fall through to pointwise
  return verify(false);
}

static bool checkIteration(cr::Program p) {
  using K = cr::Operation::Kind;
  using D = cr::Dimension::Kind;
  auto &r = p.regions.front();
  r.resources = {{1, "input", 0}, {2, "out", 1, cr::ValueType::tensor(cr::ElementType::F32, 0)}};
  r.shape_parameters = {{1, "count", 2}};
  r.scalar_parameters = {{11, "seed", 3}, {12, "invariant", 4}};
  cr::Operation tensor, loop, mul, add, publish;
  tensor.site = loop.site = publish.site = r.site;
  tensor.resource = 1; tensor.result = 13;
  tensor.read_extents.resize(2);
  loop.kind = K::Iterate;
  loop.lhs = 11; loop.rhs = 12; loop.result = 14;
  auto &step = loop.iteration.emplace();
  step.site = {1, 10, 1, 2, 1};
  step.yield_site = {9, 1, 1, 10, 1};
  mul.kind = K::ScalarMul;
  mul.site = {2, 1, 1, 3, 1};
  mul.lhs = mul.rhs = 1; mul.result = 3;
  add.kind = K::ScalarAdd;
  add.site = {6, 1, 1, 7, 1};
  add.lhs = 3; add.rhs = 2; add.result = 4;
  step.body = {mul, add}; step.yield = 4;
  publish.kind = K::PublishScalar; publish.resource = 2; publish.lhs = 14;
  r.body = {tensor, loop, publish};
  std::string error;
  cr::VerifiedProgramTypes types;
  const auto valid = [&] {
    return cr::verifyProgram(p, error, &types) && types.regions.size() == 1 &&
           types.regions[0].size() == 4 && types.regions[0].at(14) == cr::ValueType::scalar(cr::ElementType::F32);
  };
  const auto reject = [&](auto mutate) {
    auto bad = p;
    auto &ops = bad.regions[0].body;
    mutate(ops);
    return !cr::verifyProgram(bad, error, &types) && !error.empty() && types.regions.empty();
  };
  const auto rejectStep = [&](auto mutate) {
    return reject([&](auto &ops) { mutate(*ops[1].iteration); });
  };
  if (!valid()) return false; // zero count, still verify both operands and entire body
  for (unsigned rank = 1; rank <= cr::maxDenseRank; ++rank) {
    auto lifted = p;
    auto &region = lifted.regions.front();
    auto &ops = region.body;
    region.resources.front().type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    ops[0].read_extents.assign(rank, {D::Literal, 2});
    ops[0].read_extents[0] = {D::ShapeParameter, 0, 1};
    if (rank > 1) ops[0].read_extents.back() = {D::Literal, 0};
    ops[1].lhs = 13;
    ops[2].kind = K::Publish;
    ops[2].resource = 1;
    if (!cr::verifyProgram(lifted, error, &types) ||
        types.regions[0].at(14) != types.regions[0].at(13) ||
        types.regions[0].at(14).shape.extents.size() != rank) return false;
    ops[1].rhs = 13; // one immutable value in two distinct roles
    if (!cr::verifyProgram(lifted, error, &types) ||
        types.regions[0].at(14) != types.regions[0].at(13)) return false;

    // A distinct field can refine a dynamic axis at runtime but must not
    // refine the static result. The opposite binding must keep its own type.
    if (rank > 1) ops[0].read_extents.back() = {D::Literal, 2};
    auto field = ops[0];
    field.result = 15;
    field.read_extents.front() = {D::Literal, 3};
    ops.pop_back(); // unused zero-trip result still requires all checks
    ops.insert(ops.begin() + 1, field);
    for (bool reverse : {false, true}) {
      ops[2].lhs = reverse ? 15 : 13;
      ops[2].rhs = reverse ? 13 : 15;
      if (!cr::verifyProgram(lifted, error, &types) || types.regions[0].size() != 5 ||
          types.regions[0].at(14) != types.regions[0].at(ops[2].lhs) ||
          types.regions[0].at(14) == types.regions[0].at(ops[2].rhs)) return false;
    }
    // Equal element counts (in particular two empty domains) cannot
    // establish axis equality. Try every axis, including the known zero.
    if (rank > 1) ops[1].read_extents.back() = {D::Literal, 0};
    ops[0].read_extents = ops[1].read_extents;
    if (!cr::verifyProgram(lifted, error, &types)) return false;
    for (unsigned axis = 0; axis < rank; ++axis) {
      ++ops[1].read_extents[axis].literal;
      if (cr::verifyProgram(lifted, error, &types) || error.empty() || !types.regions.empty())
        return false;
      --ops[1].read_extents[axis].literal;
    }
  }
  // Isolate the iterate check: both reads must independently type-check.
  const auto badField = [&](std::initializer_list<cr::Dimension> extents) {
    auto pair = p;
    auto &region = pair.regions.front();
    region.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, extents.size());
    auto &ops = region.body;
    ops = {tensor, tensor, loop};
    ops[0].read_extents = {{D::Literal, 2}, {D::Literal, 3}};
    ops[1].resource = 2; ops[1].result = 15; ops[1].read_extents = extents;
    ops[2].lhs = ops[2].rhs = 13;
    if (!cr::verifyProgram(pair, error, &types)) return false;
    ops[2].rhs = 15;
    return !cr::verifyProgram(pair, error, &types) && !error.empty() && types.regions.empty();
  };
  if (!badField({{D::Literal, 6}}) ||
      !badField({{D::Literal, 3}, {D::Literal, 2}}) ||
      !badField({{D::ShapeParameter, 0, 1}, {D::Literal, 1}})) return false;
  for (auto count : {cr::Dimension{D::Literal, 0x8000000000000000ULL},
                     cr::Dimension{D::Literal, 2, 1}, cr::Dimension{D::Literal, 1, 0, 1},
                     cr::Dimension{D::ShapeParameter, 0, 2}, cr::Dimension{D::ShapeParameter, 1, 1},
                     cr::Dimension{D::ValueAxis, 0, 13}, cr::Dimension{D::ValueRows, 0, 13},
                     cr::Dimension{D::ValueColumns, 0, 13}})
    if (!rejectStep([&](auto &s) { s.count = count; })) return false;
  for (auto edge : {&cr::Operation::lhs, &cr::Operation::rhs}) {
    for (cr::Id id : {0, 13, 14, 99}) // absent, tensor, self, undefined
      if (!reject([&](auto &ops) { ops[1].*edge = id; })) return false;
    for (cr::Id id : {0, 3, 4, 11, 12}) // no outer lookup, self-use or forward reference
      if (!rejectStep([&](auto &s) { s.body.front().*edge = id; })) return false;
  }
  for (auto kind : {K::ReadScalar, K::PublishScalar, K::Observe, K::ShapeIf, K::Iterate,
                    K::Gemm, K::Sqrt, K::Exp, K::ElementwiseBinary})
    if (!rejectStep([&](auto &s) { s.body.front().kind = kind; })) return false;
  for (auto tag : {cr::ElementwiseKind::Add, cr::ElementwiseKind::Mul,
                   static_cast<cr::ElementwiseKind>(99)}) {
    if (!rejectStep([&](auto &s) {
          s.body.front().kind = K::ElementwiseBinary;
          s.body.front().elementwise = tag;
        })) return false;
  }
  for (cr::Id id : {0, 1, 2, 3, 5, 11})
    if (!rejectStep([&](auto &s) { s.yield = id; })) return false;
  if (!reject([](auto &ops) { ops[1].iteration.reset(); }) ||
      !reject([](auto &ops) { ops[0].iteration = ops[1].iteration; }) ||
      !reject([](auto &ops) { ops[1].result = 11; }) ||
      !reject([](auto &ops) { ops[2].lhs = 4; }) || // locals cannot escape
      !reject([](auto &ops) {
        cr::Operation branch;
        branch.kind = K::ShapeIf; branch.site = ops[1].site;
        branch.then_body = {ops[1]};
        ops = {branch};
      }) ||
      !rejectStep([](auto &s) { s.body.clear(); }) ||
      !rejectStep([](auto &s) { s.site.length = 0; }) ||
      !rejectStep([](auto &s) { s.yield_site.offset = 12; }) ||
      !rejectStep([](auto &s) { s.body.front().site.offset = 0; }) ||
      !rejectStep([](auto &s) { s.body.front().result = s.body.back().lhs = 5; }) ||
      !rejectStep([](auto &s) { s.body.back().lhs = 1; }) || // dead multiply
      !rejectStep([](auto &s) { s.body.front().lhs = s.body.front().rhs = 2; }))
    return false;
  for (bool outer : {true, false}) {
    const auto extra = [&](auto mutate) {
      return reject([&](auto &ops) { mutate(outer ? ops[1] : ops[1].iteration->body.front()); });
    };
    if (!extra([](auto &op) { op.helper_calls.push_back(op.site); }) ||
        !extra([](auto &op) { op.numerical_profile = cr::NumericalProfile::ReassociateF32; }) ||
        !extra([](auto &op) { op.resource = 2; }) ||
        !extra([](auto &op) { op.read_extents.emplace_back(); }) ||
        !extra([](auto &op) { op.else_body.emplace_back(); }) ||
        !extra([](auto &op) { op.axis2 = 1; }) ||
        !extra([](auto &op) { op.on_false = 1; }) ||
        !extra([](auto &op) { op.condition_lhs.literal = 1; }) ||
        !extra([](auto &op) { op.orientation = cr::MatrixOrientation::Transpose; }) ||
        !extra([](auto &op) { op.elementwise = cr::ElementwiseKind::Mul; })) return false;
  }
  auto &s = *r.body[1].iteration;
  s.count = {D::Literal, 0x7fffffffffffffffULL};
  s.body = {mul}; s.yield = 3; // unused invariant is allowed
  if (!valid()) return false;
  s.count = {D::ShapeParameter, 0, 1};
  for (unsigned i = 1; i <= 8; ++i) {
    auto next = add;
    next.lhs = s.yield; next.result = ++s.yield;
    s.body.push_back(next);
    if (i < 8 && !valid()) return false;
  }
  if (cr::verifyProgram(p, error, &types) || !types.regions.empty()) return false;
  loop.iteration->count = {D::ShapeParameter, 0, 1};
  r.body = {loop};
  loop.lhs = 14; loop.result = 15;
  r.body.push_back(loop); // repeated definition, new scope; final result dead
  return cr::verifyProgram(p, error, &types) && types.regions[0].size() == 4;
}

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
  if (!checkIteration(p)) return 63;
  if (!checkWholeState(p)) return 64;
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
  auto &r = p.regions[0];
  r.body.resize(2);
  r.resources.push_back({3, "out", 2, cr::ValueType::tensor(cr::ElementType::F32, 0)});
  r.scalar_parameters.push_back({7, "alpha", 3});
  r.shape_parameters.push_back({1, "unused_extent", 4});
  cr::Operation dot = gemv;
  dot.kind = cr::Operation::Kind::Dot;
  dot.lhs = dot.rhs = 2;
  auto mul = dot;
  mul.kind = cr::Operation::Kind::ScalarMul;
  mul.lhs = 3; mul.rhs = 7; mul.result = 4;
  auto add = mul;
  add.kind = cr::Operation::Kind::ScalarAdd;
  add.lhs = 4; add.result = 5;
  cr::Operation pub;
  pub.kind = cr::Operation::Kind::PublishScalar;
  pub.site = r.site; pub.resource = 3; pub.lhs = 5;
  r.body.insert(r.body.end(), {dot, mul, add, pub});
  if (!cr::verifyProgram(p, error)) return 5;
  const auto rejected = [&](auto mutate) {
    auto bad = p;
    mutate(bad.regions[0]);
    return !cr::verifyProgram(bad, error) && !error.empty();
  };
  if (!rejected([](auto &r) { r.scalar_parameters[0].id = r.body[0].result; }) ||
      !rejected([](auto &r) { r.resources[0].parameter_index = 5; }) ||
      !rejected([](auto &r) { r.shape_parameters[0].parameter_index = 5; }) ||
      !rejected([](auto &r) { r.scalar_parameters[0].parameter_index = 5; }) ||
      !rejected([](auto &r) { r.scalar_parameters[0].parameter_index = r.resources[0].parameter_index; }) ||
      !rejected([](auto &r) { r.scalar_parameters[0].type = r.resources.back().type; }) ||
      !rejected([](auto &r) { r.body[2].lhs = 7; }) || !rejected([](auto &r) { r.body[3].lhs = 2; }) ||
      !rejected([](auto &r) { r.body[4].numerical_profile = cr::NumericalProfile::ReassociateF32; }) ||
      !rejected([](auto &r) { r.body[5].kind = cr::Operation::Kind::Publish; }) ||
      !rejected([](auto &r) { r.body[5].resource = 2; }) ||
      !rejected([](auto &r) { r.body[0].read_extents[0] = {cr::Dimension::Kind::ValueAxis, 0, 7, 0}; }) ||
      !rejected([](auto &r) { r.body[0].resource = 3; r.body[0].read_extents.clear(); }))
    return 6;
  // Existing r has scalar parameter 7, matrix 1, vector 2, rank-zero output 3.
  r.body.resize(2);
  auto map = mul;
  map.kind = cr::Operation::Kind::ElementwiseBinary;
  map.elementwise = cr::ElementwiseKind::Mul;
  map.lhs = 2; map.rhs = 7;
  auto sum = add;
  sum.kind = cr::Operation::Kind::Sum; sum.rhs = 0;
  r.body.insert(r.body.end(), {map,sum,pub});
  if (!cr::verifyProgram(p,error)) return 8;
  if (!rejected([](auto &r) { r.body[2].lhs = 7; r.body[2].rhs = 2; }) ||
      !rejected([](auto &r) { r.body[2].rhs = 1; }) ||
      !rejected([](auto &r) { r.body[2].elementwise = static_cast<cr::ElementwiseKind>(42); }) ||
      !rejected([](auto &r) { r.body[0].elementwise = cr::ElementwiseKind::Mul; }) ||
      !rejected([](auto &r) { r.body[3].elementwise = cr::ElementwiseKind::Mul; }) ||
      !rejected([](auto &r) { r.body[3].rhs = 7; }) ||
      !rejected([](auto &r) { r.body[3].lhs = 7; }) ||
      !rejected([](auto &r) { r.body[3].numerical_profile = cr::NumericalProfile::ReassociateF32; }))
    return 9;
  const auto t3 = cr::ValueType::tensor(cr::ElementType::F32,3);
  r.resources[0].type = r.resources[1].type = t3;
  map.elementwise = cr::ElementwiseKind::Add; map.lhs = 1; map.rhs = 2;
  r.body = {read(1,{2,3,4}),read(2,{2,3,4}),map,sum,pub};
  cr::VerifiedProgramTypes facts;
  if (!cr::verifyProgram(p,error,&facts) || facts.regions.size()!=1) return 10;
  const auto &types = facts.regions.front();
  cr::TensorShape expected{{2,3,4}};
  if (types.at(4).shape != expected || types.at(5) != cr::ValueType::scalar(cr::ElementType::F32) ||
      types.at(7) != r.scalar_parameters[0].type) return 11;
  if (!rejected([&](auto &r){ r.body[1]=read(2,{4,2,3}); }) ||
      !rejected([&](auto &r){ r.body[0]=read(1,{0,2,3}); r.body[1]=read(2,{2,0,3}); }) ||
      !rejected([](auto &r){ r.body[2].lhs=7; r.body[2].rhs=1; }) ||
      !rejected([](auto &r){ r.body.resize(3); r.body[2].kind=cr::Operation::Kind::Dot; }) ||
      !rejected([](auto &r){ r.body[1].read_extents[0]={cr::Dimension::Kind::ValueAxis,0,1,3}; })) return 12;
  r.body[0].read_extents[1]={cr::Dimension::Kind::ShapeParameter,0,1};
  r.body[1].read_extents[2]={cr::Dimension::Kind::ValueAxis,0,1,2};
  if (!cr::verifyProgram(p,error,&facts) || facts.regions.front().at(4).shape.extents[1]) return 13;
  auto invalid=p;
  invalid.regions.push_back(r); // Even when the first region verified, never leak partial facts.
  if (cr::verifyProgram(invalid,error,&facts) || !facts.regions.empty()) return 14;
  r.body = {read(1,{1,0x7fffffffffffffffULL,0x7fffffffffffffffULL})};
  if (cr::verifyProgram(p,error)) return 15; // Entirely static, nonempty overflow.
  r.body[0].read_extents[0]={cr::Dimension::Kind::ShapeParameter,0,1};
  if (!cr::verifyProgram(p,error,&facts) || facts.regions[0].at(1).shape.extents[0]) return 16;
  r.body[0].read_extents[2].literal=0x8000000000000000ULL;
  if (cr::verifyProgram(p,error)) return 17; // Dynamic/zero never masks an illegal axis.
  r.resources[0].type=r.resources[1].type=cr::ValueType::tensor(cr::ElementType::F32,2);
  auto bias=map;
  bias.elementwise=cr::ElementwiseKind::Add; bias.result=3; bias.lhs=1; bias.rhs=7;
  map.elementwise=cr::ElementwiseKind::Mul; map.lhs=3; map.rhs=2;
  r.body={read(1,{2,3}),read(2,{2,3}),bias,map,sum,pub};
  if (!cr::verifyProgram(p,error,&facts) ||
      facts.regions[0].at(4).shape!=cr::TensorShape{{2,3}} ||
      facts.regions[0].at(5)!=cr::ValueType::scalar(cr::ElementType::F32)) return 18;
  if (!rejected([&](auto &r){r.body[1]=read(2,{3,2});}) ||
      !rejected([&](auto &r){r.body[0]=read(1,{3,0}); r.body[1]=read(2,{0,3});}) ||
      !rejected([&](auto &r){
        r.resources[1].type=cr::ValueType::tensor(cr::ElementType::F32,1);
        r.body[1]=read(2,{6}); // Same element count does not authorize reshaping.
      }) ||
      !rejected([](auto &r){r.body[2].lhs=7;r.body[2].rhs=1;}) ||
      !rejected([](auto &r){r.body[4].numerical_profile=cr::NumericalProfile::ReassociateF32;}))
    return 19;
  // The lifting law is independent of the rank and the particular map kind.
  // No later consumer should be responsible for rejecting a malformed map.
  map.lhs=1;
  for (unsigned rank=1; rank<=cr::maxDenseRank; ++rank) {
    r.resources[0].type=r.resources[1].type=cr::ValueType::tensor(cr::ElementType::F32,rank);
    auto a=read(1,{2,3,4,5,6,7,8,9}), b=read(2,{2,3,4,5,6,7,8,9});
    a.read_extents.resize(rank);
    b.read_extents.resize(rank);
    for (auto kind : {cr::ElementwiseKind::Add,cr::ElementwiseKind::Mul,
                      cr::ElementwiseKind::Sub,cr::ElementwiseKind::Div}) {
      map.elementwise=kind;
      for (cr::Id rhs : {2u,7u}) {
        map.rhs=rhs;
        r.body={a,b,map,sum,pub};
        if (!cr::verifyProgram(p,error,&facts) ||
            facts.regions[0].at(4)!=facts.regions[0].at(1) ||
            facts.regions[0].at(5)!=cr::ValueType::scalar(cr::ElementType::F32)) return 20;
        r.body.resize(3);
        if (!rejected([](auto &r){ r.body[2].numerical_profile=cr::NumericalProfile::ReassociateF32; }))
          return 21;
        if (rhs==2 && !rejected([](auto &r){ r.body[1].read_extents.back().literal=1; })) return 22;
        if ((rank!=1 || rhs!=2) && !rejected([](auto &r){
              r.body[2].kind=cr::Operation::Kind::Dot;
              r.body[2].elementwise=cr::ElementwiseKind::Add;
            })) return 23;
      }
    }
  }
  // Resource 3 is a one-element external tensor, not a scalar SSA value.
  // Two snapshots remain usable simultaneously across a publication.
  auto first = read(3, {});
  first.kind = cr::Operation::Kind::ReadScalar;
  auto second = first;
  second.result = 6;
  auto overwrite = pub;
  overwrite.lhs = 7;
  auto combine = add;
  combine.lhs = first.result;
  combine.rhs = second.result;
  r.body = {first, overwrite, second, combine, pub};
  const auto scalar = cr::ValueType::scalar(cr::ElementType::F32);
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(3) != scalar ||
      facts.regions[0].at(6) != scalar || facts.regions[0].at(3) == r.resources[2].type)
    return 24;
  r.body = {first}; // No consumer can mask an invalid read.
  if (!cr::verifyProgram(p, error) ||
      !rejected([](auto &r) { r.body[0].kind = cr::Operation::Kind::Read; }) ||
      !rejected([](auto &r) { r.body[0].resource = 1; }) ||
      !rejected([](auto &r) { r.body[0].resource = 0; }) ||
      !rejected([](auto &r) { r.body[0].read_extents.emplace_back(); }) ||
      !rejected([](auto &r) { r.body[0].result = 7; }) ||
      !rejected([](auto &r) { r.body[0].result = 0; }) ||
      !rejected([](auto &r) { r.body[0].lhs = 7; }) ||
      !rejected([](auto &r) { r.body[0].rhs = 7; }) ||
      !rejected([](auto &r) { r.body[0].helper_calls.push_back(r.site); }) ||
      !rejected([](auto &r) { r.body[0].numerical_profile = cr::NumericalProfile::ReassociateF32; }))
    return 25;
  using K = cr::Operation::Kind;
  auto reduce = sum;
  reduce.kind = K::ReduceAxis;
  reduce.lhs = 1;
  for (unsigned rank = 2; rank <= cr::maxDenseRank; ++rank) {
    r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    auto a = read(1, {2,3,4,5,6,7,8,9});
    a.read_extents.resize(rank);
    for (unsigned axis = 0; axis < rank; ++axis) {
      reduce.axis = axis;
      for (auto kind : {K::MaxAxis, K::ReduceAxis}) {
        r.body = {a, reduce};
        r.body.back().kind = kind;
        if (!cr::verifyProgram(p, error, &facts)) return 26;
        const auto &out = facts.regions.front().at(reduce.result).shape.extents;
        if (out.size() != rank - 1) return 27;
        for (unsigned i = 0; i != out.size(); ++i)
          if (out[i] != 2 + i + (i >= axis)) return 28;
      }
    }
    if (!rejected([&](auto &r) { r.body[1].axis = rank; }) ||
        !rejected([](auto &r) { r.body[1].axis2 = 1; }) ||
        !rejected([](auto &r) { r.body[0].axis = 1; }) ||
        !rejected([](auto &r) { r.body[1].rhs = 1; }) ||
        !rejected([](auto &r) { r.body[1].numerical_profile = cr::NumericalProfile::ReassociateF32; }))
      return 29;
  }
  r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 4);
  r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, 2);
  auto project = gemv;
  project.kind = K::Broadcast;
  project.lhs = 2; project.rhs = 1; project.axis = 1;
  auto product = gemv;
  product.kind = K::Contract;
  product.axis = 2; product.axis2 = 1; product.result = 4;
  auto root = sum;
  root.kind = K::Sqrt;
  r.body = {read(1, {2,3,4,5}), read(2, {3,4}), project, product, root};
  if (!cr::verifyProgram(p, error, &facts) ||
      facts.regions.front().at(3).shape != cr::TensorShape{{2,3,4,5}} ||
      facts.regions.front().at(4).shape != cr::TensorShape{{2,3,5,3}} ||
      facts.regions.front().at(5) != facts.regions.front().at(4)) return 30;
  if (!rejected([](auto &r) { r.body[2].axis = 0; }) ||
      !rejected([](auto &r) { r.body[2].axis = ~std::uint64_t{0}; }) ||
      !rejected([](auto &r) { r.body[2].lhs = 1; }) ||
      !rejected([](auto &r) { r.body[2].axis2 = 1; }) ||
      !rejected([](auto &r) { r.body[3].axis2 = 0; }) ||
      !rejected([](auto &r) { r.body[3].axis = 4; }) ||
      !rejected([](auto &r) { r.body[3].axis2 = 2; }) ||
      !rejected([](auto &r) { r.body[4].lhs = 99; }) ||
      !rejected([](auto &r) { r.body[4].rhs = 7; }) ||
      !rejected([](auto &r) { r.body[4].axis = 1; }) ||
      !rejected([](auto &r) { r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 9); }))
    return 31;
  // The same unary kind is now defined for an explicit scalar SSA value.
  r.body[4].lhs = 7;
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(5) != scalar) return 59;
  // Known empty inputs do not authorize a statically overflowing output.
  r.resources[0].type = t3;
  reduce.axis = 1;
  r.body = {read(1, {2,0,0x7fffffffffffffffULL}), reduce};
  if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty()) return 32;
  product.axis = 1;
  r.body = {read(1, {2,0,1}), read(2, {0x7fffffffffffffffULL,0}), product};
  if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty()) return 33;
  r.body[1].read_extents[0] = {cr::Dimension::Kind::ShapeParameter,0,1};
  if (!cr::verifyProgram(p, error, &facts) ||
      facts.regions.front().at(4).shape != cr::TensorShape{{2,1,std::nullopt}}) return 34;
  r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 8);
  r.resources[1].type = t3;
  r.body = {read(1, {1,1,1,1,1,1,1,1}), read(2, {1,1,1}), product};
  if (cr::verifyProgram(p, error)) return 35; // nine-axis result
  using P = cr::NumericalProfile;
  auto exponential = sum;
  exponential.kind = K::Exp;
  exponential.lhs = 1;
  exponential.result = 4;
  exponential.numerical_profile = P::HostLibmF32;
  auto peak = sum;
  peak.kind = K::Max;
  for (unsigned rank = 1; rank <= cr::maxDenseRank; ++rank) {
    r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    auto a = read(1, {0,2,3,4,5,6,7,8});
    a.read_extents.resize(rank);
    r.body = {a, exponential, peak, pub};
    if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(4) != facts.regions[0].at(1) ||
        facts.regions[0].at(5) != scalar) return 36;
    if (!rejected([](auto &r) { r.body[1].numerical_profile = P::StrictF32; }) ||
        !rejected([](auto &r) { r.body[1].numerical_profile = P::ReassociateF32; }) ||
        !rejected([](auto &r) { r.body[1].kind = K::Sqrt; }) ||
        !rejected([](auto &r) { r.body[1].lhs = 7; }) ||
        !rejected([](auto &r) { r.body[1].rhs = 1; }) ||
        !rejected([](auto &r) { r.body[2].numerical_profile = P::HostLibmF32; }) ||
        !rejected([](auto &r) { r.body[2].axis = 1; }) ||
        !rejected([](auto &r) { r.body[2].lhs = 7; })) return 37;
    r.body.resize(3);
    r.body[2].kind = K::MaxAxis;
    if (rank == 1) {
      if (cr::verifyProgram(p, error)) return 38;
    } else if (!cr::verifyProgram(p, error) ||
               !rejected([&](auto &r) { r.body[2].axis = rank; }) ||
               !rejected([](auto &r) { r.body[2].numerical_profile = P::HostLibmF32; })) return 39;
  }
  r.resources[0].type = t3;
  reduce.kind = K::MaxAxis;
  r.body = {read(1, {2,0,0x7fffffffffffffffULL}), reduce};
  if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty()) return 40;
  auto exchange = gemv;
  exchange.kind = K::SwapAxes;
  exchange.rhs = 0;
  for (unsigned rank = 2; rank <= cr::maxDenseRank; ++rank) {
    r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    auto x = read(1, {2,3,4,5,6,7,8,9});
    x.read_extents.resize(rank);
    for (unsigned i = 0; i < rank; ++i) {
      for (unsigned j = 0; j < rank; ++j) {
        exchange.axis = i; exchange.axis2 = j;
        r.body = {x, exchange};
        if (i == j) {
          if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty()) return 41;
          continue;
        }
        if (!cr::verifyProgram(p, error, &facts)) return 42;
        const auto &shape = facts.regions[0].at(3).shape.extents;
        if (shape.size() != rank) return 43;
        for (unsigned k = 0; k < rank; ++k)
          if (shape[k] != 2 + (k == i ? j : k == j ? i : k)) return 44;
      }
    }
  }
  r.resources[0].type = t3;
  r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, 2);
  exchange.axis = 2; exchange.axis2 = 0;
  auto reshape = gemv;
  reshape.kind = K::ReshapeLike;
  reshape.lhs = 3; reshape.result = 4;
  r.body = {read(1,{2,3,4}), read(2,{6,4}), exchange, reshape};
  if (!cr::verifyProgram(p, error, &facts) ||
      facts.regions[0].at(3).shape != cr::TensorShape{{4,3,2}} ||
      facts.regions[0].at(4) != facts.regions[0].at(2)) return 45;
  if (!rejected([](auto &r) { r.body[2].rhs = 2; }) ||
      !rejected([](auto &r) { r.body[2].axis = 3; }) ||
      !rejected([](auto &r) { r.body[2].axis2 = ~std::uint64_t{0}; }) ||
      !rejected([](auto &r) { r.body[2].numerical_profile = P::HostLibmF32; }) ||
      !rejected([](auto &r) { r.body[3].numerical_profile = P::ReassociateF32; }) ||
      !rejected([](auto &r) { r.body[3].rhs = 0; }) ||
      !rejected([](auto &r) { r.body[3].rhs = 7; }) ||
      !rejected([](auto &r) { r.body[3].lhs = 7; }) ||
      !rejected([](auto &r) { r.body[3].axis = 1; }) ||
      !rejected([](auto &r) { r.body[3].axis2 = 1; }) ||
      !rejected([&](auto &r) { r.body[1] = read(2,{4,5}); })) return 46;
  // The lhs count may or may not match the known target. Swapping axes
  // must move the dynamic extent, not silently specialize it.
  r.body[0].read_extents[0] = {cr::Dimension::Kind::ShapeParameter,0,1};
  if (!cr::verifyProgram(p, error, &facts) ||
      facts.regions[0].at(3).shape != cr::TensorShape{{4,3,std::nullopt}} ||
      facts.regions[0].at(4).shape != cr::TensorShape{{6,4}}) return 47;
  r.body[0].read_extents[1].literal = 0;
  if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty() ||
      error.find("equal element counts") == std::string::npos) return 48;
  r.body[1] = read(2,{0x7fffffffffffffffULL,0});
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(4) != facts.regions[0].at(2)) return 49;
  r.body[0] = read(1,{0x7fffffffffffffffULL,0x7fffffffffffffffULL,0});
  if (!cr::verifyProgram(p, error, &facts)) return 50; // No overflowing partial products.
  r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, 1);
  r.body[1] = read(2,{0});
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(4).shape != cr::TensorShape{{0}}) return 51;
  using Cmp = cr::Comparison;
  auto choose = gemv;
  choose.kind = K::SelectCmp;
  choose.on_true = 3; choose.on_false = 4; choose.result = 5;
  for (unsigned rank = 1; rank <= cr::maxDenseRank; ++rank) {
    r.resources[0].type = r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, rank);
    auto x = read(1, {0,2,3,4,5,6,7,8});
    x.read_extents.resize(rank);
    auto y = x; y.result = y.resource = 2;
    auto t = x; t.result = 3;
    auto f = y; f.result = 4;
    for (auto cmp : {Cmp::Less, Cmp::LessEqual, Cmp::Equal, Cmp::NotEqual, Cmp::Greater, Cmp::GreaterEqual}) {
      choose.comparison = cmp;
      r.body = {x, y, t, f, choose};
      if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(5) != facts.regions[0].at(1))
        return 52;
    }
    for (unsigned i = 0; i < 4; ++i)
      if (!rejected([&](auto &r) { r.body[i].read_extents.back().literal = 9; })) return 53;
    for (auto edge : {&cr::Operation::lhs, &cr::Operation::rhs,
                      &cr::Operation::on_true, &cr::Operation::on_false})
      for (cr::Id id : {0, 5, 7, 99}) // absent, self, scalar, unknown
        if (!rejected([&](auto &r) { r.body.back().*edge = id; })) return 54;
  }
  if (!rejected([](auto &r) { r.body.back().comparison = static_cast<Cmp>(99); }) ||
      !rejected([](auto &r) { r.body.back().numerical_profile = P::ReassociateF32; }) ||
      !rejected([](auto &r) { r.body.back().numerical_profile = P::HostLibmF32; }) ||
      !rejected([](auto &r) { r.body.back().elementwise = cr::ElementwiseKind::Mul; }) ||
      !rejected([](auto &r) { r.body.back().axis = 1; }) ||
      !rejected([](auto &r) { r.body.back().condition_rhs.literal = 1; }) ||
      !rejected([](auto &r) { r.body.back().then_body.push_back(r.body.front()); }) ||
      !rejected([](auto &r) { r.body.back().helper_calls.push_back(r.site); }) ||
      !rejected([](auto &r) { r.body[1].on_true = 1; }) ||
      !rejected([](auto &r) { r.body[1].on_false = 1; }) ||
      !rejected([](auto &r) { r.body[1].comparison = Cmp::NotEqual; })) return 55;
  r.body[0].read_extents[1] = r.body[1].read_extents[1] = {cr::Dimension::Kind::ShapeParameter,0,1};
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(5).shape.extents[1] ||
      !rejected([](auto &r) { r.body[3].read_extents[1].literal = 3; })) return 56;
  // Distinct ranks are never made compatible by equal (even zero) counts.
  r.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32, 1);
  r.body[1] = read(2, {0});
  r.body[3] = r.body[1]; r.body[3].result = 4;
  if (cr::verifyProgram(p, error, &facts) || !facts.regions.empty()) return 57;
  r.body.back().lhs = r.body.back().rhs = r.body.back().on_true = r.body.back().on_false = 2;
  if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(5) != facts.regions[0].at(2)) return 58;
  // No consumer should be needed to reject a malformed scalar operation.
  using E = cr::ElementwiseKind;
  for (auto kind : {E::Sub, E::Div}) {
    auto binary = map;
    binary.lhs = first.result; binary.rhs = 7; binary.elementwise = kind;
    r.body = {read(2,{3}), first, binary};
    if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(binary.result) != scalar ||
        !rejected([](auto &r) { r.body.back().elementwise = E::Add; }) ||
        !rejected([](auto &r) { r.body.back().elementwise = E::Mul; }) ||
        !rejected([](auto &r) { r.body.back().rhs = 0; }) ||
        !rejected([](auto &r) { r.body.back().rhs = 2; }) ||
        !rejected([](auto &r) { r.body.back().axis = 1; }) ||
        !rejected([](auto &r) { r.body.back().helper_calls.push_back(r.site); }) ||
        !rejected([](auto &r) { r.body.back().numerical_profile = P::HostLibmF32; }) ||
        !rejected([](auto &r) { r.body.back().numerical_profile = P::ReassociateF32; }) ||
        !rejected([](auto &r) { r.body.erase(r.body.begin()+1); })) return 60;
    r.body.back().lhs = 2;
    if (!cr::verifyProgram(p, error, &facts) ||
        facts.regions[0].at(binary.result) != facts.regions[0].at(2)) return 61;
  }
  for (auto unary : {root, exponential}) {
    unary.lhs = first.result;
    r.body = {first, unary};
    if (!cr::verifyProgram(p, error, &facts) || facts.regions[0].at(unary.result) != scalar ||
        !rejected([](auto &r) { r.body.back().rhs = 7; }) ||
        !rejected([](auto &r) { r.body.back().elementwise = E::Sub; }) ||
        !rejected([](auto &r) { r.body.back().helper_calls.push_back(r.site); }) ||
        !rejected([](auto &r) { r.body.back().numerical_profile = P::ReassociateF32; }) ||
        !rejected([](auto &r) { auto &op = r.body.back();
          op.numerical_profile = op.kind == K::Exp ? P::StrictF32 : P::HostLibmF32;
        })) return 62;
  }
  return 0;
}
