#include "MatcoreClosedRegion.h"
#include "MatcoreCpuRuntimeLowering.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/Parser/Parser.h"
#include <functional>
#include <iostream>
#include <limits>

namespace {
namespace cr = matcore::mdslc::closed_region;
unsigned checks = 0, failures = 0;
void check(bool value, const std::string &message) {
  ++checks;
  if (!value) {
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
  }
}
cr::Dimension literal(std::uint64_t value) {
  return {cr::Dimension::Kind::Literal, value, 0};
}
cr::Operation operation(cr::Operation::Kind kind, unsigned offset) {
  cr::Operation op;
  op.kind = kind;
  op.site = {offset, 1, offset + 1, 1, 1};
  return op;
}
cr::Operation read(cr::Id result, cr::Id resource, unsigned rows, unsigned columns) {
  auto op = operation(cr::Operation::Kind::Read, result);
  op.result = result;
  op.resource = resource;
  op.read_extents = {literal(rows), literal(columns)};
  return op;
}
cr::Operation gemm(cr::Id result, cr::Id lhs, cr::Id rhs) {
  auto op = operation(cr::Operation::Kind::Gemm, result);
  op.result = result;
  op.lhs = lhs;
  op.rhs = rhs;
  return op;
}
cr::Operation publish(cr::Id value, cr::Id resource) {
  auto op = operation(cr::Operation::Kind::Publish, value + 10);
  op.lhs = value;
  op.resource = resource;
  return op;
}
cr::Program program() {
  cr::Program p;
  p.source_identity = "synthetic_semantic_unit_test_not_source_authenticated";
  p.source_sha256 = std::string(64, 'a');
  p.source_files = {{1, p.source_identity, p.source_sha256, 100}};
  p.header_sha256 = std::string(64, 'b');
  p.compiler_identity = "synthetic_model_test";
  cr::Region r;
  r.name = "region";
  r.site = {0, 100, 1, 1, 1};
  r.resources = {{1, "A", 0}, {2, "B", 1}, {3, "C", 2}, {4, "D", 3}, {5, "E", 4}};
  r.shape_parameters = {{1, "m", 5}, {2, "n", 6}, {3, "k", 7}};
  r.body = {read(1, 1, 2, 3), read(2, 2, 3, 2), gemm(3, 1, 2), publish(3, 3),
            read(4, 4, 2, 2), gemm(5, 4, 3), publish(5, 5)};
  p.regions.push_back(r);
  return p;
}
llvm::SmallVector<mlir::Operation *> all(mlir::ModuleOp module, llvm::StringRef suffix) {
  llvm::SmallVector<mlir::Operation *> result;
  module.walk([&](mlir::Operation *op) {
    if (op->getName().getStringRef() == ("mdsl_admission." + suffix).str())
      result.push_back(op);
  });
  return result;
}
void reject(const cr::Program &p, mlir::ModuleOp original,
            const std::function<void(mlir::ModuleOp)> &mutation,
            const std::string &message, bool standalone = true) {
  mlir::OwningOpRef<mlir::ModuleOp> changed = original.clone();
  mutation(*changed);
  std::string error;
  mlir::ScopedDiagnosticHandler silence(changed->getContext(), [](mlir::Diagnostic &) { return mlir::success(); });
  if (standalone)
    check(!cr::verifyModule(*changed, error) && !error.empty(), message + " self-consistency rejects");
  check(!cr::verifyModuleMatchesProgram(p, *changed, error) && !error.empty(), message + " pairing rejects");
}
void modelReject(cr::Program p, const std::function<void(cr::Program &)> &mutation,
                 const std::string &message) {
  mutation(p);
  std::string error;
  check(!cr::verifyProgram(p, error) && !error.empty(), message);
}
void checkFieldIteration(const cr::Program &common, mlir::ModuleOp scalarInvariant) {
  auto p = common;
  auto &r = p.regions.front();
  auto &ops = r.body;
  ops[0].read_extents[0] = {cr::Dimension::Kind::ShapeParameter, 0, 2};
  ops[1].read_extents[0] = literal(2);
  ops[3].rhs = ops[5].rhs = 2;
  // Valid, dominating alternatives with a wrong trailing extent or rank.
  r.resources[3].type = cr::ValueType::tensor(cr::ElementType::F32, 1);
  auto vector = read(4, 4, 6, 1);
  vector.read_extents.pop_back();
  ops.insert(ops.begin() + 2, {read(3, 3, 2, 1), vector});

  auto &context = *scalarInvariant.getContext();
  std::string error;
  auto built = cr::buildModule(p, context);
  check(built && cr::verifyModuleMatchesProgram(p, *built.module, error),
        "dense field iteration pairs: " + built.error);
  if (!built) return;
  auto m = *built.module;
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(cr::printModule(m), &context);
  check(parsed && cr::verifyModuleMatchesProgram(p, *parsed, error), "field witness round trip");
  auto loops = all(m, "iterate"), reads = all(m, "read");
  if (loops.size() != 2 || reads.size() != 4) {
    check(false, "field iteration lost an operand or dead zero-trip site");
    return;
  }
  auto *live = loops.front(), *dead = loops.back();
  auto seed = reads[0]->getResult(0), field = reads[1]->getResult(0);
  check(live->getOperand(2) == seed && live->getOperand(3) == field &&
        dead->getOperand(2) == live->getResult(0) && dead->getOperand(3) == field &&
        seed.getType() != field.getType() && live->getResult(0).getType() == seed.getType() &&
        dead->getResult(0).getType() == seed.getType(),
        "field is an immutable operand, not a refinement of the carried type");
  for (auto *loop : loops) {
    auto &step = loop->getRegion(0).front();
    auto *add = step.back().getOperand(0).getDefiningOp();
    check(step.getNumArguments() == 2 && step.getArgument(0).getType().isF32() &&
          step.getArgument(1).getType().isF32() && step.back().getOperand(0).getType().isF32() &&
          step.front().getOperand(0) == step.getArgument(0) &&
          step.front().getOperand(1) == step.getArgument(0) &&
          add && add->getOperand(1) == step.getArgument(1),
          "a field supplies one local f32 per coordinate");
  }
  auto old = all(scalarInvariant, "iterate").back()->getAttrOfType<mlir::DictionaryAttr>("obligations");
  auto obligations = dead->getAttrOfType<mlir::DictionaryAttr>("obligations");
  check(old && obligations && obligations == live->getAttr("obligations") && obligations != old &&
        old.get("dispatch_retained") == obligations.get("dispatch_retained"),
        "the dead zero-trip site retains the same additional field obligations");
  if (!old || !obligations) return;
  const auto require = [&](llvm::StringRef key, llvm::StringRef name) {
    auto items = obligations.getAs<mlir::ArrayAttr>(key);
    auto token = mlir::StringAttr::get(&context, name);
    if (!items) {
      check(false, "missing obligation array " + key.str());
      return;
    }
    for (bool replace : {false, true}) {
      reject(p, m, [&](mlir::ModuleOp c) {
        mlir::NamedAttrList changed(obligations);
        llvm::SmallVector<mlir::Attribute> entries;
        for (auto item : items) {
          if (item != token) entries.push_back(item);
          else if (replace) entries.push_back(mlir::StringAttr::get(&context, "invariant_unchanged"));
        }
        auto array = mlir::ArrayAttr::get(&context, entries);
        if (!replace)
          check(items.size() == entries.size() + 1 && array == old.get(key),
                "dense obligations extended exactly by " + name.str());
        changed.set(key, array);
        all(c, "iterate").back()->setAttr("obligations", changed.getDictionary(&context));
      }, std::string(replace ? "substitution of " : "removal of ") + name.str());
    }
  };
  require("runtime_required", "invariant_same_shape_before_count");
  require("realization_required", "invariant_at_same_coordinate");
  reject(p, m, [&](mlir::ModuleOp c) {
    all(c, "iterate").front()->setAttr("obligations", old);
  }, "dense field cannot borrow common scalar obligations");
  reject(common, scalarInvariant, [&](mlir::ModuleOp c) {
    all(c, "iterate").back()->setAttr("obligations", obligations);
  }, "common scalar cannot borrow dense field obligations");
  for (auto i : {2u, 3u})
    reject(p, m, [i](mlir::ModuleOp c) {
      all(c, "iterate").back()->setOperand(3, all(c, "read")[i]->getResult(0));
    }, i == 2 ? "static axis conflict after dynamic axis" : "rank mismatch");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *op = all(c, "iterate").back();
    op->getResult(0).setType(op->getOperand(3).getType());
  }, "even a dead zero-trip result cannot adopt the field shape");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *op = all(c, "iterate").back();
    op->getRegion(0).front().getArgument(1).setType(op->getOperand(3).getType());
  }, "field cannot change the scalar step signature");

  // Same tensor types, independent dynamic extents. Swapping the live
  // operands is well typed and must fail only when paired to the original.
  ops[1].read_extents[0] = {cr::Dimension::Kind::ShapeParameter, 0, 3};
  ops.back().rhs = ops.back().lhs; // immutable seed also serves as the field
  auto forward = cr::buildModule(p, context);
  check(forward && cr::verifyModuleMatchesProgram(p, *forward.module, error),
        "independent extents and repeated SSA operand: " + forward.error);
  if (!forward) return;
  auto reversed = p;
  auto &first = reversed.regions.front().body[5];
  first.lhs = 2; first.rhs = 1;
  auto opposite = cr::buildModule(reversed, context);
  check(opposite && cr::verifyModuleMatchesProgram(reversed, *opposite.module, error),
        "opposite field binding independently pairs: " + opposite.error);
  if (!opposite) return;
  check(!cr::verifyModuleMatchesProgram(p, *opposite.module, error) &&
        !cr::verifyModuleMatchesProgram(reversed, *forward.module, error),
        "valid equal-typed seed and field bindings are not interchangeable");
}
void checkWholeState(mlir::MLIRContext &context) {
  using K = cr::Operation::Kind;
  auto p = program();
  auto &r = p.regions.front();
  auto loop = operation(K::Iterate, 30);
  loop.lhs = 10; loop.rhs = 11; loop.result = 12;
  auto &s = loop.iteration.emplace();
  s.domain = cr::Iteration::Domain::WholeState;
  s.count = {cr::Dimension::Kind::ShapeParameter, 0, 1};
  s.site = {50, 20, 51, 1, 1}; s.yield_site = {65, 1, 66, 1, 1};
  auto &step = s.body.emplace_back(operation(K::Contract, 55));
  step.lhs = 1; step.rhs = 2; step.axis = 7; step.axis2 = 1;
  step.result = s.yield = 3;
  auto seed = read(10, 1, 2, 4);
  r.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 8);
  seed.read_extents.resize(8, literal(1));
  seed.read_extents.back() = {cr::Dimension::Kind::ShapeParameter, 0, 2};
  r.body = {seed, read(11, 2, 3, 3), read(15, 4, 2, 3), loop, publish(12, 1), read(13, 3, 3, 3)};
  // A second, dead zero-trip contraction. Its equal operand types permit
  // semantically distinct but self-consistent changes in binding/order.
  loop.site = {31, 1, 32, 1, 1}; loop.lhs = 13; loop.result = 14;
  s.count = literal(0); s.site = {70, 20, 71, 1, 1}; s.yield_site = {85, 1, 86, 1, 1};
  step.site = {75, 1, 76, 1, 1}; step.lhs = 2; step.rhs = 1; step.axis = 1; step.axis2 = 0;
  r.body.push_back(loop);

  std::string error;
  auto built = cr::buildModule(p, context);
  check(built && cr::verifyModuleMatchesProgram(p, *built.module, error),
        "whole-state contraction pairs: " + built.error);
  if (!built) return;
  auto m = *built.module;
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(cr::printModule(m), &context);
  check(parsed && cr::verifyModuleMatchesProgram(p, *parsed, error), "whole-state round trip");
  auto loops = all(m, "iterate"), steps = all(m, "step_contract");
  if (loops.size() != 2 || steps.size() != 2) {
    check(false, "one contraction per state step, including the unused zero-trip step");
    return;
  }
  mlir::Builder b(&context);
  for (unsigned i : {0u, 1u}) {
    auto *outer = loops[i], *inner = steps[i];
    auto &body = outer->getRegion(0).front();
    const auto state = outer->getOperand(2).getType();
    check(body.getArgument(0).getType() == state &&
          body.getArgument(1).getType() == outer->getOperand(3).getType() &&
          inner->getOperand(0) == body.getArgument(i) && inner->getOperand(1) == body.getArgument(1 - i) &&
          inner->getAttr("axis") == b.getI64IntegerAttr(i ? 1 : 7) &&
          inner->getAttr("axis2") == b.getI64IntegerAttr(i ? 0 : 1) &&
          inner->getResult(0).getType() == state && outer->getResult(0).getType() == state &&
          body.back().getOperand(0) == inner->getResult(0),
          "bind entire operands positionally and preserve exact state type through yield");
    check(inner->getAttr("initial_accumulator") == b.getStringAttr("positive_zero_f32") &&
          inner->getAttr("reduction_order") == b.getStringAttr("increasing_k") &&
          inner->getAttr("multiply_add_contraction") == b.getStringAttr("forbidden") &&
          !inner->hasAttr("frontier") && !inner->hasAttr("resource_epoch"),
          "pure contraction has ordered strict math without an independent failure site");
  }
  auto *dead = loops.back();
  auto obligations = dead->getAttrOfType<mlir::DictionaryAttr>("obligations");
  check(obligations && obligations == loops.front()->getAttr("obligations") &&
        dead->getAttr("evidence") == b.getStringAttr("required_not_discharged") &&
        dead->getAttr("resource_epoch") == all(m, "publish").front()->getAttr("output_epoch"),
        "even the unused zero-trip site retains checked obligations and resource epoch");
  if (!obligations) return;
  const auto require = [&](llvm::StringRef key, llvm::StringRef name) {
    auto items = obligations.getAs<mlir::ArrayAttr>(key);
    llvm::SmallVector<mlir::Attribute> rest;
    if (!items) {
      check(false, "missing whole-state obligation array " + key.str());
      return;
    }
    for (auto item : items)
      if (item != b.getStringAttr(name)) rest.push_back(item);
    check(items.size() == rest.size() + 1, "whole-state obligation " + name.str());
    reject(p, m, [&](mlir::ModuleOp c) {
      mlir::NamedAttrList changed(obligations);
      changed.set(key, b.getArrayAttr(rest));
      all(c, "iterate").back()->setAttr("obligations", changed.getDictionary(&context));
    }, "removing " + name.str());
  };
  require("runtime_required", "square_matrix_matches_state_axis_before_count");
  require("runtime_required", "count_in_0_to_int64_max_at_frontier");
  for (auto name : {"whole_previous_state", "same_shape", "invariant_unchanged",
                    "zero_trips_preserve_seed_bits", "immutable_result"})
    require("realization_required", name);
  require("dispatch_retained", "failure_attribution");

  const auto forge = [&](llvm::StringRef key, mlir::Attribute value) {
    reject(p, m, [&](mlir::ModuleOp c) { all(c, "step_contract").back()->setAttr(key, value); },
           "forged step " + key.str());
  };
  forge("axis", b.getI64IntegerAttr(2));
  forge("axis2", b.getI64IntegerAttr(1));
  forge("axis", b.getI32IntegerAttr(1));
  forge("initial_accumulator", b.getStringAttr("negative_infinity_f32"));
  forge("reduction_order", b.getStringAttr("reassociation_permitted"));
  forge("numerical_profile", b.getStringAttr("reassociate_f32"));
  forge("multiply_add_contraction", b.getStringAttr("permitted"));
  forge("failure", dead->getAttr("failure"));
  forge("resource_epoch", dead->getAttr("resource_epoch"));
  forge("local_id", b.getI64IntegerAttr(14));
  for (auto index : {0u, 1u})
    reject(p, m, [index](mlir::ModuleOp c) {
      auto *math = all(c, "step_contract").back();
      math->setOperand(index, math->getBlock()->getArgument(index));
    }, "one role cannot supply both local operands");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *math = all(c, "step_contract").front();
    math->getResult(0).setType(math->getOperand(1).getType());
  }, "cannot substitute the invariant type on the backedge");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *outer = all(c, "iterate").front();
    auto rectangle = all(c, "read")[2]->getResult(0);
    outer->setOperand(3, rectangle);
    outer->getRegion(0).front().getArgument(1).setType(rectangle.getType());
  }, "dynamic state cannot hide a rectangular invariant even with matching block arguments");

  const auto alternate = [&](auto mutate, const std::string &message) {
    auto changed = p;
    auto &other = changed.regions.front().body.back();
    mutate(other, *other.iteration, other.iteration->body.front());
    auto result = cr::buildModule(changed, context);
    check(result && cr::verifyModuleMatchesProgram(changed, *result.module, error),
          message + " independently pairs: " + result.error);
    if (result)
      check(!cr::verifyModuleMatchesProgram(p, *result.module, error) &&
            !cr::verifyModuleMatchesProgram(changed, m, error),
            message + " does not pair across Programs");
  };
  alternate([](auto &outer, auto &, auto &) { outer.lhs = 11; outer.rhs = 13; }, "swap inputs");
  alternate([](auto &, auto &, auto &op) { op.lhs = 1; op.rhs = 2; }, "swap local arguments");
  alternate([](auto &, auto &, auto &op) { op.axis = 0; }, "transpose invariant");
  alternate([](auto &, auto &, auto &op) { ++op.site.offset; }, "shift step source");
  alternate([](auto &, auto &body, auto &) { ++body.yield_site.offset; }, "shift yield source");
  alternate([](auto &, auto &body, auto &op) {
    body.domain = cr::Iteration::Domain::Pointwise;
    op.kind = K::ScalarMul; op.axis = 0;
  }, "pointwise field with identical outer operands");
}

void checkIteration(mlir::MLIRContext &context) {
  using K = cr::Operation::Kind;
  auto p = program();
  auto &r = p.regions.front();
  r.resources[4].type = cr::ValueType::tensor(cr::ElementType::F32, 0);
  r.scalar_parameters = {{11, "seed", 8}, {12, "invariant", 9}};
  auto loop = operation(K::Iterate, 31);
  loop.lhs = 11; loop.rhs = 12; loop.result = 13;
  auto &s = loop.iteration.emplace();
  s.count = {cr::Dimension::Kind::ShapeParameter, 0, 1};
  s.site = {50, 20, 51, 1, 1};
  s.yield_site = {66, 1, 67, 1, 1};
  auto mul = operation(K::ScalarMul, 52), add = operation(K::ScalarAdd, 57);
  mul.lhs = mul.rhs = 1; mul.result = 3;
  add.lhs = 3; add.rhs = 2; add.result = 4;
  s.body = {mul, add}; s.yield = 4;
  auto second = read(2, 2, 2, 3);
  second.read_extents[0] = {cr::Dimension::Kind::ValueRows, 0, 1};
  auto store = publish(13, 5);
  store.kind = K::PublishScalar;
  r.body = {read(1, 1, 2, 3), second, publish(1, 1), loop, store};
  s.count = literal(0);
  loop.site.offset = 33; loop.lhs = 13; loop.result = 14;
  r.body.push_back(loop);
  std::string error;
  auto built = cr::buildModule(p, context);
  check(built && cr::verifyModuleMatchesProgram(p, *built.module, error), "iteration pairs: " + built.error);
  if (!built) return;
  auto m = *built.module;
  auto printed = cr::printModule(m);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(printed, &context);
  check(parsed && cr::verifyModuleMatchesProgram(p, *parsed, error), "isolated recurrence round trips exactly");
  auto loops = all(m, "iterate");
  check(loops.size() == 2 && all(m, "step_mul").size() == 2 && all(m, "step_add").size() == 2 &&
        all(m, "yield").size() == 2 && printed.find("zero_trips_preserve_seed_bits") != std::string::npos &&
        printed.find("count_in_0_to_int64_max_at_frontier") != std::string::npos,
        "both steps survive even with a zero count and unused result");
  if (loops.size() != 2) return;
  auto *op = loops.front();
  auto *before = all(m, "publish").front(), *after = all(m, "publish_scalar").front();
  auto &body = op->getRegion(0).front();
  check(op->getOperand(0) == before->getResult(0) && op->getOperand(1) == op->getBlock()->getArgument(5) &&
        op->getOperand(2) == op->getBlock()->getArgument(8) && op->getOperand(3) == op->getBlock()->getArgument(9) &&
        after->getOperand(0) == op->getResult(1) && after->getOperand(2) == op->getResult(0) &&
        before->getAttr("output_epoch") == op->getAttr("resource_epoch") &&
        op->getAttr("resource_epoch") == after->getAttr("input_epoch"),
        "one check binds count, seed and invariant without advancing the resource epoch");
  check(body.front().getOperand(0) == body.getArgument(0) && body.front().getOperand(1) == body.getArgument(0) &&
        body.back().getOperand(0) == all(m, "step_add").front()->getResult(0) &&
        all(m, "step_add").front()->getOperand(1) == body.getArgument(1) &&
        !body.front().hasAttr("frontier") && !body.front().hasAttr("resource_epoch"),
        "pure local square and add use the state and invariant arguments, yielding one f32");
  for (auto key : {"step_definition", "obligations", "evidence", "failure", "numerical_profile", "resource_epoch"})
    reject(p, m, [&](mlir::ModuleOp c) { all(c, "iterate").front()->removeAttr(key); },
           std::string("iterate requires ") + key);
  for (auto key : {"source", "local_id", "multiply_add_contraction", "operation_boundary_rounding"})
    reject(p, m, [&](mlir::ModuleOp c) { all(c, "step_mul").back()->removeAttr(key); },
           std::string("even a zero-trip body requires ") + key);
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "iterate").front()->setOperand(1, all(c, "dim").front()->getResult(0));
  }, "value dimension cannot supply an iteration count");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "iterate").front()->setOperand(2, all(c, "read").front()->getResult(0));
  }, "tensor cannot replace a scalar seed");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "iterate").back()->setOperand(3, all(c, "read").front()->getResult(0));
  }, "a scalar seed cannot bind a field invariant");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "step_mul").front()->setOperand(0, all(c, "iterate").front()->getOperand(2));
  }, "step cannot capture the initial seed instead of using the current state");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *mul = all(c, "step_mul").front();
    mul->setOperand(0, mul->getBlock()->getArgument(1));
    mul->setOperand(1, mul->getBlock()->getArgument(1));
  }, "step cannot discard its incoming state");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "step_add").front()->setAttr("local_id", all(c, "step_mul").front()->getAttr("local_id"));
  }, "local IDs must exactly match canonical definitions");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "step_mul").front()->setAttr("frontier", all(c, "iterate").front()->getAttr("frontier"));
  }, "no repeated failure site inside a pure step");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "step_mul").front()->setAttr("source", all(c, "iterate").front()->getAttr("source"));
  }, "body source must remain inside the definition");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "yield").front()->setOperand(0, all(c, "step_mul").front()->getResult(0));
  }, "yield cannot strand dead arithmetic");
  reject(p, m, [](mlir::ModuleOp c) {
    auto *yield = all(c, "yield").back();
    yield->setOperand(0, yield->getBlock()->getArgument(0));
  }, "zero trips cannot bypass structural yield verification");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "step_mul").front()->eraseOperand(1);
  }, "malformed inner arity rejected before access");
  reject(p, m, [](mlir::ModuleOp c) {
    all(c, "iterate").front()->eraseOperand(3);
  }, "malformed outer arity rejected before access");
  const auto unpaired = [&](auto mutate, const std::string &message) {
    reject(p, m, [&](mlir::ModuleOp c) {
      mutate(c);
      check(cr::verifyModule(c, error), message + " is independently well-typed");
    }, message, false);
  };
  unpaired([](mlir::ModuleOp c) {
    auto *op = all(c, "iterate").front();
    op->setOperand(1, op->getBlock()->getArgument(6));
  }, "alternate shape parameter");
  unpaired([](mlir::ModuleOp c) {
    auto *op = all(c, "iterate").front();
    auto seed = op->getOperand(2);
    op->setOperand(2, op->getOperand(3));
    op->setOperand(3, seed);
  }, "swapped seed and invariant");
  unpaired([](mlir::ModuleOp c) {
    auto *mul = all(c, "step_mul").back();
    mul->setOperand(1, mul->getBlock()->getArgument(1));
  }, "stale body even at zero trips");
  unpaired([](mlir::ModuleOp c) {
    all(c, "yield").front()->setAttr("source", all(c, "step_add").front()->getAttr("source"));
  }, "stale yield source identity");
  unpaired([](mlir::ModuleOp c) {
    auto *dead = all(c, "iterate").back();
    dead->getResult(1).replaceAllUsesWith(dead->getOperand(0));
    dead->erase();
  }, "elision of dead iteration and its required check");

  // Changing a noncommutative operation need not change any types,
  // source sites, region effects or even the dependency graph.
  auto rational = p;
  auto &steps = rational.regions.front().body[3].iteration->body;
  steps[0].kind = steps[1].kind = K::ElementwiseBinary;
  steps[0].elementwise = cr::ElementwiseKind::Div;
  steps[0].lhs = 2;
  steps[1].elementwise = cr::ElementwiseKind::Sub;
  steps[1].lhs = 1;
  steps[1].rhs = 3;
  auto ordered = cr::buildModule(rational, context);
  check(ordered && cr::verifyModuleMatchesProgram(rational, *ordered.module, error),
        "ordered div and sub: " + ordered.error);
  if (!ordered) return;
  auto math = *ordered.module;
  for (auto name : {"step_div", "step_sub"}) {
    if (all(math, name).size() != 1) {
      check(false, "missing or duplicate step: " + std::string(name));
      return;
    }
    reject(rational, math, [&](mlir::ModuleOp c) {
      auto *step = all(c, name).front();
      auto lhs = step->getOperand(0);
      step->setOperand(0, step->getOperand(1));
      step->setOperand(1, lhs);
      check(cr::verifyModule(c, error), "reversed step is internally well typed");
    }, "reversed operands of " + std::string(name), false);
  }
  steps[0].elementwise = cr::ElementwiseKind::Sub;
  check(cr::verifyProgram(rational, error) && !cr::verifyModuleMatchesProgram(rational, math, error),
        "valid sub cannot replace an authenticated div");

  auto lifted = p;
  auto &chain = lifted.regions.front().body;
  chain[3].lhs = 1;
  chain[4] = publish(13, 1);
  auto dense = cr::buildModule(lifted, context);
  check(dense && cr::verifyModuleMatchesProgram(lifted, *dense.module, error),
        "dense chained state pairing: " + dense.error);
  if (!dense) return;
  auto module = *dense.module;
  auto text = cr::printModule(module);
  auto again = mlir::parseSourceString<mlir::ModuleOp>(text, &context);
  check(again && cr::verifyModuleMatchesProgram(lifted, *again, error) &&
        text.find("ordered_state_recurrence_per_element") != std::string::npos,
        "dense iteration must preserve the pointwise contract");
  reject(lifted, module, [](mlir::ModuleOp c) {
    auto *outer = all(c, "iterate").back();
    outer->getResult(0).setType(mlir::RankedTensorType::get(
        {7, 3}, mlir::Float32Type::get(c.getContext())));
  }, "invented shape at a zero-trip dead result");
  reject(lifted, module, [&](mlir::ModuleOp c) {
    all(c, "iterate").back()->setAttr("obligations", op->getAttr("obligations"));
  }, "scalar obligations on a dense step");
  reject(lifted, module, [](mlir::ModuleOp c) {
    auto *outer = all(c, "iterate").front();
    outer->setOperand(3, outer->getOperand(2));
  }, "field substituted without replacing scalar-invariant obligations");
  checkFieldIteration(lifted, module);
}

// Both operators are valid with either RHS. Self-consistency therefore
// cannot substitute for pairing against the original semantic record.
void checkMapPairing(const cr::Program &p, mlir::ModuleOp original) {
  const auto count = all(original, "elementwise_binary").size();
  check(count == 2, "one tensor and one scalar RHS map per rank");
  for (std::size_t i = 0; i < count; ++i) {
    mlir::OwningOpRef<mlir::ModuleOp> changed = original.clone();
    auto *map = all(*changed, "elementwise_binary")[i];
    auto op = map->getAttrOfType<mlir::StringAttr>("elementwise").getValue();
    map->setAttr("elementwise", mlir::StringAttr::get(map->getContext(), op == "add" ? "mul" : "add"));
    std::string error;
    check(cr::verifyModule(*changed, error), "alternative dense arithmetic is well typed");
    check(!cr::verifyModuleMatchesProgram(p, *changed, error) &&
          error.find("does not match admitted source evidence") != std::string::npos,
          "a legal operation substitution must still fail exact source pairing");
  }
}
} // namespace

int main() {
  mlir::MLIRContext context;
  cr::registerDialects(context);
  checkIteration(context);
  checkWholeState(context);
  auto p = program();
  auto built = cr::buildModule(p, context);
  check(static_cast<bool>(built), "static RHS region builds: " + built.error);
  if (!built)
    return 1;
  std::string error;
  check(cr::verifyModuleMatchesProgram(p, *built.module, error), "synthetic record pairs, without authenticating source");
  auto printed = cr::printModule(*built.module);
  auto parsed = mlir::parseSourceString<mlir::ModuleOp>(printed, &context);
  check(parsed && cr::verifyModuleMatchesProgram(p, *parsed, error), "registered MLIR parse/print preserves exact pairing");
  check(all(*built.module, "check_gemm").size() == 2, "each GEMM has a retained checked-failure frontier");
  check(printed.find("all_resources_may_alias") != std::string::npos, "resource names never assert noalias");
  check(printed.find("preserve_live_immutable_values") != std::string::npos, "publication retains old-value preservation obligation");
  std::vector<matcore::mdslc::mlir_lowering::CpuRuntimeDispatchRecordV1> records(1);
  records[0].site_id = "must_be_cleared_on_rejection";
  check(!matcore::mdslc::mlir_lowering::lowerExplicitGemmToCpuRuntimeDispatchV1(
            *built.module, records, error) && records.empty() && !error.empty(),
        "actual legacy CPU lowerer rejects private admission and clears stale records");
  mlir::OwningOpRef<mlir::ModuleOp> forged = built.module->clone();
  (*forged)->removeAttr("mdsl_admission.authority");
  (*forged)->setAttr("mdsl.producer", mlir::StringAttr::get(&context, "clang-libtooling-v1"));
  (*forged)->setAttr("mdsl.capability", mlir::StringAttr::get(&context, "validated_cpu"));
  (*forged)->setAttr("mdsl.retry_safe", mlir::BoolAttr::get(&context, true));
  (*forged)->setAttr("mdsl.target", mlir::StringAttr::get(&context, "cpu"));
  records.emplace_back();
  check(!matcore::mdslc::mlir_lowering::lowerExplicitGemmToCpuRuntimeDispatchV1(
            *forged, records, error) && records.empty() && !error.empty(),
        "forged producer/target/retry labels cannot acquire actual CPU authority");

  auto lhs = p;
  lhs.regions[0].body[5].lhs = 3;
  lhs.regions[0].body[5].rhs = 4;
  auto lhsModule = cr::buildModule(lhs, context);
  check(lhsModule && cr::verifyModuleMatchesProgram(lhs, *lhsModule.module, error), "lhs carried value also builds");
  auto reassociate = p;
  reassociate.regions[0].body[2].numerical_profile = cr::NumericalProfile::ReassociateF32;
  auto reassociateModule = cr::buildModule(reassociate, context);
  check(reassociateModule && cr::verifyModuleMatchesProgram(reassociate, *reassociateModule.module, error),
        "within-GEMM reassociation is an explicit per-operation admission profile");
  auto oldValue = p;
  oldValue.regions[0].body[3].resource = 1;
  oldValue.regions[0].body[5].rhs = 1;
  oldValue.regions[0].body[4].read_extents[1] = literal(2);
  // A is 2x3, so D(2x2)*old A produces 2x3 after A's resource was published.
  auto oldModule = cr::buildModule(oldValue, context);
  check(oldModule && cr::verifyModuleMatchesProgram(oldValue, *oldModule.module, error), "old immutable value survives a publication to its possible backing resource");

  auto dynamic = p;
  dynamic.regions[0].body[0].read_extents[0] = {cr::Dimension::Kind::ShapeParameter, 0, 1};
  dynamic.regions[0].body[0].read_extents[1] = {cr::Dimension::Kind::ShapeParameter, 0, 3};
  dynamic.regions[0].body[1].read_extents[0] = {cr::Dimension::Kind::ShapeParameter, 0, 3};
  dynamic.regions[0].body[1].read_extents[1] = {cr::Dimension::Kind::ShapeParameter, 0, 2};
  dynamic.regions[0].body[4].read_extents[1] = {cr::Dimension::Kind::ValueRows, 0, 3};
  auto dynamicModule = cr::buildModule(dynamic, context);
  check(dynamicModule && cr::verifyModuleMatchesProgram(dynamic, *dynamicModule.module, error), "dynamic shape relationships and value-axis queries build without discharging checks");

  auto branched = p;
  auto branch = operation(cr::Operation::Kind::ShapeIf, 40);
  branch.condition_lhs = {cr::Dimension::Kind::ShapeParameter, 0, 1};
  branch.condition_rhs = literal(4);
  branch.comparison = cr::Comparison::Less;
  auto observation = operation(cr::Operation::Kind::Observe, 41);
  observation.resource = 3;
  branch.then_body = {publish(3, 3), observation};
  branch.else_body = {publish(3, 4)};
  branched.regions[0].body.insert(branched.regions[0].body.begin() + 4, branch);
  auto branchModule = cr::buildModule(branched, context);
  check(branchModule && cr::verifyModuleMatchesProgram(branched, *branchModule.module, error), "both shape branches retain ordered effects and conservative join");
  if (branchModule) {
    auto function = *branchModule.module->getOps<mlir::func::FuncOp>().begin();
    check(function.getArgument(5).getType().isSignlessInteger(64),
          "symbolic C++ unsigned-long-long extent retains all 64 bits, not target index");
    unsigned unsignedComparisons = 0;
    branchModule.module->walk([&](mlir::arith::CmpIOp cmp) {
      if (cmp.getPredicate() == mlir::arith::CmpIPredicate::ult &&
          cmp.getLhs().getType().isSignlessInteger(64))
        ++unsignedComparisons;
    });
    check(unsignedComparisons == 1, "runtime shape branch keeps unsigned comparison including high-bit values");
    reject(branched, *branchModule.module, [](mlir::ModuleOp m) {
      m.walk([&](mlir::arith::CmpIOp cmp) { cmp.setPredicate(mlir::arith::CmpIPredicate::slt); });
    }, "signed comparison cannot replace unsigned C++ shape semantics");
    reject(branched, *branchModule.module, [](mlir::ModuleOp m) {
      all(m, "shape_if")[0]->setAttr("then_epoch", mlir::StringAttr::get(m.getContext(), "entry"));
    }, "forged branch resource join");
    reject(branched, *branchModule.module, [](mlir::ModuleOp m) {
      auto *observe = all(m, "observe")[0];
      observe->getResult(0).replaceAllUsesWith(observe->getOperand(0));
      observe->erase();
    }, "dropped guaranteed observation", false);
  }

  reject(p, *built.module, [](mlir::ModuleOp m) {
    m->setAttr("mdsl_admission.authority", mlir::StringAttr::get(m.getContext(), "execution"));
  }, "forged execution authority");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    m->setAttr("mdsl_admission.aliasing", mlir::StringAttr::get(m.getContext(), "noalias"));
  }, "unproved resource disjointness");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    m->removeAttr("mdsl_admission.source_files");
  }, "missing source-file table");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *op = all(m, "read")[0];
    mlir::NamedAttrList source(op->getAttrOfType<mlir::DictionaryAttr>("source"));
    source.erase("file_id");
    op->setAttr("source", source.getDictionary(m.getContext()));
  }, "missing site file identity cannot fall back to main");
  for (const auto id : {0, 2})
    reject(p, *built.module, [=](mlir::ModuleOp m) {
      auto *op = all(m, "read")[0];
      mlir::NamedAttrList source(op->getAttrOfType<mlir::DictionaryAttr>("source"));
      source.set("file_id", mlir::IntegerAttr::get(mlir::IntegerType::get(m.getContext(), 64), id));
      op->setAttr("source", source.getDictionary(m.getContext()));
    }, "zero/unknown site file identity");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *op = all(m, "read")[0];
    mlir::NamedAttrList source(op->getAttrOfType<mlir::DictionaryAttr>("source"));
    source.set("offset", mlir::IntegerAttr::get(mlir::IntegerType::get(m.getContext(), 64), 100));
    op->setAttr("source", source.getDictionary(m.getContext()));
  }, "site range outside its indexed file");
  auto multiple_files = p;
  multiple_files.source_files.push_back({2, "a_math.h", std::string(64, 'c'), 100});
  multiple_files.source_files.push_back({3, "b_math.h", std::string(64, 'd'), 100});
  multiple_files.regions[0].body[2].site.file_id = 2;
  multiple_files.regions[0].body[2].helper_calls = {{20, 5, 2, 1, 1}};
  auto multiple_module = cr::buildModule(multiple_files, context);
  check(multiple_module && cr::verifyModuleMatchesProgram(multiple_files, *multiple_module.module, error),
        "explicit multi-file synthetic provenance builds without authenticating source");
  if (multiple_module) {
    mlir::OwningOpRef<mlir::ModuleOp> swapped = multiple_module.module->clone();
    for (auto *op : {all(*swapped, "check_gemm")[0], all(*swapped, "gemm")[0]}) {
      mlir::NamedAttrList source(op->getAttrOfType<mlir::DictionaryAttr>("source"));
      source.set("file_id", mlir::IntegerAttr::get(mlir::IntegerType::get(&context, 64), 3));
      op->setAttr("source", source.getDictionary(&context));
    }
    check(cr::verifyModule(*swapped, error), "same-offset different file is structurally representable");
    check(!cr::verifyModuleMatchesProgram(multiple_files, *swapped, error),
          "same-offset different-file origin cannot match the paired definition");
  }
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "read")[2]->setAttr("resource_epoch", mlir::StringAttr::get(m.getContext(), "entry"));
  }, "stale late-read epoch");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *read = all(m, "read")[2];
    read->setOperand(0, all(m, "begin")[0]->getResult(0));
  }, "read bypasses publication order");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "check_gemm")[1]->setAttr("evidence", mlir::StringAttr::get(m.getContext(), "discharged"));
  }, "invented guard discharge");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto guards = all(m, "check_gemm");
    guards[1]->setOperand(0, guards[0]->getResult(0));
  }, "second validation cannot bypass first publication and late read");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "publish")[0]->setAttr("failure", mlir::StringAttr::get(m.getContext(), "atomic_rollback"));
  }, "invented atomic publication");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "gemm")[1]->setAttr("cross_operation_reassociation", mlir::StringAttr::get(m.getContext(), "permitted"));
  }, "cross-GEMM numerical reassociation");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "gemm")[1]->setAttr("operation_boundary_rounding", mlir::StringAttr::get(m.getContext(), "f64"));
  }, "intermediate f32 rounding cannot disappear");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "gemm")[1]->setAttr("signed_zero", mlir::StringAttr::get(m.getContext(), "ignored"));
  }, "signed zero is not silently ignored");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "check_gemm")[0]->setAttr("fp_status_traps", mlir::StringAttr::get(m.getContext(), "discharged"));
  }, "FP status/trap adaptation is not proved by admission");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    for (auto *op : {all(m, "check_gemm")[0], all(m, "gemm")[0]}) {
      op->setAttr("numerical_profile", mlir::StringAttr::get(m.getContext(), "reassociate_f32"));
      op->setAttr("reduction_order", mlir::StringAttr::get(m.getContext(), "reassociation_permitted"));
      op->setAttr("multiply_add_contraction", mlir::StringAttr::get(m.getContext(), "permitted"));
    }
  }, "coherent numerical weakening still contradicts paired source", false);
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *r = all(m, "read")[0];
    r->getResult(0).setType(mlir::RankedTensorType::get({9, 3}, mlir::Float32Type::get(m.getContext())));
  }, "read cannot invent a tensor shape contradictory to explicit extent");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *g = all(m, "gemm")[1];
    auto operand = g->getOperand(1);
    g->setOperand(1, g->getOperand(2));
    g->setOperand(2, operand);
  }, "noncommuting GEMM operands swapped");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "gemm")[0]->setAttr("value_id", mlir::IntegerAttr::get(mlir::IntegerType::get(m.getContext(), 128), 3));
  }, "oversized identity metadata");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    m->setAttr("mdsl_admission.source_sha256", mlir::StringAttr::get(m.getContext(), std::string(64, 'c')));
  }, "different well-formed source identity", false);
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *read = all(m, "read")[2];
    read->setAttr("frontier", all(m, "read")[0]->getAttr("frontier"));
  }, "duplicate effect frontier cannot disguise resource state");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *read = all(m, "read")[0];
    read->setAttr("noalias", mlir::BoolAttr::get(m.getContext(), true));
  }, "extra noalias attribute is not evidence");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "read")[0]->setAttr("storage_view", mlir::StringAttr::get(m.getContext(), "arbitrary_strided_f32"));
  }, "read cannot invent a different resource layout");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    all(m, "publish")[0]->removeAttr("storage_view");
  }, "publication cannot lose its required destination view");
  reject(p, *built.module, [](mlir::ModuleOp m) {
    auto *begin = all(m, "begin")[0];
    mlir::OpBuilder b(begin);
    b.setInsertionPointAfter(begin);
    auto one = b.create<mlir::arith::ConstantIntOp>(b.getUnknownLoc(), 1, 64);
    auto zero = b.create<mlir::arith::ConstantIntOp>(b.getUnknownLoc(), 0, 64);
    b.create<mlir::arith::DivSIOp>(b.getUnknownLoc(), one, zero);
  }, "memory-free division UB cannot enter the closed vocabulary");

  modelReject(p, [](cr::Program &v) { v.regions[0].body[5].rhs = 999; }, "unknown value rejects");
  modelReject(p, [](cr::Program &v) { v.source_files.clear(); }, "missing source table rejects");
  modelReject(p, [](cr::Program &v) { v.source_files[0].id = 0; }, "zero file identity rejects");
  modelReject(p, [](cr::Program &v) { v.source_files[0].path = "different_main"; }, "main path cross-check rejects");
  modelReject(p, [](cr::Program &v) { v.source_files[0].sha256 = std::string(64, 'c'); }, "main digest cross-check rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].site.file_id = 0; }, "source site has no implicit main fallback");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].site.file_id = 2; }, "unknown source file rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].site.offset = 100; }, "site beyond its actual file size rejects");
  modelReject(p, [](cr::Program &v) {
    v.source_files.push_back({2, "header", std::string(64, 'c'), 100});
    v.source_files.push_back({3, "header", std::string(64, 'c'), 100});
  }, "duplicate source file path rejects");
  modelReject(p, [](cr::Program &v) {
    v.source_files.push_back({2, "z.h", std::string(64, 'c'), 100});
    v.source_files.push_back({3, "a.h", std::string(64, 'd'), 100});
  }, "nondeterministic extra-file ordering rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].resource = 999; }, "unknown resource rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[4].result = 1; }, "duplicate value identity rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].read_extents[1] = literal(4); }, "static contraction mismatch rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].read_extents[0] = literal(std::numeric_limits<std::uint64_t>::max()); }, "unrepresentable literal rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[0].read_extents[0] = literal(std::numeric_limits<std::int64_t>::max()); }, "static product overflow rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[2].numerical_profile = static_cast<cr::NumericalProfile>(99); }, "unknown numerical permission rejects");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[2].numerical_profile = cr::NumericalProfile::HostLibmF32; },
              "host libm is not an alternative GEMM permission");
  modelReject(p, [](cr::Program &v) { v.regions[0].body[3].result = 42; }, "publication cannot invent a value result");
  auto vector = p;
  auto &vr = vector.regions.front();
  const auto f32vec = cr::ValueType::tensor(cr::ElementType::F32, 1);
  vr.resources[1].type = vr.resources[2].type = f32vec;
  vr.body.resize(4);
  vr.body[1].read_extents = {literal(3)};
  vr.body[2].kind = cr::Operation::Kind::Gemv;
  check(cr::ValueType::scalar(cr::ElementType::F32) != cr::ValueType::tensor(cr::ElementType::F32, 0),
        "immediate scalar SSA is distinct from a zero-rank tensor");
  for (bool transpose : {false, true}) {
    auto v = vector;
    auto &ops = v.regions.front().body;
    ops[2].orientation = transpose ? cr::MatrixOrientation::Transpose : cr::MatrixOrientation::Normal;
    ops[1].read_extents[0] = literal(transpose ? 2 : 3);
    auto m = cr::buildModule(v, context);
    check(bool(m), "rectangular GEMV N/T witness verifies: " + m.error);
    if (!m) continue;
    auto product = all(*m.module, "gemv").front()->getResult(0);
    check(mlir::cast<mlir::RankedTensorType>(product.getType()).getShape() ==
              llvm::ArrayRef<std::int64_t>{transpose ? 3 : 2} &&
          all(*m.module, "check_gemv").size() == 1 && all(*m.module, "gemm").empty(),
          "GEMV has a rank-one result, orientation-specific extent and distinct guard");
    reject(v, *m.module, [&](mlir::ModuleOp m) {
      all(m, "check_gemv").front()->setAttr("matrix_orientation",
          mlir::StringAttr::get(&context, transpose ? "normal" : "transpose"));
    }, "GEMV check orientation must match math");
    reject(v, *m.module, [&](mlir::ModuleOp m) {
      auto fn = *m.getOps<mlir::func::FuncOp>().begin();
      fn.removeArgAttr(1, "mdsl_admission.resource_rank");
    }, "rank-one read cannot bind a rank-two capability");
    modelReject(v, [=](cr::Program &bad) { bad.regions[0].body[1].read_extents[0] = literal(transpose ? 3 : 2); },
                "GEMV static inner mismatch rejects");
  }
  auto scalar = vector;
  auto &sr = scalar.regions.front();
  sr.resources[0].type = f32vec;
  sr.resources[2].type = cr::ValueType::tensor(cr::ElementType::F32, 0);
  sr.scalar_parameters = {{10, "alpha", 8}};
  sr.body[0].read_extents = {literal(3)};
  sr.body[2].kind = cr::Operation::Kind::Dot;
  auto scale = gemm(4, 10, 3);
  scale.kind = cr::Operation::Kind::ScalarMul;
  auto bias = gemm(5, 4, 10);
  bias.kind = cr::Operation::Kind::ScalarAdd;
  sr.body.insert(sr.body.begin() + 3, {scale, bias});
  sr.body.back().kind = cr::Operation::Kind::PublishScalar;
  sr.body.back().lhs = 5;
  auto sm = cr::buildModule(scalar, context);
  check(bool(sm), "DOT, multiply and add produce checked f32 SSA: " + sm.error);
  if (sm) {
    auto m = *sm.module;
    for (llvm::StringRef attr : {"mdsl_admission.resource_id", "mdsl_admission.shape_id", "mdsl_admission.value_id"}) {
      reject(scalar, m, [&](mlir::ModuleOp changed) {
        auto fn = *changed.getOps<mlir::func::FuncOp>().begin();
        for (unsigned i=0; i<fn.getNumArguments(); ++i) {
          if (!fn.getArgAttr(i,attr)) continue;
          fn.setArgAttr(i,"mdsl_admission.source_parameter",
                        mlir::Builder(&context).getI64IntegerAttr(fn.getNumArguments()));
          break;
        }
      }, "distinct but out-of-range source ordinal for " + attr.str());
    }
    for (auto name : {"dot", "scalar_mul", "scalar_add"}) {
      auto *op = all(m, name).front();
      check(op->getNumResults() == 2 && op->getResult(0).getType().isF32(),
            "scalar math retains a true f32 value and order token");
    }
    reject(scalar, m, [](mlir::ModuleOp m) {
      all(m, "scalar_mul").front()->setOperand(1, all(m, "read").front()->getResult(0));
    }, "tensor cannot substitute for f32 multiply operand");
    reject(scalar, m, [](mlir::ModuleOp m) {
      all(m, "scalar_add").front()->setOperand(0, all(m, "dot").front()->getResult(1));
    }, "even a dead multiply retains its checked frontier");
    reject(scalar, m, [](mlir::ModuleOp m) {
      all(m, "publish_scalar").front()->setOperand(2, all(m, "read").front()->getResult(0));
    }, "rank-zero publication requires a real f32 SSA operand");
    reject(scalar, m, [](mlir::ModuleOp m) {
      auto fn = *m.getOps<mlir::func::FuncOp>().begin();
      fn.removeArgAttr(2, "mdsl_admission.resource_rank");
    }, "rank-zero destination cannot become a matrix");
    reject(scalar, m, [](mlir::ModuleOp m) {
      all(m, "dot").front()->removeAttr("obligations");
    }, "DOT shape and strict FP requirements cannot be discarded");
  }
  modelReject(scalar, [](auto &bad) { bad.regions[0].body[0].read_extents = {literal(2)}; },
              "known mismatched vector lengths reject DOT");
  {
    auto snapshots = scalar;
    auto snapshot = [](unsigned result, unsigned offset) {
      auto op = operation(cr::Operation::Kind::ReadScalar, offset);
      op.resource = 3;
      op.result = result;
      return op;
    };
    auto overwrite = operation(cr::Operation::Kind::PublishScalar, 21);
    overwrite.resource = 3;
    overwrite.lhs = 10;
    auto combine = bias;
    combine.lhs = 6;
    combine.rhs = 7;
    snapshots.regions[0].body = {sr.body.front(), snapshot(6, 20), overwrite, snapshot(7, 22),
                                 combine, sr.body.back(), snapshot(8, 23)};
    auto builtReads = cr::buildModule(snapshots, context);
    check(bool(builtReads), "scalar snapshot witness: " + builtReads.error);
    if (!builtReads) return 1;
    auto m = *builtReads.module;
    auto reads = all(m, "read_scalar");
    check(reads.size() == 3 && cr::verifyModuleMatchesProgram(snapshots, m, error),
          "scalar reads retain their own order tokens, including an unused read");
    if (reads.size() != 3) return 1;
    auto *publishFirst = all(m, "publish_scalar").front();
    check(reads[0]->getNumOperands() == 2 && reads[0]->getResult(0).getType().isF32() &&
          reads[0]->getResult(1) == publishFirst->getOperand(0) &&
          reads[1]->getOperand(0) == publishFirst->getResult(0) &&
          reads[1]->getAttr("resource_epoch") == publishFirst->getAttr("output_epoch") &&
          !reads[1]->hasAttr("numerical_profile") && reads[2]->getResult(0).use_empty(),
          "read is a checked bit snapshot at the current resource epoch, not arithmetic");
    reject(snapshots, m, [](mlir::ModuleOp m) {
      auto *read = all(m, "read_scalar").back();
      read->getResult(0).setType(mlir::RankedTensorType::get({}, mlir::Float32Type::get(m.getContext())));
    }, "scalar read cannot return a rank-zero tensor");
    reject(snapshots, m, [](mlir::ModuleOp m) {
      auto *read = all(m, "read_scalar").back();
      auto *vector = all(m, "read").front();
      read->setOperand(1, vector->getOperand(1));
      read->setAttr("resource_id", vector->getAttr("resource_id"));
    }, "matching resource identity alone does not authorize a vector as a scalar");
    reject(snapshots, m, [](mlir::ModuleOp m) {
      all(m, "read_scalar")[1]->setAttr("resource_epoch", mlir::StringAttr::get(m.getContext(), "entry"));
    }, "late scalar read cannot use the pre-publication epoch");
    reject(snapshots, m, [](mlir::ModuleOp m) {
      all(m, "read_scalar")[1]->setOperand(0, all(m, "read_scalar")[0]->getResult(1));
    }, "late scalar read cannot bypass publication");
    for (auto attr : {"read_semantics", "obligations"})
      reject(snapshots, m, [=](mlir::ModuleOp m) {
        all(m, "read_scalar").back()->setAttr(attr, all(m, "read").front()->getAttr(attr));
      }, "scalar snapshot cannot borrow the tensor read contract");
    reject(snapshots, m, [](mlir::ModuleOp m) {
      all(m, "read_scalar").back()->removeAttr("failure");
    }, "unused read retains failure attribution");
    mlir::OwningOpRef<mlir::ModuleOp> shortened = m.clone();
    auto *last = all(*shortened, "read_scalar").back();
    last->getResult(1).replaceAllUsesWith(last->getOperand(0));
    last->erase();
    check(cr::verifyModule(*shortened, error) && !cr::verifyModuleMatchesProgram(snapshots, *shortened, error),
          "an otherwise well-formed chain cannot omit an unused checked scalar read");
  }
  {
    using K = cr::Operation::Kind;
    auto mixed = scalar;
    auto &body = mixed.regions.front().body;
    auto sub = operation(K::ElementwiseBinary, 21);
    sub.result = 6; sub.lhs = 3; sub.rhs = 10; sub.elementwise = cr::ElementwiseKind::Sub;
    auto div = sub;
    div.result = 7; div.lhs = 6; div.elementwise = cr::ElementwiseKind::Div;
    auto root = operation(K::Sqrt, 23);
    root.result = 8; root.lhs = 7;
    auto exponential = operation(K::Exp, 24);
    exponential.result = 9; exponential.lhs = 8;
    exponential.numerical_profile = cr::NumericalProfile::HostLibmF32;
    auto tensorRoot = root;
    tensorRoot.result = 11; tensorRoot.lhs = 1;
    auto tensorExp = exponential;
    tensorExp.result = 12; tensorExp.lhs = 11;
    auto tensorDiv = div;
    tensorDiv.result = 13; tensorDiv.lhs = 12; tensorDiv.rhs = 9;
    body.insert(body.end()-1, {sub, div, root, exponential, tensorRoot, tensorExp, tensorDiv});
    body.back().lhs = 9;
    auto witness = cr::buildModule(mixed, context);
    check(witness && cr::verifyModuleMatchesProgram(mixed, *witness.module, error),
          "typed scalar operations compose with existing vector maps: " + witness.error);
    if (witness) {
      auto m = *witness.module;
      auto binaries = all(m, "elementwise_binary");
      auto *r = all(m, "sqrt").front(), *e = all(m, "exp").front();
      auto text = [&](const char *s) { return mlir::StringAttr::get(&context, s); };
      check(binaries.size() == 3 && binaries[0]->getAttr("elementwise") == text("sub") &&
            binaries[1]->getAttr("elementwise") == text("div") &&
            binaries[0]->getAttr("domain") == text("scalar") && binaries[1]->getAttr("domain") == text("scalar") &&
            binaries[2]->getAttr("domain") == text("all") && binaries[2]->getOperand(2) == e->getResult(0) &&
            !binaries[2]->getResult(0).getType().isF32(), "scalar arithmetic and vector-scalar maps stay distinct");
      auto *previous = all(m, "scalar_add").front();
      for (auto *op : {binaries[0], binaries[1], r, e}) {
        check(op->getOperand(0) == previous->getResult(1) && op->getResult(0).getType().isF32() &&
              op->getAttr("numerical_profile") == text(op == e ? "host_libm_f32" : "strict_f32") &&
              op->getAttr("operation_boundary_rounding") ==
                  text(op == e ? "host_expf_under_rne" : "f32_nearest_ties_even"),
              "typed f32 SSA retains the order and exact per-operation permission");
        previous = op;
      }
      check(r->getAttr("obligations") == all(m, "scalar_add").front()->getAttr("obligations") &&
            e->getAttr("obligations") != r->getAttr("obligations"),
            "no tensor allocation for scalar sqrt; exp retains host libm obligations");
      for (auto name : {"elementwise_binary", "sqrt", "exp"}) {
        reject(mixed, m, [&](mlir::ModuleOp c) {
          auto ops = all(c, name);
          ops.front()->setAttr("obligations", ops.back()->getAttr("obligations"));
        }, "scalar operation cannot borrow tensor allocation obligations");
        reject(mixed, m, [&](mlir::ModuleOp c) {
          all(c, name).front()->getResult(0).setType(mlir::RankedTensorType::get({}, mlir::Float32Type::get(&context)));
        }, "scalar result cannot become rank-zero storage");
        reject(mixed, m, [&](mlir::ModuleOp c) {
          all(c, name).front()->eraseOperand(1);
        }, "missing scalar input rejects before type queries");
      }
      reject(mixed, m, [&](mlir::ModuleOp c) {
        all(c, "elementwise_binary").front()->setAttr("domain", text("all"));
      }, "scalar subtraction cannot masquerade as a tensor map");
      reject(mixed, m, [](mlir::ModuleOp c) {
        all(c, "elementwise_binary").front()->setOperand(2, all(c, "read").front()->getResult(0));
      }, "scalar-tensor subtraction is not supported");
      for (const char *name : {"add", "mul"})
        reject(mixed, m, [&](mlir::ModuleOp c) {
          all(c, "elementwise_binary").front()->setAttr("elementwise", text(name));
        }, "dedicated scalar add and multiply have no alternate map encoding");
      reject(mixed, m, [](mlir::ModuleOp c) {
        auto *r = all(c, "sqrt").front(), *e = all(c, "exp").front();
        for (auto key : {"numerical_profile", "obligations", "operation_boundary_rounding"})
          e->setAttr(key, r->getAttr(key));
      }, "scalar exp must retain explicit libm and errno requirements");
    }
  }
  auto mapProgram = scalar;
  auto &maps = mapProgram.regions.front().body;
  maps[2].kind = cr::Operation::Kind::ElementwiseBinary;
  maps[3].kind = cr::Operation::Kind::ElementwiseBinary;
  maps[3].lhs = 3; maps[3].rhs = 10; maps[3].elementwise = cr::ElementwiseKind::Mul;
  maps[4].kind = cr::Operation::Kind::Sum; maps[4].rhs = 0;
  auto mapWitness = cr::buildModule(mapProgram, context);
  check(bool(mapWitness),"source-independent checked map/sum witness: "+mapWitness.error);
  if (mapWitness) {
    auto m=*mapWitness.module;
    checkMapPairing(mapProgram,m);
    auto vv=all(m,"elementwise_binary").front(), vs=all(m,"elementwise_binary").back();
    check(vv->getResult(0).getType() == vv->getOperand(1).getType() &&
          vv->getOperand(1).getType() == vv->getOperand(2).getType() && vs->getOperand(2).getType().isF32() &&
          all(m,"sum").front()->getResult(0).getType().isF32(),"map preserves rank and sum yields scalar SSA");
    reject(mapProgram,m,[](mlir::ModuleOp m) {
      auto v=all(m,"elementwise_binary");
      v.front()->setAttr("obligations",v.back()->getAttr("obligations"));
    },"vector-vector map cannot discard dynamic-length or allocation requirements");
    reject(mapProgram,m,[](mlir::ModuleOp m) {
      auto v=all(m,"elementwise_binary");
      v.back()->setOperand(1,v.back()->getOperand(2));
    },"map cannot infer a vector shape from a scalar lhs");
    reject(mapProgram,m,[&](mlir::ModuleOp m) {
      all(m,"elementwise_binary").front()->setAttr("domain",mlir::StringAttr::get(&context,"partial"));
    },"source map cannot gain a partial domain");
    reject(mapProgram,m,[&](mlir::ModuleOp m) {
      all(m,"sum").front()->setAttr("initial_accumulator",mlir::StringAttr::get(&context,"negative_zero_f32"));
    },"sum starts from positive zero");
    reject(mapProgram,m,[&](mlir::ModuleOp m) {
      all(m,"sum").front()->setAttr("reduction_order",mlir::StringAttr::get(&context,"unordered"));
    },"sum cannot become an unordered reduction");
  }
  modelReject(mapProgram,[](auto &p) { p.regions[0].body[1].read_extents = {literal(2)}; },
              "vector-vector known unequal lengths reject");
  auto matrix = mapProgram;
  auto &rm = matrix.regions.front();
  rm.resources[0].type=rm.resources[1].type=cr::ValueType::tensor(cr::ElementType::F32,2);
  rm.body[0].read_extents=rm.body[1].read_extents={literal(2),literal(3)};
  rm.body[2].rhs=10; rm.body[3].rhs=2;
  auto matrixWitness=cr::buildModule(matrix,context);
  check(bool(matrixWitness),"legacy matrix shares map/sum witness: "+matrixWitness.error);
  if (matrixWitness) {
    auto m=*matrixWitness.module;
    checkMapPairing(matrix,m);
    auto maps=all(m,"elementwise_binary");
    check(maps.size()==2 && maps.front()->getOperand(2).getType().isF32() &&
          maps.back()->getOperand(1).getType()==maps.back()->getOperand(2).getType() &&
          mlir::cast<mlir::RankedTensorType>(maps.front()->getResult(0).getType()).getShape()==
              llvm::ArrayRef<int64_t>{2,3} && all(m,"sum").front()->getResult(0).getType().isF32(),
          "matrix add lifts a scalar; multiply retains both matrix axes");
    reject(matrix,m,[&](mlir::ModuleOp c) {
      all(c,"sum").front()->setAttr("reduction_order",mlir::StringAttr::get(&context,"increasing_axis0"));
    },"matrix sum cannot replace row-major all-axis order with vector reduction");
    reject(matrix,m,[](mlir::ModuleOp c) {auto maps=all(c,"elementwise_binary");
      maps.back()->setAttr("obligations",maps.front()->getAttr("obligations"));
    },"matrix product requires both logical extents equal, not the scalar projection law");
  }
  auto rank3 = mapProgram;
  auto &r3 = rank3.regions.front();
  r3.resources[0].type = r3.resources[1].type = cr::ValueType::tensor(cr::ElementType::F32,3);
  r3.body[0].read_extents = r3.body[1].read_extents = {literal(2),literal(3),literal(4)};
  auto r3Witness = cr::buildModule(rank3,context);
  check(bool(r3Witness),"all axes survive neutral-to-witness derivation: "+r3Witness.error);
  if (r3Witness) {
    auto m=*r3Witness.module;
    checkMapPairing(rank3,m);
    auto maps=all(m,"elementwise_binary");
    check(maps.size()==2 && maps.back()->getOperand(2).getType().isF32() &&
          maps.front()->getResult(0).getType()==maps.back()->getResult(0).getType() &&
          mlir::cast<mlir::RankedTensorType>(maps.front()->getResult(0).getType()).getShape() ==
              llvm::ArrayRef<std::int64_t>{2,3,4} && all(m,"sum").front()->getResult(0).getType().isF32(),
          "rank-three map preserves logical axes; ordered all-axis reduction yields scalar SSA");
    reject(rank3,m,[&](mlir::ModuleOp c) {
      all(c,"sum").front()->setAttr("reduction_order",mlir::StringAttr::get(&context,"increasing_axis0"));
    },"rank-one iteration order is not the all-axis contract");
    if (mapWitness) reject(rank3,m,[&](mlir::ModuleOp c) {
      all(c,"elementwise_binary").front()->setAttr("obligations",
          all(*mapWitness.module,"elementwise_binary").front()->getAttr("obligations"));
    },"equal vector length cannot discharge per-axis agreement");
    reject(rank3,m,[](mlir::ModuleOp c) {
      auto maps=all(c,"elementwise_binary");
      maps.back()->setAttr("obligations",maps.front()->getAttr("obligations"));
    },"rank-three scalar projection cannot borrow tensor-pair obligations");
    reject(rank3,m,[&](mlir::ModuleOp c) {
      all(c,"elementwise_binary").front()->setAttr("elementwise",mlir::StringAttr::get(&context,"unsupported"));
    },"an unsupported dense operation fails standalone witness verification");
  }
  {
    using K = cr::Operation::Kind;
    auto general = program();
    auto &region = general.regions.front();
    region.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 4);
    auto x = read(1, 1, 2, 3);
    x.read_extents = {literal(2), literal(3), literal(4), literal(5)};
    auto y = read(2, 2, 3, 4);
    auto broadcast = operation(K::Broadcast, 3);
    broadcast.lhs = 2; broadcast.rhs = 1; broadcast.result = 3; broadcast.axis = 1;
    auto product = operation(K::Contract, 4);
    product.lhs = 3; product.rhs = 2; product.result = 4; product.axis = 2; product.axis2 = 1;
    auto part = operation(K::ReduceAxis, 5);
    part.lhs = 4; part.result = 5; part.axis = 1;
    auto root = operation(K::Sqrt, 6);
    root.lhs = 5; root.result = 6;
    auto peak = operation(K::MaxAxis, 7);
    peak.lhs = 6; peak.result = 7; peak.axis = 1;
    auto exponential = operation(K::Exp, 8);
    exponential.lhs = 7; exponential.result = 8;
    exponential.numerical_profile = cr::NumericalProfile::HostLibmF32;
    auto full = operation(K::Max, 9);
    full.lhs = 8; full.result = 9;
    region.body = {x, y, broadcast, product, part, root, peak, exponential, full};
    auto witness = cr::buildModule(general, context);
    check(witness && cr::verifyModuleMatchesProgram(general, *witness.module, error),
          "explicit ranked arithmetic pairs without execution authority: " + witness.error);
    if (witness) {
      auto m = *witness.module;
      auto *contract = all(m, "contract").front();
      auto *sumAxis = all(m, "sum_axis").front();
      check(mlir::cast<mlir::RankedTensorType>(contract->getResult(0).getType()).getShape() ==
                llvm::ArrayRef<std::int64_t>{2,3,5,3} &&
            mlir::cast<mlir::RankedTensorType>(sumAxis->getResult(0).getType()).getShape() ==
                llvm::ArrayRef<std::int64_t>{2,5,3} &&
            sumAxis->getAttrOfType<mlir::StringAttr>("reduction_order").getValue() == "increasing_selected_axis",
            "contraction concatenates free axes; axis reduction keeps all remaining extents");
      auto axis = mlir::Builder(&context).getI64IntegerAttr(0);
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "broadcast").front()->setAttr("axis", axis);
      }, "projected dimensions must match even when destination shape is unchanged");
      reject(general, m, [](mlir::ModuleOp c) {
        all(c, "contract").front()->removeAttr("axis2");
      }, "both contraction axes are mandatory");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "contract").front()->setAttr("axis2", axis);
      }, "incompatible contraction cannot be inferred by matching result rank");
      reject(general, m, [](mlir::ModuleOp c) {
        all(c, "contract").front()->removeAttr("initial_accumulator");
      }, "contraction requires its positive-zero seed");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "sum_axis").front()->setAttr("axis", axis);
      }, "reduction cannot drop another dimension");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "sum_axis").front()->setAttr("reduction_order", contract->getAttr("reduction_order"));
      }, "axis reduction requires its increasing order");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "sqrt").front()->setAttr("axis", axis);
      }, "axis metadata cannot appear on square root");
      auto *maximum = all(m, "max").front();
      auto *maxAxis = all(m, "max_axis").front();
      auto *exp = all(m, "exp").front();
      const auto text = [&](const char *s) { return mlir::StringAttr::get(&context, s); };
      check(maximum->getResult(0).getType().isF32() &&
            maximum->getAttr("initial_accumulator") == text("negative_infinity_f32") &&
            maximum->getAttr("special_values") == text("maximumf_propagate_nan") &&
            maximum->getAttr("signed_zero") == text("positive_zero_wins_tie") &&
            maximum->getAttr("reduction_order") == text("lexicographic_increasing_axes_last_fastest") &&
            maxAxis->getAttr("reduction_order") == text("increasing_selected_axis") &&
            maxAxis->getResult(0).getType() == exp->getResult(0).getType() &&
            mlir::cast<mlir::RankedTensorType>(maxAxis->getResult(0).getType()).getShape() ==
                llvm::ArrayRef<std::int64_t>{2,3} &&
            exp->getAttr("numerical_profile") == text("host_libm_f32") &&
            exp->getAttr("operation_boundary_rounding") == text("host_expf_under_rne") &&
            cr::printModule(m).find("errno_preservation") != std::string::npos,
            "ordered maximum identities and isolated host expf obligations");
      for (const char *kind : {"max", "max_axis"}) {
        for (const char *key : {"initial_accumulator", "special_values", "signed_zero"})
          reject(general, m, [&](mlir::ModuleOp c) {
            all(c, kind).front()->setAttr(key, sumAxis->getAttr(key));
          }, std::string(kind) + " cannot borrow sum's " + key);
      }
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "max_axis").front()->setAttr("axis", axis);
      }, "maximum must drop its precise selected axis");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "max").front()->setAttr("reduction_order", maxAxis->getAttr("reduction_order"));
      }, "full maximum cannot borrow a single-axis order");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "exp").front()->setAttr("multiply_add_contraction", text("permitted"));
      }, "host libm grants no contraction permission");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "exp").front()->setAttr("obligations", all(c, "sqrt").front()->getAttr("obligations"));
      }, "exp cannot discard errno and host expf obligations");
      // Exchange the entire profile-specific contract, not just the tag.
      for (const char *kind : {"sqrt", "exp"})
        reject(general, m, [&](mlir::ModuleOp c) {
          auto *other = kind == llvm::StringRef("exp") ? all(c, "sqrt").front() : all(c, "exp").front();
          for (const char *key : {"numerical_profile", "operation_boundary_rounding", "obligations"})
            all(c, kind).front()->setAttr(key, other->getAttr(key));
        }, std::string(kind) + " rejects the wrong unary contract");
      reject(general, m, [&](mlir::ModuleOp c) {
        all(c, "broadcast").front()->setAttr("obligations", contract->getAttr("obligations"));
      }, "projection cannot borrow contraction obligations");
      reject(general, m, [&](mlir::ModuleOp c) {
        auto fn = *c.getOps<mlir::func::FuncOp>().begin();
        fn.setArgAttr(0, "mdsl_admission.resource_rank", mlir::Builder(&context).getI64IntegerAttr(9));
      }, "unsupported resource rank is not a witness");
    }
  }
  {
    using K = cr::Operation::Kind;
    auto structural = program();
    auto &region = structural.regions.front();
    region.resources[0].type = cr::ValueType::tensor(cr::ElementType::F32, 3);
    auto x = read(1, 1, 2, 3);
    x.read_extents.push_back(literal(4));
    auto swap = operation(K::SwapAxes, 5);
    swap.lhs = 1; swap.result = 5; swap.axis = 2; swap.axis2 = 0;
    auto reshape = operation(K::ReshapeLike, 6);
    reshape.lhs = 5; reshape.rhs = 2; reshape.result = 6;
    region.body = {x, read(2,2,8,3), read(3,3,8,3), read(4,4,7,3), swap, reshape, publish(6,5)};
    auto witness = cr::buildModule(structural, context);
    check(witness && cr::verifyModuleMatchesProgram(structural, *witness.module, error),
          "structural tensor operations pair with their original witness: " + witness.error);
    if (witness) {
      auto m = *witness.module;
      auto *a = all(m, "swap_axes").front();
      auto *b = all(m, "reshape_like").front();
      auto reads = all(m, "read");
      const auto text = [&](const char *s) { return mlir::StringAttr::get(&context, s); };
      check(a->getNumOperands() == 2 && b->getNumOperands() == 3 &&
            b->getOperand(0) == a->getResult(1) && b->getOperand(1) == a->getResult(0) &&
            b->getOperand(2) == reads[1]->getResult(0) &&
            mlir::cast<mlir::RankedTensorType>(a->getResult(0).getType()).getShape() ==
                llvm::ArrayRef<std::int64_t>{4,3,2} &&
            b->getResult(0).getType() == reads[1]->getResult(0).getType() &&
            cr::printModule(m).find("rhs_shape_only") != std::string::npos &&
            cr::printModule(m).find("preserve_row_major_sequence") != std::string::npos,
            "exchange changes dimensions and reshape keeps the ordered shape dependency");
      for (const char *kind : {"swap_axes", "reshape_like"}) {
        auto *op = all(m, kind).front();
        check(op->getAttr("operation_boundary_rounding") == text("none") &&
              op->getAttr("signed_zero") == text("preserved") && op->getAttr("nan_payload") == text("preserved") &&
              op->getAttr("numerical_profile") == text("strict_f32"),
              std::string(kind) + " preserves f32 representations without arithmetic");
        for (const auto *key : {"signed_zero", "nan_payload", "operation_boundary_rounding", "numerical_profile"})
          reject(structural, m, [&](mlir::ModuleOp c) {
            all(c, kind).front()->setAttr(key, text("unspecified"));
          }, std::string(kind) + " cannot discard " + key);
      }
      reject(structural, m, [](mlir::ModuleOp c) {
        all(c, "swap_axes").front()->removeAttr("axis2");
      }, "an axis with value zero is still mandatory");
      reject(structural, m, [](mlir::ModuleOp c) {
        auto *op = all(c, "swap_axes").front();
        op->setAttr("axis", op->getAttr("axis2"));
      }, "identity exchange is forbidden");
      reject(structural, m, [](mlir::ModuleOp c) {
        auto *op = all(c, "swap_axes").front();
        op->getResult(0).setType(op->getOperand(1).getType());
      }, "exchange cannot keep the unswapped nonsquare shape");
      reject(structural, m, [](mlir::ModuleOp c) {
        all(c, "reshape_like").front()->setAttr("axis", all(c, "swap_axes").front()->getAttr("axis"));
      }, "reshape admits no extra axis");
      reject(structural, m, [](mlir::ModuleOp c) {
        all(c, "reshape_like").front()->setAttr("obligations", all(c, "swap_axes").front()->getAttr("obligations"));
      }, "reshape cannot discard its flat-count comparison");
      reject(structural, m, [](mlir::ModuleOp c) {
        auto *op = all(c, "reshape_like").front();
        auto smaller = all(c, "read")[3]->getResult(0);
        op->setOperand(2, smaller);
        op->getResult(0).setType(smaller.getType());
      }, "reshape cannot invent a smaller tensor even when result and target match");
      reject(structural, m, [](mlir::ModuleOp c) {
        all(c, "reshape_like").front()->setOperand(2, all(c, "read")[2]->getResult(0));
      }, "same-shape substitution still loses the authenticated RHS identity", false);
    }
  }
  {
    using C = cr::Comparison;
    auto selection = program();
    auto &body = selection.regions.front().body;
    body = {read(1,1,2,3), read(2,2,2,3), read(3,3,2,3), read(4,4,2,3), read(5,5,3,2)};
    for (auto cmp : {C::Less, C::LessEqual, C::Equal, C::NotEqual, C::Greater, C::GreaterEqual}) {
      auto op = operation(cr::Operation::Kind::SelectCmp, body.size() + 1);
      op.result = body.size() + 1; op.lhs = 1; op.rhs = 2;
      op.on_true = 3; op.on_false = 4; op.comparison = cmp;
      body.push_back(op);
    }
    auto witness = cr::buildModule(selection, context);
    check(witness && cr::verifyModuleMatchesProgram(selection, *witness.module, error),
          "eager selection pairs with the neutral model: " + witness.error);
    if (witness) {
      auto m = *witness.module;
      auto reads = all(m, "read");
      auto choices = all(m, "select_cmp");
      const auto text = [&](const char *s) { return mlir::StringAttr::get(&context, s); };
      const auto printed = cr::printModule(m);
      check(choices.size() == 6 && all(m, "shape_if").empty() &&
            printed.find("eager_operands") != std::string::npos &&
            printed.find("all_four_shapes_equal") != std::string::npos &&
            printed.find("preserve_selected_f32_object_representation") != std::string::npos,
            "selection has no branch and retains all eager shape and representation obligations");
      unsigned i = 0;
      mlir::Value order = reads.back()->getResult(1);
      for (auto pred : {"olt", "ole", "oeq", "une", "ogt", "oge"}) {
        auto *op = choices[i++];
        check(op->getNumOperands() == 5 && op->getOperand(0) == order &&
              op->getOperand(1) == reads[0]->getResult(0) && op->getOperand(2) == reads[1]->getResult(0) &&
              op->getOperand(3) == reads[2]->getResult(0) && op->getOperand(4) == reads[3]->getResult(0) &&
              op->getNumResults() == 2 && op->getResult(0).getType() == op->getOperand(1).getType() &&
              op->getAttr("predicate") == text(pred) && op->getAttr("domain") == text("all") &&
              op->getAttr("numerical_profile") == text("strict_f32") &&
              op->getAttr("operation_boundary_rounding") == text("none") &&
              op->getAttr("nan_payload") == text("preserved") && op->getAttr("signed_zero") == text("preserved"),
              std::string("exact eager comparison and selected f32 bits: ") + pred);
        order = op->getResult(1);
      }
      for (unsigned edge = 1; edge <= 4; ++edge) {
        reject(selection, m, [&](mlir::ModuleOp c) {
          all(c, "select_cmp").front()->setOperand(edge, all(c, "read").back()->getResult(0));
        }, "every operand requires the exact same shape, not just element count");
        reject(selection, m, [&](mlir::ModuleOp c) {
          auto *op = all(c, "select_cmp").front();
          op->setOperand(edge, op->getOperand(edge % 4 + 1));
          check(cr::verifyModule(c, error), "same-shape alternate operand remains well formed");
        }, "changing an individual operand must break pairing", false);
      }
      reject(selection, m, [&](mlir::ModuleOp c) {
        all(c, "select_cmp").front()->setAttr("predicate", text("une"));
        check(cr::verifyModule(c, error), "another admitted predicate is well formed");
      }, "another legal predicate cannot replace the admitted predicate", false);
      for (auto pred : {"one", "ult", "ueq", "uno", "less"})
        reject(selection, m, [&](mlir::ModuleOp c) {
          all(c, "select_cmp").front()->setAttr("predicate", text(pred));
        }, "unadmitted or wrong unordered semantics rejected");
      for (auto key : {"predicate", "domain", "obligations", "nan_payload", "signed_zero", "numerical_profile"})
        reject(selection, m, [&](mlir::ModuleOp c) {
          all(c, "select_cmp").front()->removeAttr(key);
        }, std::string("select_cmp requires ") + key);
      reject(selection, m, [](mlir::ModuleOp c) {
        all(c, "select_cmp").front()->eraseOperand(4);
      }, "missing false operand rejected before access");
    }
  }
  auto conditionalEmpty=rank3;
  auto &only=conditionalEmpty.regions.front().body;
  only.resize(1);
  only[0].read_extents={{cr::Dimension::Kind::ShapeParameter,0,1},
                        literal(0x7fffffffffffffffULL),literal(0x7fffffffffffffffULL)};
  check(bool(cr::buildModule(conditionalEmpty,context)),
        "unchecked runtime product is not a static contradiction when its unknown axis may be zero");
  auto emptyVector = vector;
  emptyVector.regions[0].body[0].read_extents[1] = literal(0);
  emptyVector.regions[0].body[1].read_extents[0] = literal(0);
  check(bool(cr::buildModule(emptyVector, context)), "zero-reduction GEMV has legal nonempty result geometry");
  modelReject(vector, [](auto &bad) { bad.regions[0].resources[1].type = cr::ValueType::scalar(cr::ElementType::F32); },
              "scalar cannot substitute as an external resource");
  modelReject(vector, [](auto &bad) { bad.regions[0].resources[1].type.element = cr::ElementType::I1; },
              "predicate tensor cannot substitute for an f32 vector");
  modelReject(vector, [](auto &bad) { bad.regions[0].body[3].resource = 1; },
              "cannot publish tensor<1> result to a tensor<2> resource");
  modelReject(vector, [](auto &bad) { bad.regions[0].body[2].numerical_profile = cr::NumericalProfile::ReassociateF32; },
              "strict-only GEMV cannot acquire reassociation permission");
  auto dead = p;
  dead.regions[0].body.push_back(gemm(9, 4, 3));
  auto deadModule = cr::buildModule(dead, context);
  check(deadModule && all(*deadModule.module, "check_gemm").size() == 3,
        "dead mathematical result retains its ordered checked-failure frontier");
  if (deadModule) {
    reject(dead, *deadModule.module, [](mlir::ModuleOp m) {
      auto *g = all(m, "gemm").back();
      auto *guard = all(m, "check_gemm").back();
      g->erase();
      guard->getResult(0).replaceAllUsesWith(guard->getOperand(0));
      guard->erase();
    }, "dead-value elimination cannot erase source-required failure", false);
  }
  modelReject(branched, [](cr::Program &v) {
    v.regions[0].body[4].then_body.push_back(read(90, 1, 2, 2));
    v.regions[0].body[6].lhs = 90;
  }, "branch-local value cannot escape through host-like mutable binding");

  std::cout << checks << " checks, " << failures << " failures\n";
  return failures ? 1 : 0;
}
