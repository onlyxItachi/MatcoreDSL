// Adapter tests only. Strong doubles check invocation and damage unissued
// scratch deliberately. This file neither implements nor qualifies real math.
#include "closed_host_v1.h"
#include "StrictTensorSpec.h"
#include "../support/closed_fp_fixture.h"

#include <bit>
#include <cerrno>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <type_traits>

namespace h = matcore::mdslc::runtime::closed_host_v1;
using h::Code;
using h::Session;
using h::Value;
using h::bridgedFusionSpec;
using h::projectedFusionSpec;
using h::tensorSpec;
using Op = h::TensorOp;
using I = h::Implementation;
using U = std::uint64_t;
using Loan = h::ReadLoanV1;
using Input = h::TensorInputV1;
static_assert(!std::is_copy_constructible_v<Loan> && !std::is_move_constructible_v<Loan> &&
              !std::is_convertible_v<Loan, Value> && std::is_trivially_destructible_v<Loan>);
static_assert(std::is_trivially_copyable_v<Input> && !std::is_convertible_v<Input, Value>);
constexpr auto forced = h::Candidate::generated_strict;
static_assert(tensorSpec(Op::Contract, 4, 3, 2, 1) == 0x010203040aULL);
static_assert(tensorSpec(Op::SwapAxes, 6, 0, 1, 4) == 0x040100060dULL);
static_assert(tensorSpec(Op::ReshapeLike, 6, 2) == 0x02060eULL);
static_assert(tensorSpec(Op::SelectCmp, 4, 4, 5) == 0x0504040fULL);
static_assert(tensorSpec(Op::Div, 4, 2, 1, 128) == 0x8001020404ULL);
static_assert(h::TensorSignature(tensorSpec(Op::Div, 8, 1, 7, 128)).projected());
static_assert(!h::TensorSignature(tensorSpec(Op::Div, 8, 8)).projected());
static_assert(tensorSpec(Op::ScalarSub, 0) == 16 && tensorSpec(Op::ScalarDiv, 0) == 17 &&
              tensorSpec(Op::ScalarSqrt, 0) == 18 && tensorSpec(Op::ScalarExp, 0) == 19);
static_assert(tensorSpec(Op::ScalarIterate, 0) == 28 && tensorSpec(Op::TensorIterate, 8) == 0x081D);
static_assert(tensorSpec(Op::TensorIterate, 4, 4) == 0x04041D);
static_assert(tensorSpec(Op::ContractIterate, 8, 2, 1, 1) == 0x010102081EULL);
static_assert(tensorSpec(Op::SlicedContractIterate, 8, 2, 1, 1) == 0x010102081FULL);
static_assert(h::TensorSignature(0x010102081FULL).slicedContractIterationValid());
static_assert(!h::TensorSignature(0x010102081EULL).slicedContractIterationValid());
static_assert(!tensorSpec(Op::Add, 257)); // no spill into the next byte
static_assert(tensorSpec(Op::MappedSum, 1, 1, 0, U(Op::Mul)) == 0x0200010114ULL);
static_assert(tensorSpec(Op::MappedSumAxis, 8, 8, 7, U(Op::Div)) == 0x0407080815ULL);
static_assert(tensorSpec(Op::MapPair, 8, 8, U(Op::Sub), U(Op::Div)) == 0x0403080816ULL);
static_assert(projectedFusionSpec(0x0403080816ULL, 3, 5) == 0x050403030817ULL);
static_assert(projectedFusionSpec(0x0200080814ULL, 1, 7) == 0x070200010818ULL);
static_assert(projectedFusionSpec(0x0407080815ULL, 2, 0) == 0x0407020819ULL);
static_assert(bridgedFusionSpec(0x0200080814ULL, 1, 7) == 0x0107020008081aULL);
static_assert(bridgedFusionSpec(0x0407080815ULL, 3, 5) == 0x0305040708081bULL);

static void check(bool value, const char *why) {
  if (!value) { std::fprintf(stderr, "FAIL: %s\n", why); std::abort(); }
}

static Value snapshot(std::initializer_list<U> dims, float *data = nullptr) {
  Session s;
  Value x;
  h::RankedResourceView view{data, dims.size(), dims.begin(), data ? 24u : 0u};
  check(bool(s.readRanked(1, view, view.rank, view.extents, x)), "immutable snapshot");
  return x;
}

static void loanGuards(float *data) {
  // Competing failures: same ordered checks as a snapshot, through the
  // descriptor-rank split. No failed loan consumes an allocation opportunity.
  auto ranked = [](h::RankedResourceView view, U rank, const U *dims, Code code) {
    Session s({forced}), control({forced});
    Value value;
    Loan loan;
    const auto status = s.borrowRanked(3, view, rank, dims, loan);
    check(status.code == code && status.failed_frontier == 3 && !status.completed_frontier &&
          control.readRanked(3, view, rank, dims, value).code == code &&
          !s.allocationAttemptsForTesting() && !s.complete(4), "ranked loan guard precedence");
  };
  const U dims[] = {1, 2, 3}, mismatch[] = {1, 2, 4}, overflow[] = {0, UINT64_MAX, 1};
  ranked({}, 3, overflow, Code::extent_overflow);
  ranked({}, 3, nullptr, Code::invalid_view);
  ranked({}, 3, dims, Code::shape_mismatch);
  ranked({nullptr, 3}, 3, dims, Code::invalid_view);
  ranked({nullptr, 3, mismatch, 0, h::Access(9)}, 3, dims, Code::shape_mismatch);
  ranked({nullptr, 3, dims, 0, h::Access::read_only, h::DType(9)}, 3, dims, Code::invalid_view);
  ranked({nullptr, 3, dims, 5}, 3, dims, Code::insufficient_capacity);
  ranked({nullptr, 3, dims, 6}, 3, dims, Code::invalid_view);
  auto matrix = [](h::ResourceView view, U m, U n, Code code) {
    Session s({forced}), control({forced});
    Value value;
    Loan loan;
    check(s.borrow(3, view, m, n, loan).code == code && s.status().failed_frontier == 3 &&
          control.read(3, view, m, n, value).code == code && !s.allocationAttemptsForTesting(),
          "matrix loan guard precedence");
  };
  matrix({}, INT64_MAX, 2, Code::extent_overflow);
  matrix({nullptr, 1, 2, 0, h::Access(9)}, 1, 3, Code::shape_mismatch);
  matrix({nullptr, 1, 3, 0, h::Access(9)}, 1, 3, Code::invalid_view);
  matrix({nullptr, 1, 3, 2}, 1, 3, Code::insufficient_capacity);
  matrix({nullptr, 1, 3, 3}, 1, 3, Code::invalid_view);
  Session zero({forced}), high({forced}), wrong, invalid({forced});
  Loan loan;
  float scalar = 5;
  check(zero.borrowRanked(1, {data, 0, nullptr, 1}, 0, nullptr, loan).code == Code::invalid_value &&
        high.borrowRanked(1, {}, 9, nullptr, loan).code == Code::invalid_value &&
        wrong.borrow(1, {data, 1, 3, 3}, 1, 3, loan).code == Code::candidate_incompatible &&
        invalid.strictTensorInputs(1, tensorSpec(Op::Sum, 1), Input{&loan}, {}, 0,
                                   nullptr, &scalar).code == Code::invalid_value && scalar == 5,
        "loan rank, candidate and initialized slot required");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  Session unavailable({forced});
  check(unavailable.borrow(1, {nullptr, 0, 3}, 0, 3, loan).code == Code::candidate_unavailable,
        "no stock loan, including empty storage");
#endif
}

static void refusals(const Value &x, const Value &empty, float *data) {
  const auto other = snapshot({1, 3, 2, 2}, data);
  const auto m = snapshot({1, 3}, data);
  const auto badEmpty = snapshot({0, INT64_MAX, 1});
  const auto rankZero = snapshot({}, data);
  Value out = x, invalid;
  float scalar = 177;
  auto reject = [&](U spec, const Value &a, const Value *b, Code code = Code::invalid_value) {
    Session s({forced});
    check(s.strictTensor(5, spec, a, b, 0, &out, nullptr).code == code &&
          s.status().failed_frontier == 5 && !s.candidateReport().value_issued &&
          !s.candidateReport().invocation_attempted && !s.allocationAttemptsForTesting() &&
          out.data() == x.data(), "invalid signature, operand or shape refused before allocation");
  };
  reject(0, x, nullptr);
  reject(0xff04, x, nullptr);
  reject(tensorSpec(Op::Sub, 4) | (U{1} << 40), x, nullptr);
  reject(tensorSpec(Op::Mul, 9), x, nullptr);
  reject(tensorSpec(Op::Mul, 0), rankZero, nullptr);
  reject(tensorSpec(Op::Mul, 4), rankZero, nullptr, Code::shape_mismatch);
  reject(tensorSpec(Op::Add, 4, 4), x, &invalid);
  reject(tensorSpec(Op::Add, 4, 4), x, nullptr);
  reject(tensorSpec(Op::Sqrt, 4), x, &x);
  reject(tensorSpec(Op::Sum, 4), x, nullptr);
  reject(tensorSpec(Op::SumAxis, 1), x, nullptr);
  reject(tensorSpec(Op::SumAxis, 4, 0, 4), x, nullptr);
  reject(tensorSpec(Op::Max, 4), x, nullptr);
  reject(tensorSpec(Op::MaxAxis, 1), x, nullptr);
  reject(tensorSpec(Op::MaxAxis, 4, 0, 4), x, nullptr);
  reject(tensorSpec(Op::Exp, 4, 4), x, &x);
  reject(tensorSpec(Op::Exp, 4, 0, 1), x, nullptr);
  reject(tensorSpec(Op::Contract, 1, 1), x, &x);
  reject(tensorSpec(Op::Contract, 6, 5), x, &x);
  reject(tensorSpec(Op::Contract, 4, 4, 0, 4), x, &x);
  reject(tensorSpec(Op::Contract, 4, 4, 1, 2), x, &x, Code::shape_mismatch);
  reject(tensorSpec(Op::Broadcast, 4, 4), x, &x);
  reject(tensorSpec(Op::Broadcast, 2, 4, 3), m, &x);
  reject(tensorSpec(Op::Broadcast, 2, 4, 1), m, &x, Code::shape_mismatch);
  reject(tensorSpec(Op::SwapAxes, 1, 0, 0, 1), x, nullptr);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 2, 2), x, nullptr);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 1, 4), x, nullptr);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 4, 1), x, nullptr);
  reject(tensorSpec(Op::SwapAxes, 4, 4, 1, 3), x, &x);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 1, 3), x, &x);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 1, 3) | (U{1} << 40), x, nullptr);
  reject(tensorSpec(Op::ReshapeLike, 4), x, nullptr);
  reject(tensorSpec(Op::ReshapeLike, 4, 4), x, nullptr);
  reject(tensorSpec(Op::ReshapeLike, 4, 9), x, &other);
  reject(tensorSpec(Op::ReshapeLike, 4, 4, 1), x, &other);
  reject(tensorSpec(Op::ReshapeLike, 4, 4, 0, 1), x, &other);
  reject(tensorSpec(Op::ReshapeLike, 4, 4), x, &rankZero, Code::shape_mismatch);
  reject(tensorSpec(Op::ReshapeLike, 4, 2), x, &m, Code::shape_mismatch);
  reject(tensorSpec(Op::ReshapeLike, 4, 3), x, &empty, Code::shape_mismatch);
  reject(tensorSpec(Op::ReshapeLike, 3, 4), empty, &x, Code::shape_mismatch);
  reject(tensorSpec(Op::Div, 4, 4), x, &other, Code::shape_mismatch);
  reject(tensorSpec(Op::Div, 3, 3), empty, &badEmpty, Code::shape_mismatch);
  Session badOut({forced}), missing({forced}), automatic({h::Candidate::automatic});
  check(badOut.strictTensor(1, tensorSpec(Op::Sum, 4), x, nullptr, 0, &out, &scalar).code ==
            Code::invalid_value && scalar == 177 && out.data() == x.data() &&
        missing.strictTensor(1, tensorSpec(Op::Add, 4), x, nullptr, 0, nullptr, nullptr).code ==
            Code::invalid_value, "exactly one matching output slot");
  check(automatic.strictTensor(1, tensorSpec(Op::Sum, 3), empty, nullptr, 0, nullptr, &scalar).code ==
            Code::candidate_incompatible && scalar == 177, "no automatic fallback for an empty sum");
  Session wrongProfile({forced});
  check(wrongProfile.scalarMul(1, 2, 3, h::Numeric::host_libm_f32, scalar).code ==
            Code::invalid_value && scalar == 177, "exp profile not a permission on ordinary math");
}

static void selectRefusals(const Value &x, const Value &empty, float *data) {
  const auto other = snapshot({1, 3, 2, 2}, data);
  const auto vector = snapshot({12}, data);
  const auto wrongEmpty = snapshot({0, INT64_MAX, 1});
  Value out = x, invalid;
  auto reject = [&](U spec, const Value &a, const Value *b, const Value *t, const Value *f,
                    Code code = Code::invalid_value, h::Candidate candidate = forced) {
    Session s({candidate});
    const auto status = s.strictTensor(5, spec, a, b, 0, &out, nullptr, t, f);
    check(status.code == code && status.failed_frontier == 5 && !status.completed_frontier &&
          !s.candidateReport().value_issued && !s.candidateReport().invocation_attempted &&
          !s.allocationAttemptsForTesting() && out.data() == x.data() && !s.complete(6),
          "invalid selection rejected before allocation, invocation or issuance");
  };
  constexpr U spec = tensorSpec(Op::SelectCmp, 4, 4), zero = tensorSpec(Op::SelectCmp, 3, 3, 3);
  for (auto bits : {tensorSpec(Op::SelectCmp, 4), tensorSpec(Op::SelectCmp, 4, 3),
                    tensorSpec(Op::SelectCmp, 4, 4, 6), tensorSpec(Op::SelectCmp, 4, 4, 0, 1),
                    spec | (U{1} << 40)})
    reject(bits, x, &x, &x, &x);
  reject(spec, x, nullptr, &x, &x);
  reject(spec, x, &x, nullptr, nullptr);
  reject(spec, x, &x, &x, nullptr);
  reject(spec, x, &x, nullptr, &x);
  reject(spec, x, &x, &invalid, &x);
  reject(spec, x, &x, &x, &invalid);
  reject(spec, x, &other, &x, &x, Code::shape_mismatch);
  for (auto *wrong : {&vector, &other}) {
    reject(spec, x, &x, wrong, &x, Code::shape_mismatch);
    reject(spec, x, &x, &x, wrong, Code::shape_mismatch);
  }
  reject(zero, empty, &empty, &wrongEmpty, &empty, Code::shape_mismatch);
  reject(zero, empty, &empty, &empty, &wrongEmpty, Code::shape_mismatch);
  reject(zero, empty, &empty, &empty, &empty, Code::candidate_incompatible, h::Candidate::automatic);
  reject(tensorSpec(Op::Add, 4, 4), x, &x, &x, &x);
  reject(tensorSpec(Op::ReshapeLike, 4, 4), x, &x, &x, nullptr);
  reject(tensorSpec(Op::Sqrt, 4), x, nullptr, nullptr, &x);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  reject(spec, x, &x, &x, &x, Code::candidate_unavailable);
  reject(zero, empty, &empty, &empty, &empty, Code::candidate_unavailable);
#endif
}

static void scalarRefusals(float *data) {
  auto reject = [](U spec, Code code = Code::invalid_value, h::Candidate candidate = forced) {
    Session s({candidate});
    float out = 93;
    const auto status = s.strictScalarMap(2, spec, 1, 2, out);
    check(status.code == code && status.failed_frontier == 2 && !status.completed_frontier &&
          !s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          !s.allocationAttemptsForTesting() && out == 93 && !s.complete(3),
          "scalar signature or candidate refused without invoking a leaf or changing the slot");
  };
  reject(0);
  reject(255);
  reject(tensorSpec(Op::Sub, 0));
  reject(tensorSpec(Op::Div, 4));
  reject(tensorSpec(Op::Sum, 1));
  reject(tensorSpec(Op::Exp, 1));
  const auto loop = tensorSpec(Op::ScalarIterate, 0);
  check(h::TensorSignature(loop).iterationValid() && !h::TensorSignature(loop).scalarValid() &&
        !h::TensorSignature(loop).valid(), "count is mandatory; no rank-zero view or simple map");
  reject(loop);
  for (unsigned bit : {8, 16, 24, 32, 40, 63})
    check(!h::TensorSignature(loop | (U{1} << bit)).iterationValid(), "no hidden recurrence fields");
  auto fail = [](U trips, Code expected, h::Candidate candidate = forced) {
    Session s({candidate});
    float published = 0, dst = -13;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "publish before count check");
    const auto status = s.strictIterate(2, 2, 3, trips, dst);
    check(status.code == expected && status.failed_frontier == 2 && status.completed_frontier == 1 &&
          status.completed_effect_frontier == 1 && !s.candidateReport().invocation_attempted &&
          !s.candidateReport().value_issued && !s.allocationAttemptsForTesting() && dst == -13 &&
          !s.publishScalar(3, dst, sink) && published == 42, "iteration refusal preserves prefix and result");
  };
  fail(U{1} << 63, Code::extent_overflow);
  fail(UINT64_MAX, Code::extent_overflow, h::Candidate::automatic);
  fail(0, Code::candidate_incompatible, h::Candidate::generated_reassociate);
  fail(1, Code::candidate_incompatible, h::Candidate::automatic);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  fail(0, Code::candidate_unavailable);
#endif
  auto zero = snapshot({}, data), x = snapshot({2}, data);
  for (auto op : {Op::ScalarSub, Op::ScalarDiv, Op::ScalarSqrt, Op::ScalarExp}) {
    const auto spec = tensorSpec(op, 0);
    check(h::TensorSignature(spec).scalarValid() && !h::TensorSignature(spec).valid(),
          "SSA scalar signature is disjoint from tensor signatures");
    for (unsigned bit : {8, 16, 24, 32, 40, 63}) reject(spec | (U{1} << bit));
    reject(spec, Code::candidate_incompatible, h::Candidate::automatic);
    reject(spec, Code::candidate_incompatible, h::Candidate::generated_reassociate);
    Session tensor({forced}), ranked({forced}), take({forced});
    Value out;
    check(tensor.strictTensor(1, spec, zero, nullptr, 3, &out, nullptr).code == Code::invalid_value &&
          ranked.strictTensor(1, tensorSpec(op, 1), x, nullptr, 3, &out, nullptr).code == Code::invalid_value &&
          take.consumeTensor(1, spec, x, nullptr, 3, out).code == Code::invalid_value &&
          x.valid() && !out.valid(), "scalar slots cannot be obtained via rank-zero or tensor APIs");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
    reject(spec, Code::candidate_unavailable);
#endif
  }
  Session injected({forced});
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                     h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  float out = 9;
  check(injected.strictScalarMap(1, tensorSpec(Op::ScalarDiv, 0), 1, 2, out).code ==
            Code::candidate_incompatible && out == 9, "callbacks cannot authorize scalar maps");
}

static void tensorIterationRefusals(const Value &x, const Value &empty, float *data) {
  for (U rank = 0; rank < 256; ++rank) {
    for (U rhs = 0; rhs < 256; ++rhs) {
      const h::TensorSignature sig(tensorSpec(Op::TensorIterate, rank, rhs));
      check(sig.tensorIterationValid() == (rank >= 1 && rank <= 8 && (!rhs || rhs == rank)) &&
            !sig.valid() && !sig.scalarValid() && !sig.iterationValid(),
            "counted ranks one through eight with scalar or equal-rank field only");
    }
  }
  constexpr U spec = tensorSpec(Op::TensorIterate, 4), zero = tensorSpec(Op::TensorIterate, 3);
  auto reject = [&](U tag, const Value &seed, U trips, Code code,
                    h::Candidate candidate = forced) {
    Session s({candidate});
    Value out = x;
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "publication before tensor iteration");
    const auto status = s.strictIterateTensor(2, tag, seed, 3, trips, out);
    const auto report = s.candidateReport();
    check(status.code == code && status.failed_frontier == 2 && status.completed_frontier == 1 &&
          status.completed_effect_frontier == 1 && report.frontier == 2 && report.code == code &&
          !report.invocation_attempted && !report.value_issued && !s.allocationAttemptsForTesting() &&
          out.data() == x.data() && !s.publishScalar(3, -1, sink) && published == 42,
          "invalid tensor iteration cannot allocate, issue a value or lose earlier effects");
  };
  for (unsigned bit = 16; bit < 64; ++bit)
    reject(spec | (U{1} << bit), x, 0, Code::invalid_value);
  reject(tensorSpec(Op::ScalarIterate, 0), x, 1, Code::invalid_value);
  reject(tensorSpec(Op::Add, 4), x, 1, Code::invalid_value);
  reject(spec, Value{}, 0, Code::invalid_value);
  reject(spec, snapshot({}, data), 1, Code::shape_mismatch);
  reject(spec, empty, 0, Code::shape_mismatch);
  reject(spec, x, U{1} << 63, Code::extent_overflow);
  reject(zero, empty, UINT64_MAX, Code::extent_overflow, h::Candidate::automatic);
  reject(zero, empty, U{1} << 63, Code::extent_overflow);
  reject(spec, x, 0, Code::candidate_incompatible, h::Candidate::generated_reassociate);
  reject(zero, empty, 1, Code::candidate_incompatible, h::Candidate::automatic);
  auto rejectInput = [&](Input seed, Code code) {
    Session s({forced});
    Value out = x;
    check(s.strictIterateTensorInput(1, spec, seed, 3, 0, out).code == code &&
          !s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          out.data() == x.data() && !s.allocationAttemptsForTesting() && !s.complete(2),
          "no unchecked seed or unavailable implementation even at zero trips");
  };
  Loan unissued;
  rejectInput({}, Code::invalid_value);
  rejectInput(Input{static_cast<const Loan *>(nullptr)}, Code::invalid_value);
  rejectInput(Input{&unissued}, Code::invalid_value);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  rejectInput(Input{&x}, Code::candidate_unavailable);
  reject(spec, x, 1, Code::candidate_unavailable);
  reject(spec, x, 0, Code::candidate_unavailable);
  reject(zero, empty, 1, Code::candidate_unavailable);
#endif
  Session same({forced}), injected({forced}), map({forced}), take({forced}), scalar({forced});
  Value input = snapshot({1, 2, 3, 2}, data), out;
  float slot = 17;
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                      h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  check(same.strictIterateTensor(1, spec, input, 3, 0, input).code == Code::invalid_value &&
        injected.strictIterateTensor(1, spec, input, 3, 1, out).code == Code::candidate_incompatible &&
        map.strictTensor(1, spec, input, nullptr, 3, &out, nullptr).code == Code::invalid_value &&
        take.consumeTensor(1, spec, input, nullptr, 3, out).code == Code::invalid_value &&
        scalar.strictScalarMap(1, spec, 1, 2, slot).code == Code::invalid_value &&
        input.valid() && input.data()[0] == 2 && !out.valid() && slot == 17,
        "no in-place, callback, count-less or scalar iteration route");
}

static void fieldIterationRefusals(const Value &x, const Value &empty, float *data) {
  constexpr U spec = tensorSpec(Op::TensorIterate, 4, 4), zero = tensorSpec(Op::TensorIterate, 3, 3);
  auto reject = [&](U tag, const Value &a, const Value &b, U count, Code code,
                    h::Candidate candidate = forced) {
    Session s({candidate});
    Value out = x;
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "publication before field iteration");
    const auto status = s.strictIterateTensorField(2, tag, a, b, count, out);
    check(status.code == code && status.failed_frontier == 2 && status.completed_frontier == 1 &&
          status.completed_effect_frontier == 1 && !s.strictIterateTensorField(3, spec, x, x, 1, out) &&
          s.candidateReport().frontier == 2 && s.candidateReport().code == code &&
          !s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          !s.allocationAttemptsForTesting() && out.data() == x.data() &&
          !s.publishScalar(4, -1, sink) && published == 42,
          "field refusal is sticky and retains the old slot and earlier effect");
  };
  for (unsigned bit = 24; bit < 64; ++bit)
    reject(spec | (U{1} << bit), x, x, 0, Code::invalid_value);
  reject(tensorSpec(Op::TensorIterate, 4), x, x, 0, Code::invalid_value);
  reject(tensorSpec(Op::TensorIterate, 4, 3), x, empty, 0, Code::invalid_value);
  reject(tensorSpec(Op::Add, 4, 4), x, x, 1, Code::invalid_value);
  reject(spec, {}, x, 0, Code::invalid_value);
  reject(spec, empty, {}, UINT64_MAX, Code::invalid_value);
  reject(spec, empty, x, 1, Code::shape_mismatch);
  reject(spec, x, empty, 0, Code::shape_mismatch);
  reject(spec, x, snapshot({1, 3, 2, 2}, data), 0, Code::shape_mismatch);
  reject(spec, x, snapshot({1, 2, 1, 2}, data), 1, Code::shape_mismatch);
  reject(zero, empty, snapshot({0, INT64_MAX, 1}), UINT64_MAX, Code::shape_mismatch);
  reject(tensorSpec(Op::TensorIterate, 8, 8), snapshot({0, 1, 1, 1, 1, 1, 1, 1}),
         snapshot({0, 1, 1, 1, 1, 1, 1, 2}), 0, Code::shape_mismatch);
  reject(spec, x, x, U{1} << 63, Code::extent_overflow);
  reject(zero, empty, empty, UINT64_MAX, Code::extent_overflow, h::Candidate::automatic);
  reject(spec, x, x, 0, Code::candidate_incompatible, h::Candidate::automatic);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  reject(spec, x, x, 0, Code::candidate_unavailable);
  reject(zero, empty, empty, 1, Code::candidate_unavailable);
#endif
  Session a({forced}), b({forced}), scalar({forced}), map({forced}), take({forced});
  Value v = snapshot({1, 2, 3, 2}, data), out;
  const auto *saved = v.data();
  check(a.strictIterateTensorField(1, spec, v, x, 1, v).code == Code::invalid_value &&
        b.strictIterateTensorField(1, spec, x, v, 0, v).code == Code::invalid_value &&
        scalar.strictIterateTensorInput(1, spec, Input{&x}, 1, 0, out).code == Code::invalid_value &&
        map.strictTensor(1, spec, x, &v, 0, &out, nullptr).code == Code::invalid_value &&
        take.consumeTensor(1, spec, v, &x, 0, out).code == Code::invalid_value &&
        v.data() == saved && !out.valid(), "field cannot be in-place, scalar, count-less or consuming");
}

static void contractIterationRefusals(float *data) {
  constexpr auto sliced = Op::SlicedContractIterate;
  auto checkSlice = [](U spec, bool valid) {
    const h::TensorSignature sig(spec);
    check(sig.slicedContractIterationValid() == valid && sig.contractIterationValid() == valid &&
          !sig.valid() && !sig.tensorIterationValid() && !sig.scalarValid() && !sig.iterationValid(),
          "slice signatures are exclusive to right-edge matrix iteration with a prefix");
  };
  for (U byte = 0; byte < 256; ++byte) {
    const h::TensorSignature sig(tensorSpec(Op::ContractIterate, byte, 2));
    check(sig.contractIterationValid() == (byte >= 1 && byte <= 8) &&
          !sig.valid() && !sig.tensorIterationValid() && !sig.scalarValid() && !sig.iterationValid() &&
          h::TensorSignature(tensorSpec(Op::ContractIterate, 3, byte)).contractIterationValid() == (byte == 2) &&
          h::TensorSignature(tensorSpec(Op::ContractIterate, 3, 2, byte)).contractIterationValid() == (byte < 2) &&
          h::TensorSignature(tensorSpec(Op::ContractIterate, 3, 2, 1, byte)).contractIterationValid() == (byte < 2),
          "only state ranks 1..8, matrix invariant and two binary axes");
    checkSlice(tensorSpec(sliced, byte, 2, 1), byte >= 2 && byte <= 8);
    checkSlice(tensorSpec(sliced, 3, byte, 1), byte == 2);
    checkSlice(tensorSpec(sliced, 3, 2, byte), byte == 1);
    checkSlice(tensorSpec(sliced, 3, 2, 1, byte), byte <= 1);
    const h::TensorSignature op(tensorSpec(Op(byte), 3, 2, 1, 1));
    check(op.slicedContractIterationValid() == (byte == 31) &&
          op.contractIterationValid() == (byte == 30 || byte == 31),
          "only the sliced opcode can request the short spare");
  }
  constexpr U left = tensorSpec(Op::ContractIterate, 3, 2);
  constexpr U right = tensorSpec(Op::ContractIterate, 3, 2, 1, 1);
  constexpr U square = tensorSpec(Op::ContractIterate, 2, 2);
  constexpr U slice = tensorSpec(sliced, 3, 2, 1, 1);
  const auto x = snapshot({2, 1, 3}, data), empty = snapshot({2, 0, 3});
  auto a = snapshot({2, 2}, data);
  const auto b = snapshot({3, 3}, data);
  auto reject = [&](U tag, const Value &seed, const Value &matrix, U count, Code code,
                    h::Candidate candidate = forced) {
    Session s({candidate});
    Value out = x;
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "publication before contraction iteration");
    const auto status = s.strictIterateContract(2, tag, seed, matrix, count, out);
    check(status.code == code && status.failed_frontier == 2 && status.completed_frontier == 1 &&
          status.completed_effect_frontier == 1 && !s.strictIterateContract(3, left, x, a, 1, out) &&
          s.candidateReport().frontier == 2 && s.candidateReport().code == code &&
          !s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          !s.allocationAttemptsForTesting() && out.data() == x.data() &&
          !s.publishScalar(4, -1, sink) && published == 42, "sticky contraction guard precedence");
  };
  for (unsigned bit = 33; bit < 64; ++bit) {
    reject(right | (U{1} << bit), x, b, 0, Code::invalid_value);
    checkSlice(slice | (U{1} << bit), false);
    reject(slice | (U{1} << bit), x, b, 0, Code::invalid_value);
  }
  for (U invalid : {tensorSpec(sliced, 1, 2, 1), tensorSpec(sliced, 9, 2, 1),
                    tensorSpec(sliced, 3, 3, 1), tensorSpec(sliced, 3, 2, 0),
                    tensorSpec(sliced, 3, 2, 2), tensorSpec(sliced, 3, 2, 1, 2)})
    reject(invalid, x, b, UINT64_MAX, Code::invalid_value);
  reject(slice, x, a, 0, Code::shape_mismatch);
  reject(slice, empty, snapshot({2, 3}, data), UINT64_MAX, Code::shape_mismatch);
  reject(slice, empty, snapshot({3, 2}, data), 0, Code::shape_mismatch);
  reject(slice, empty, b, U{1} << 63, Code::extent_overflow, h::Candidate::automatic);
  reject(slice, x, b, 0, Code::candidate_incompatible, h::Candidate::automatic);
  reject(tensorSpec(Op::ContractIterate, 3, 2, 2), x, a, 1, Code::invalid_value);
  reject(tensorSpec(Op::TensorIterate, 2, 2), a, a, 1, Code::invalid_value);
  reject(tensorSpec(Op::Contract, 3, 2), x, a, 0, Code::invalid_value);
  reject(left, {}, a, 0, Code::invalid_value);
  reject(left, a, {}, UINT64_MAX, Code::invalid_value);
  reject(left, a, a, 0, Code::shape_mismatch);
  reject(left, x, snapshot({2, 1, 2}, data), 0, Code::shape_mismatch);
  reject(left, x, b, UINT64_MAX, Code::shape_mismatch);
  reject(right, x, a, 0, Code::shape_mismatch);
  reject(left, empty, snapshot({2, 3}, data), 0, Code::shape_mismatch);
  reject(right, empty, snapshot({2, 3}, data), UINT64_MAX, Code::shape_mismatch);
  reject(left, snapshot({0, 1, 1}), snapshot({0, 2}), 1, Code::shape_mismatch);
  reject(left, x, a, U{1} << 63, Code::extent_overflow);
  reject(right, empty, b, UINT64_MAX, Code::extent_overflow, h::Candidate::automatic);
  reject(left, x, a, 0, Code::candidate_incompatible, h::Candidate::automatic);
  reject(right, empty, b, 1, Code::candidate_incompatible, h::Candidate::generated_reassociate);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  reject(left, x, a, 1, Code::candidate_unavailable);
  reject(left, x, a, 0, Code::candidate_unavailable);
  reject(right, empty, b, 1, Code::candidate_unavailable);
  reject(slice, x, b, 0, Code::candidate_unavailable);
  reject(slice, x, b, 2, Code::candidate_unavailable);
  reject(slice, empty, b, 2, Code::candidate_unavailable);
#endif
  Session seed({forced}), matrix({forced}), field({forced}), scalar({forced}), map({forced}),
          take({forced}), injected({forced});
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                      h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  Value out, alias = a;
  const auto *saved = a.data();
  check(seed.strictIterateContract(1, square, a, alias, 0, a).code == Code::invalid_value &&
        matrix.strictIterateContract(1, left, x, a, 1, a).code == Code::invalid_value &&
        field.strictIterateTensorField(1, square, a, a, 1, out).code == Code::invalid_value &&
        scalar.strictIterateTensorInput(1, left, Input{&x}, 1, 0, out).code == Code::invalid_value &&
        map.strictTensor(1, left, x, &a, 0, &out, nullptr).code == Code::invalid_value &&
        take.consumeTensor(1, square, a, &a, 0, out).code == Code::invalid_value &&
        injected.strictIterateContract(1, left, x, a, 1, out).code == Code::candidate_incompatible &&
        a.data() == saved && !out.valid(), "no in-place, callback, field or ordinary map substitution");
  constexpr U row = tensorSpec(sliced, 2, 2, 1);
  Session state({forced}), fixed({forced}), lift({forced}), point({forced}), dense({forced}),
          consume({forced}), guard({forced}), unary({forced}), broadcast({forced}), arithmetic({forced});
  auto sole = snapshot({2, 2}, data);
  float slot = 42;
  check(state.strictIterateContract(1, row, a, alias, 0, a).code == Code::invalid_value &&
        fixed.strictIterateContract(1, row, alias, a, 2, a).code == Code::invalid_value &&
        lift.strictIterateTensorField(1, row, a, a, 2, out).code == Code::invalid_value &&
        point.strictIterateTensor(1, row, a, 1, 0, out).code == Code::invalid_value &&
        dense.strictTensor(1, row, a, &a, 0, &out, nullptr).code == Code::invalid_value &&
        consume.consumeTensor(1, row, sole, &a, 0, out).code == Code::invalid_value &&
        guard.checkMap(1, row, a, a).code == Code::invalid_value &&
        unary.checkScalarRhsMap(1, row, a).code == Code::invalid_value &&
        broadcast.checkBroadcast(1, row, a, a).code == Code::invalid_value &&
        arithmetic.strictScalarMap(1, row, 1, 2, slot).code == Code::invalid_value &&
        a.data() == saved && sole.valid() && !out.valid() && slot == 42,
        "slice tag grants no in-place, pointwise, ordinary tensor, scalar or guard authority");
}

static void consumeRefusals(float *data) {
  const U scalarRhs = tensorSpec(Op::Sub, 4), tensorRhs = tensorSpec(Op::Mul, 4, 4);
  auto x = snapshot({1, 2, 3, 2}, data);
  auto y = snapshot({1, 2, 3, 2}, data);
  auto wrong = snapshot({1, 3, 2, 2}, data);
  auto empty = snapshot({1, 0, 3, 2}), other = snapshot({1, 0, 2, 3});
  Value invalid, out;
  auto reject = [](U spec, Value &a, const Value *b, Value &result, Code code = Code::invalid_value,
                   h::Candidate candidate = forced) {
    Session s({candidate});
    const auto *before = a.data(), *old = result.data();
    const bool valid = a.valid(), issued = result.valid();
    check(s.consumeTensor(2, spec, a, b, 3, result).code == code &&
          s.status().failed_frontier == 2 && !s.status().completed_frontier &&
          s.candidateReport().code == code && s.candidateReport().actual == I::none &&
          !s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          !s.allocationAttemptsForTesting() && before == a.data() && a.valid() == valid &&
          old == result.data() && result.valid() == issued, "consumption refused before transfer");
  };
  reject(scalarRhs, invalid, nullptr, out);
  reject(tensorRhs, x, &invalid, out);
  reject(tensorRhs, x, nullptr, out);
  reject(scalarRhs, x, &x, out);
  reject(scalarRhs, x, nullptr, x);
  reject(tensorRhs, x, &y, y);
  reject(scalarRhs, x, nullptr, wrong);
  reject(scalarRhs, x, nullptr, empty);
  reject(tensorRhs, x, &wrong, out, Code::shape_mismatch);
  reject(tensorRhs, empty, &other, out, Code::shape_mismatch);
  reject(tensorSpec(Op::Div, 3), x, nullptr, out, Code::shape_mismatch);
  reject(tensorSpec(Op::Sub, 4, 0, 1), x, nullptr, out);
  reject(tensorRhs | (U{1} << 40), x, &y, out);
  const auto small = snapshot({2, 3}, data);
  for (auto op : {Op::Add, Op::Sub, Op::Mul, Op::Div})
    reject(tensorSpec(op, 4, 2, 1, 128), x, &small, out);
  reject(tensorSpec(Op::Contract, 4, 4), x, &y, out);
  reject(tensorSpec(Op::SwapAxes, 4, 0, 1, 3), x, nullptr, out);
  reject(tensorSpec(Op::ReshapeLike, 4, 4), x, &y, out);
  reject(tensorSpec(Op::SelectCmp, 4, 4), x, &y, out);
  for (U spec : {tensorSpec(Op::MapPair, 4, 4, U(Op::Add), U(Op::Mul)),
                 tensorSpec(Op::MappedSum, 4, 4, 0, U(Op::Mul)),
                 tensorSpec(Op::MappedSumAxis, 4, 4, 1, U(Op::Mul))}) {
    reject(spec, x, &y, out);
    reject(projectedFusionSpec(spec, 2, 1), x, &small, out);
  }
  for (auto op : {Op::Sum, Op::SumAxis, Op::Sqrt, Op::Max, Op::MaxAxis, Op::Exp})
    reject(tensorSpec(op, 4), x, nullptr, out);
  reject(tensorRhs, x, &x, out, Code::candidate_incompatible, h::Candidate::generated_reassociate);
  reject(scalarRhs, empty, nullptr, out, Code::candidate_incompatible, h::Candidate::automatic);
  Session injected({forced});
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                      h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  check(injected.consumeTensor(1, scalarRhs, x, nullptr, 3, out).code ==
            Code::candidate_incompatible && x.valid() && !out.valid(),
        "testing callback cannot authorize in-place production");
  Value copy = x, sharedEmpty = empty;
  reject(scalarRhs, x, nullptr, out);
  reject(tensorRhs, x, &copy, out);
  reject(tensorRhs, x, &x, out);
  reject(scalarRhs, empty, nullptr, out);
  check(copy.data()[0] == 2 && sharedEmpty.valid(), "additional owners preserved");
  Session observed;
  check(bool(observed.observe(1, {data, 2, 3, 6})), "owning observation before consumption");
  auto held = observed.observation(0);
  reject(tensorSpec(Op::Add, 2), held, nullptr, out);
  check(observed.observation(0).data()[0] == 2, "no write through an observation");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  reject(tensorRhs, y, &y, out, Code::candidate_unavailable);
  reject(scalarRhs, other, nullptr, out, Code::candidate_unavailable);
#endif
}

static void projectionRefusals(float *data) {
  auto large = snapshot({1, 2, 3, 2}, data), small = snapshot({2, 3}, data);
  const auto wrong = snapshot({3, 2}, data), empty = snapshot({1, 0, 3, 2});
  const auto zero = snapshot({0, 3}), wrongZero = snapshot({0, 2});
  const U guard = tensorSpec(Op::Broadcast, 2, 4, 1);
  const U map = tensorSpec(Op::Sub, 4, 2, 1, 128);
  Value old = large, invalid;
  auto rejectGuard = [&](U spec, const Value &a, const Value &b, Code code,
                         h::Candidate candidate = forced) {
    Session s({candidate});
    const auto status = s.checkBroadcast(3, spec, a, b);
    const auto report = s.candidateReport();
    check(status.code == code && status.failed_frontier == 3 && !status.completed_frontier &&
          report.code == code && report.frontier == 3 && !report.value_issued &&
          !report.invocation_attempted && report.actual == I::none &&
          !s.strictTensor(4, map, large, &small, 0, &old, nullptr) &&
          !s.allocationAttemptsForTesting() && old.data() == large.data(),
          "broadcast guard fails before allocation and blocks a later map");
  };
  rejectGuard(map, small, large, Code::invalid_value);
  rejectGuard(tensorSpec(Op::Broadcast, 4, 4), large, large, Code::invalid_value);
  rejectGuard(tensorSpec(Op::Broadcast, 2, 4, 3), small, large, Code::invalid_value);
  rejectGuard(guard, invalid, large, Code::invalid_value);
  rejectGuard(guard, small, invalid, Code::invalid_value);
  rejectGuard(guard, large, small, Code::shape_mismatch);
  rejectGuard(guard, wrong, large, Code::shape_mismatch, h::Candidate::automatic);
  rejectGuard(guard, wrongZero, empty, Code::shape_mismatch);
  rejectGuard(guard, zero, empty, Code::candidate_incompatible, h::Candidate::automatic);
  Session injected({forced});
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                     h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  check(injected.checkBroadcast(1, guard, small, large).code == Code::candidate_incompatible,
        "test callback cannot authorize a projection");
  auto rejectMap = [&](U spec, const Value &a, const Value *b, Code code) {
    Session s({forced});
    check(s.strictTensor(3, spec, a, b, 0, &old, nullptr).code == code &&
          !s.allocationAttemptsForTesting() && !s.candidateReport().invocation_attempted &&
          !s.candidateReport().value_issued && old.data() == large.data(),
          "projected consumer independently checks the signature and both operands");
  };
  for (U spec : {tensorSpec(Op::Sub, 4, 2, 1), tensorSpec(Op::Add, 4, 0, 0, 128),
                 tensorSpec(Op::Div, 4, 4, 0, 128), tensorSpec(Op::Mul, 2, 4, 0, 128),
                 tensorSpec(Op::Sub, 4, 2, 3, 128), tensorSpec(Op::Sub, 4, 2, 1, 129),
                 tensorSpec(Op::Contract, 4, 2, 1, 128), guard | (U{128} << 32),
                 map | (U{1} << 40)}) {
    check(!h::TensorSignature(spec).valid() && !h::TensorSignature(spec).projected(),
          "malformed projection cannot select a recipe");
    rejectMap(spec, large, &small, Code::invalid_value);
  }
  rejectMap(map, large, nullptr, Code::invalid_value);
  rejectMap(map, large, &invalid, Code::invalid_value);
  rejectMap(map, large, &wrong, Code::shape_mismatch);
  rejectMap(map, empty, &wrongZero, Code::shape_mismatch);
  Session lhs({forced}), rhs({forced});
  check(lhs.strictTensor(1, map, large, &small, 0, &large, nullptr).code == Code::invalid_value &&
        rhs.strictTensor(1, map, large, &small, 0, &small, nullptr).code == Code::invalid_value &&
        large.data() == old.data() && small.data()[0] == 2,
        "projection never replaces an input handle");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  rejectGuard(guard, small, large, Code::candidate_unavailable);
  rejectGuard(guard, zero, empty, Code::candidate_unavailable);
  rejectMap(map, large, &small, Code::candidate_unavailable);
  rejectMap(map, empty, &zero, Code::candidate_unavailable);
#endif
}

static void scalarRhsGuardRefusals(const Value &x, const Value &empty, float *data) {
  constexpr U guard = tensorSpec(Op::Sub, 4);
  const auto rankZero = snapshot({}, data);
  auto reject = [&](U spec, const Value &a, Code code = Code::invalid_value,
                    h::Candidate candidate = forced) {
    Session s({candidate});
    const auto status = s.checkScalarRhsMap(2, spec, a);
    const auto report = s.candidateReport();
    check(status.code == code && status.failed_frontier == 2 && !status.completed_frontier &&
          report.code == code && report.frontier == 2 && report.actual == I::none &&
          !report.invocation_attempted && !report.value_issued && !s.allocationAttemptsForTesting() &&
          s.checkScalarRhsMap(3, guard, x).failed_frontier == 2 && s.candidateReport().frontier == 2,
          "scalar RHS guard refuses before work and preserves the first failure");
  };
  reject(0, x);
  for (U spec : {tensorSpec(Op::Sub, 4, 4), tensorSpec(Op::Mul, 4, 2, 1, 128),
                 tensorSpec(Op::Broadcast, 4, 5), tensorSpec(Op::MapPair, 4, 4, 1, 2),
                 tensorSpec(Op::Div, 4, 0, 1), tensorSpec(Op::Add, 0), tensorSpec(Op::Add, 9),
                 tensorSpec(Op::ScalarSub, 0), tensorSpec(Op::Sqrt, 4), tensorSpec(Op::Exp, 4),
                 tensorSpec(Op::Sum, 4), guard | (U{1} << 40)})
    reject(spec, x);
  reject(guard, Value{});
  reject(guard, rankZero, Code::shape_mismatch);
  reject(guard, empty, Code::shape_mismatch, h::Candidate::automatic);
  reject(guard, x, Code::candidate_incompatible, h::Candidate::generated_reassociate);
  reject(tensorSpec(Op::Div, 3), empty, Code::candidate_incompatible, h::Candidate::automatic);
  Session tensor({forced}), injected({forced});
  injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                     h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
  check(tensor.checkMap(1, guard, x, rankZero).code == Code::invalid_value &&
        injected.checkScalarRhsMap(1, guard, x).code == Code::candidate_incompatible,
        "neither rank-zero storage nor a callback authorizes scalar RHS fusion");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  reject(guard, x, Code::candidate_unavailable);
  reject(tensorSpec(Op::Div, 3), empty, Code::candidate_unavailable);
#endif
}

static void projectedFusionSignatures() {
  constexpr U pair = tensorSpec(Op::MapPair, 8, 8, U(Op::Div), U(Op::Sub));
  for (U invalid : {tensorSpec(Op::Add, 8, 8), tensorSpec(Op::Div, 8, 1, 7, 128),
                    tensorSpec(Op::MappedSum, 8, 7, 0, U(Op::Div)),
                    tensorSpec(Op::MappedSumAxis, 8, 8, 8, U(Op::Sub)),
                    tensorSpec(Op::MapPair, 8, 8, 0, U(Op::Sub)),
                    pair | (U{1} << 40), projectedFusionSpec(pair, 2, 0)})
    check(!projectedFusionSpec(invalid, 1, 2), "project only a valid dense fused signature");
  for (U invalid : {U{0}, U{8}, U{257}, std::numeric_limits<U>::max()})
    check(!projectedFusionSpec(pair, invalid, 0), "projection requires a strict nonzero subrank");
  for (U invalid : {U{6}, U{256}, U{1} << 24, std::numeric_limits<U>::max()})
    check(!projectedFusionSpec(pair, 3, invalid), "reject oversized offset before packing");
  for (U spec : {tensorSpec(Op::ProjectedMapPair, 8, 0, 1, 1),
                 tensorSpec(Op::ProjectedMapPair, 8, 8, 1, 1),
                 tensorSpec(Op::ProjectedMapPair, 8, 2, 5, 2),
                 tensorSpec(Op::ProjectedMappedSum, 8, 2, 1, 2),
                 tensorSpec(Op::ProjectedMappedSumAxis, 8, 2, 8, 2),
                 tensorSpec(Op::ProjectedMappedSumAxis, 8, 2, 7, 128),
                 tensorSpec(Op::ProjectedMappedSumAxis, 9, 1, 7, 1)}) {
    const h::TensorSignature sig(spec);
    check(sig.projectedFusion() && !sig.fusedMap() && !sig.valid() && !sig.scalarValid(),
          "a projection tag alone cannot authorize a rank, axis or opcode");
  }
}

constexpr U bridgeFull = bridgedFusionSpec(tensorSpec(Op::MappedSum, 3, 3, 0, U(Op::Mul)), 2, 1);
constexpr U bridgeAxis = bridgedFusionSpec(tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Mul)), 2, 1);

static void bridgeRefusals(float *data) {
  constexpr U dense = tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Mul));
  for (U spec : {bridgeFull, bridgeAxis}) {
    const h::TensorSignature sig(spec);
    check(sig.bridged() && sig.valid() && sig.mappedSum() && sig.fusedMap() &&
          !sig.projectedFusion() && !sig.mapPair() && sig.extra_rank == 2 && sig.projection_axis == 1 &&
          !bridgedFusionSpec(spec, 1, 1) && !projectedFusionSpec(spec, 1, 1),
          "a bridge is a distinct mapped sum, not a projection or a composable tag");
  }
  for (U bad : {tensorSpec(Op::MapPair, 3, 3, 1, 2), projectedFusionSpec(dense, 1, 0),
                dense | (U{1} << 40), dense | (U{1} << 63)})
    check(!bridgedFusionSpec(bad, 1, 0), "only valid dense sums can bridge");
  for (U bad : {U{3}, U{257}, U{1} << 16, U{1} << 24, UINT64_MAX})
    check(!bridgedFusionSpec(dense, bad, 0) && !bridgedFusionSpec(dense, 2, bad),
          "oversized rank and offset checked before shifting");
  check(!bridgedFusionSpec(dense, 0, 0), "no rank-zero projection");
  for (U bad : {tensorSpec(Op::BridgedMappedSumAxis, 3, 3, 1, 2), bridgeAxis | (U{1} << 41),
                bridgeAxis | (U{1} << 48), bridgeAxis | (U{1} << 56), bridgeFull | (U{1} << 63),
                bridgeFull | (U{1} << 24), bridgeAxis | (U{2} << 24), bridgeFull | (U{8} << 32),
                bridgeAxis ^ (U{1} << 16)}) {
    const h::TensorSignature sig(bad);
    check(sig.bridged() && !sig.mappedSum() && !sig.valid() && !sig.scalarValid(),
          "invalid bridge ranks, projection, axis, operation and reserved bits");
  }

  auto x = snapshot({2, 3, 4}, data), y = snapshot({2, 3, 4}, data), w = snapshot({3, 4}, data);
  auto swapped = snapshot({3, 2, 4}, data), shortW = snapshot({2, 4}, data);
  auto empty = snapshot({2, 0, 4}), wrongEmpty = snapshot({0, 3});
  Value result = x, invalid;
  float scalar = -51;
  const auto reject = [&](U spec, const Value &a, const Value &b, const Value *small,
                          const Value *extra, Value *out, float *sum, Code code = Code::invalid_value) {
    Session s({forced});
    const auto status = s.strictTensor(3, spec, a, &b, 0, out, sum, small, extra);
    check(status.code == code && status.failed_frontier == 3 && !status.completed_frontier &&
          !s.candidateReport().value_issued && !s.candidateReport().invocation_attempted &&
          !s.allocationAttemptsForTesting() && !s.complete(4) && scalar == -51 &&
          result.data() == x.data(), "bridge refusals precede allocation, invocation and issuance");
  };
  for (auto *out : {&x, &y, &w})
    reject(bridgeAxis, x, y, &w, nullptr, out, nullptr);
  reject(bridgeAxis, x, y, nullptr, nullptr, &result, nullptr);
  reject(bridgeAxis, x, y, &invalid, nullptr, &result, nullptr);
  reject(bridgeAxis, x, y, &w, &w, &result, nullptr);
  reject(bridgeAxis, x, y, &w, nullptr, nullptr, &scalar);
  reject(bridgeFull, x, y, &w, nullptr, &result, nullptr);
  reject(bridgeFull, x, y, &w, nullptr, &result, &scalar);
  reject(bridgeAxis, x, swapped, &w, nullptr, &result, nullptr, Code::shape_mismatch);
  reject(bridgeAxis, x, y, &shortW, nullptr, &result, nullptr, Code::shape_mismatch);
  reject(bridgeFull, x, y, &x, nullptr, nullptr, &scalar, Code::shape_mismatch);
  reject(bridgeAxis, empty, empty, &wrongEmpty, nullptr, &result, nullptr, Code::shape_mismatch);
  reject(dense, x, y, &w, nullptr, &result, nullptr);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  const auto emptyW = snapshot({0, 4});
  reject(bridgeAxis, x, y, &w, nullptr, &result, nullptr, Code::candidate_unavailable);
  reject(bridgeFull, empty, empty, &emptyW, nullptr, nullptr, &scalar, Code::candidate_unavailable);
#endif
}

static void fusedMapRefusals(float *data) {
  auto x = snapshot({2, 3, 4}, data), y = snapshot({2, 3, 4}, data);
  auto small = snapshot({3, 4}, data);
  const auto other = snapshot({3, 2, 4}, data), flat = snapshot({24}, data);
  const auto zero = snapshot({2, 0, 4}), different = snapshot({2, 0, 3});
  constexpr U guard = tensorSpec(Op::Div, 3, 3);
  constexpr U full = tensorSpec(Op::MappedSum, 3, 3, 0, U(Op::Div));
  constexpr U axis = tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Div));
  constexpr U pair = tensorSpec(Op::MapPair, 3, 3, U(Op::Mul), U(Op::Div));
  constexpr U projectedFull = projectedFusionSpec(full, 2, 1);
  constexpr U projectedAxis = projectedFusionSpec(axis, 2, 1);
  constexpr U projectedPair = projectedFusionSpec(pair, 2, 1);
  Value invalid, result = x;
  float scalar = -57;
  auto reject = [&](U spec, const Value &a, const Value *b, Code code,
                    bool producer = false, h::Candidate candidate = forced) {
    Session s({candidate});
    const auto op = h::TensorSignature(spec).op;
    const bool reduction = op == Op::MappedSum || op == Op::ProjectedMappedSum;
    const auto status = producer ? s.checkMap(2, spec, a, *b)
        : s.strictTensor(2, spec, a, b, 0, reduction ? nullptr : &result,
                         reduction ? &scalar : nullptr);
    const auto report = s.candidateReport();
    check(status.code == code && status.failed_frontier == 2 && !status.completed_frontier &&
          report.code == code && report.frontier == 2 && report.actual == I::none &&
          !report.invocation_attempted && !report.value_issued &&
          !s.strictTensor(3, axis, x, &y, 0, &result, nullptr) &&
          !s.allocationAttemptsForTesting() && result.data() == x.data() && scalar == -57,
          "invalid map or fused consumer fails before work and blocks later issuance");
  };
  for (U spec : {full, axis, pair, projectedFull, projectedAxis, projectedPair,
                 tensorSpec(Op::Sub, 3), tensorSpec(Op::Mul, 3, 1, 0, 128),
                 tensorSpec(Op::Add, 3, 3, 1), tensorSpec(Op::Broadcast, 1, 3),
                 tensorSpec(Op::SelectCmp, 3, 3), guard | (U{1} << 40)})
    reject(spec, x, &y, Code::invalid_value, true);
  for (U spec : {tensorSpec(Op::MappedSum, 0, 0, 0, 1), tensorSpec(Op::MappedSum, 9, 9, 0, 2),
                 tensorSpec(Op::MappedSum, 3, 0, 0, 1), tensorSpec(Op::MappedSum, 3, 2, 0, 1),
                 tensorSpec(Op::MappedSum, 3, 3, 1, 1), tensorSpec(Op::MappedSum, 3, 3),
                 tensorSpec(Op::MappedSumAxis, 1, 1, 0, 1), tensorSpec(Op::MappedSumAxis, 3, 3, 3, 1),
                 tensorSpec(Op::MappedSumAxis, 3, 3, 1, 5), tensorSpec(Op::MappedSumAxis, 3, 3, 1, 128),
                 axis | (U{1} << 40), full | (U{1} << 63)}) {
    check(!h::TensorSignature(spec).mappedSum() && !h::TensorSignature(spec).valid(),
          "reject invalid mapped rank, axis, recipe or reserved bits before narrowing");
    reject(spec, x, &y, Code::invalid_value);
  }
  for (U spec : {tensorSpec(Op::MapPair, 0, 0, 1, 1), tensorSpec(Op::MapPair, 9, 9, 1, 1),
                 tensorSpec(Op::MapPair, 3, 0, 1, 1), tensorSpec(Op::MapPair, 3, 2, 1, 1),
                 tensorSpec(Op::MapPair, 3, 3, 0, 1), tensorSpec(Op::MapPair, 3, 3, 1, 0),
                 tensorSpec(Op::MapPair, 3, 3, 5, 1), tensorSpec(Op::MapPair, 3, 3, 1, 5),
                 tensorSpec(Op::MapPair, 3, 3, 1, 128), pair | (U{1} << 40), pair | (U{1} << 63)}) {
    const h::TensorSignature sig(spec);
    check(!sig.mapPair() && !sig.fusedMap() && !sig.valid(),
          "map pair requires equal positive ranks, two map opcodes and no reserved bits");
    reject(spec, x, &y, Code::invalid_value);
  }
  for (U spec : {guard, axis, full, pair}) {
    const bool producer = spec == guard;
    reject(spec, x, &invalid, Code::invalid_value, producer);
    reject(spec, invalid, &x, Code::invalid_value, producer);
    if (!producer) reject(spec, x, nullptr, Code::invalid_value);
    reject(spec, x, &flat, Code::shape_mismatch, producer);
    reject(spec, x, &other, Code::shape_mismatch, producer);
    reject(spec, x, &zero, Code::shape_mismatch, producer, h::Candidate::automatic);
    reject(spec, zero, &different, Code::shape_mismatch, producer);
    reject(spec, zero, &zero, Code::candidate_incompatible, producer, h::Candidate::automatic);
    reject(spec, x, &y, Code::candidate_incompatible, producer, h::Candidate::generated_reassociate);
    Session injected({forced});
    injected.configureForTesting({0, [](h::detail::CandidateInput, h::detail::CandidateInput,
                                       h::detail::CandidateOutput, void *) -> Code { std::abort(); }});
    const auto refused = producer ? injected.checkMap(1, spec, x, y)
        : injected.strictTensor(1, spec, x, &y, 0, spec == full ? nullptr : &result,
                                spec == full ? &scalar : nullptr);
    check(refused.code == Code::candidate_incompatible && !injected.allocationAttemptsForTesting(),
          "a test candidate cannot authorize a fused consumer or its guard");
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
    reject(spec, x, &x, Code::candidate_unavailable, producer);
    reject(spec, zero, &zero, Code::candidate_unavailable, producer);
#endif
  }
  const auto shortened = snapshot({1, 4}, data), trailing = snapshot({3, 1}, data);
  const auto emptyRhs = snapshot({0, 4}), wrongEmpty = snapshot({0, 3});
  for (U spec : {projectedFull, projectedAxis, projectedPair}) {
    for (unsigned bit : {41, 48, 63}) {
      const U malformed = spec | (U{1} << bit);
      const h::TensorSignature sig(malformed);
      check(!sig.valid() && !sig.fusedMap(), "reject out-of-bounds offset and reserved bits");
      reject(malformed, x, &small, Code::invalid_value);
    }
    reject(spec, x, nullptr, Code::invalid_value);
    reject(spec, x, &invalid, Code::invalid_value);
    reject(spec, small, &small, Code::shape_mismatch);
    reject(spec, x, &x, Code::shape_mismatch);
    reject(spec, x, &shortened, Code::shape_mismatch); // Even the disappearing axis.
    reject(spec, x, &trailing, Code::shape_mismatch);
    reject(spec, zero, &wrongEmpty, Code::shape_mismatch, false, h::Candidate::automatic);
    reject(spec, zero, &emptyRhs, Code::candidate_incompatible, false, h::Candidate::automatic);
#if !defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
    reject(spec, x, &small, Code::candidate_unavailable);
    reject(spec, zero, &emptyRhs, Code::candidate_unavailable);
#else
    Session changed({forced});
    const bool fullSum = spec == projectedFull;
    check(changed.checkBroadcast(1, tensorSpec(Op::Broadcast, 2, 3, 1), small, x) &&
          changed.checkMap(2, guard, x, x) &&
          changed.strictTensor(3, spec, x, &shortened, 0, fullSum ? nullptr : &result,
                               fullSum ? &scalar : nullptr).code == Code::shape_mismatch &&
          changed.status().completed_frontier == 2 && changed.status().failed_frontier == 3 &&
          !changed.allocationAttemptsForTesting() && !changed.candidateReport().invocation_attempted &&
          result.data() == x.data() && scalar == -57,
          "earlier guards cannot waive the terminal check of the actual RHS");
#endif
  }
  for (U spec : {axis, pair, projectedAxis, projectedPair}) {
    auto &rhsValue = h::TensorSignature(spec).projectedFusion() ? small : y;
    Session lhs({forced}), rhs({forced}), badOut({forced});
    check(lhs.strictTensor(1, spec, x, &rhsValue, 0, &x, nullptr).code == Code::invalid_value &&
          rhs.strictTensor(1, spec, x, &rhsValue, 0, &rhsValue, nullptr).code == Code::invalid_value &&
          badOut.strictTensor(1, spec, x, &rhsValue, 0, nullptr, &scalar).code == Code::invalid_value &&
          !lhs.allocationAttemptsForTesting() && !rhs.allocationAttemptsForTesting() &&
          result.data() == x.data() && rhsValue.data()[0] == 2 && scalar == -57,
          "a tensor-valued fused map requires a distinct tensor slot");
  }
  Session badFull({forced}), badProjected({forced});
  check(badFull.strictTensor(1, full, x, &y, 0, &result, nullptr).code == Code::invalid_value &&
        badProjected.strictTensor(1, projectedFull, x, &small, 0, &result, nullptr).code ==
            Code::invalid_value &&
        result.data() == x.data(), "a full mapped sum requires a scalar slot");
}

#if defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
// Exercise both real FP scopes, including the producer with no issued leaf.
static unsigned failCapture;
extern "C" int __real_fegetenv(std::fenv_t *) noexcept;
extern "C" int __wrap_fegetenv(std::fenv_t *env) noexcept {
  if (failCapture && !--failCapture) return -1;
  return __real_fegetenv(env);
}

struct M1;
struct M2;
extern "C" void _mlir_ciface___matcore_strict_gemm_f32_v1(M2*, M2*, M2*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_gemv_normal_f32_v1(M2*, M1*, M1*) { std::abort(); }
extern "C" void _mlir_ciface___matcore_strict_gemv_transpose_f32_v1(M2*, M1*, M1*) { std::abort(); }
extern "C" float _mlir_ciface___matcore_strict_dot_f32_v1(M1*, M1*) { std::abort(); }
extern "C" float __matcore_strict_scalar_add_f32_v1(float, float) { std::abort(); }
extern "C" float __matcore_strict_scalar_mul_f32_v1(float, float) { std::abort(); }

struct LoanProbe {
  const float *x, *y;
  const U *dims;
  const float *on_true = nullptr, *on_false = nullptr;
  const float *small = nullptr;
  float parameter = 0;
};
struct Expected {
  U frontier, spec;
  const Value *lhs, *rhs;
  std::uint32_t result = 1;
  bool corrupt = false;
  const float *consumed = nullptr;
  const U *consumed_dims = nullptr;
  const Value *unissued = nullptr;
  Session *reenter = nullptr;
  const Value *on_true = nullptr;
  const Value *on_false = nullptr;
  const float *scalar_slot = nullptr;
  U trips = 0;
  const LoanProbe *loan = nullptr;
  const float *contract_output = nullptr;
};
static Expected expected;
static unsigned calls;
extern "C" std::uint32_t __matcore_strict_tensor_v2(
    U f, U spec, const float *a, const float *b, float *out,
    const U *lhs, const U *rhs, float scalar, const h::TensorExtraV2 *bundle) noexcept {
  ++calls;
  check(f == expected.frontier && spec == expected.spec &&
        std::fegetround() == FE_TONEAREST, "exact site, signature and FP controls");
  const h::TensorSignature sig(spec);
  const auto *extra = bundle ? bundle->inputs : nullptr;
  check(!bundle || sig.contractIterationValid() || !bundle->scratch,
        "only contraction iteration can receive writable scratch");
  if (const auto *probe = expected.loan; probe && !sig.tensorIterationValid()) {
    check(a == probe->x && b == probe->y && a && b && lhs && rhs && out &&
          out != a && out != b && sig.rank == sig.rhs_rank,
          "real inputs, including a loan, and separate private output");
    for (U i = 0; i < sig.rank; ++i)
      check(lhs[i] == probe->dims[i] && rhs[i] == probe->dims[i], "copied loan dimensions");
    if (sig.op == Op::SelectCmp) {
      check(extra && extra[0] == probe->on_true && extra[1] == probe->on_false &&
            extra[0] != out && extra[1] != out, "real eager selection arms");
    } else if (sig.bridged()) {
      check(extra && extra[0] == probe->small && extra[0] && extra[0] != out && !extra[1] &&
            scalar == probe->parameter, "owned small operand and separate scalar in bridge");
    } else check(!extra, "no extra operands");
    std::feraiseexcept(FE_INVALID | FE_INEXACT);
    out[0] = -813;
    if (expected.corrupt) std::fesetround(FE_UPWARD);
    return expected.result;
  }
  if (expected.scalar_slot) {
    const bool unary = sig.op == Op::ScalarSqrt || sig.op == Op::ScalarExp;
    const bool scalarInputs = sig.iterationValid() ? lhs && *lhs == expected.trips : sig.scalarValid() && !lhs;
    check(scalarInputs && a && !b && !rhs && !extra && out && a != out &&
          a != expected.scalar_slot && out != expected.scalar_slot &&
          std::bit_cast<unsigned>(*a) == 0x80000000u &&
          std::bit_cast<unsigned>(scalar) == (unary ? 0u : 0x80000001u),
          "two scalar inputs or a canonical unary +0, no descriptors, isolated scratch");
    std::feraiseexcept(FE_INVALID | FE_INEXACT);
  } else if (sig.contractIterationValid()) {
    check(expected.lhs && expected.rhs && !expected.loan && expected.unissued &&
          expected.unissued->valid() && expected.unissued->data() != out &&
          expected.unissued->data()[0] == 2 &&
          a && a == expected.lhs->data() && a != out &&
          b && b == expected.rhs->data() && b != out && out && lhs &&
          rhs && *rhs == expected.trips && *rhs != 0 && std::bit_cast<unsigned>(scalar) == 0,
          "contraction: two immutable owners, seed dimensions, count and positive zero");
    U elements = 1;
    for (U i = 0; i < sig.rank; ++i) elements *= expected.lhs->extent(i);
    out[elements - 1] = -814; // The result always owns the complete state.
    if (*rhs > 1) {
      check(bundle && !extra[0] && !extra[1] && bundle->scratch && bundle->scratch != a &&
            bundle->scratch != b && bundle->scratch != out &&
            bundle->scratch != expected.unissued->data(), "independent recurrence scratch");
      const U spare = sig.op == Op::SlicedContractIterate ? expected.lhs->extent(sig.rank - 1)
                                                         : elements;
      bundle->scratch[0] = 111;
      bundle->scratch[spare - 1] = 222;
    } else check(!bundle, "one-step contraction needs no scratch");
    expected.contract_output = out;
    std::feraiseexcept(FE_DIVBYZERO | FE_INEXACT);
  } else if (sig.tensorIterationValid()) {
    check((expected.lhs || expected.loan) && expected.unissued && expected.unissued->valid() &&
          expected.unissued->data() != out && expected.unissued->data()[0] == 2 &&
          rhs && *rhs == expected.trips && *rhs != 0 && !extra &&
          (sig.rhs_rank ? expected.rhs && !expected.loan && b : !expected.rhs && !b) &&
          std::bit_cast<unsigned>(scalar) == (sig.rhs_rank ? 0u : 0x80000001u),
          "tensor iteration: distinct scratch, explicit count and exact invariant bits");
    std::feraiseexcept(FE_DIVBYZERO | FE_INEXACT);
  } else if (sig.projected() || sig.fusedMap()) {
    check(scalar == 0 && a && b && !expected.consumed, "two real inputs, no consumed buffer");
    std::feraiseexcept(FE_INEXACT);
  } else check(scalar == 3, "tensor scalar RHS");
  auto inspect = [&](const Value *v, const float *data, const U *dims, bool shapeOnly) {
    if (!v) {
      check(!data && !dims, "no phantom RHS");
      return;
    }
    if (expected.consumed && v == expected.lhs) {
      check(!v->valid() && !expected.unissued->valid() && data == expected.consumed &&
            data == out && dims && data[0] == 2, "sole owner transferred before in-place write");
      for (U i = 0; i < h::TensorSignature(spec).rank; ++i)
        check(dims[i] == expected.consumed_dims[i], "consumed shape still live");
      return;
    }
    check(v->data() && data == (shapeOnly ? nullptr : v->data()) && v->data() != out && dims && out,
          "private output and no buffer for shape-only reshape operand");
    for (U i = 0; i < v->rank(); ++i) check(dims[i] == v->extent(i), "dynamic extent");
  };
  if (sig.tensorIterationValid() && expected.loan) {
    check(!expected.lhs && a && a == expected.loan->x && lhs && out && out != a,
          "tensor iteration reads the original loan and writes separate private scratch");
    for (U i = 0; i < sig.rank; ++i)
      check(lhs[i] == expected.loan->dims[i], "borrowed iteration shape");
  } else if (!expected.scalar_slot) {
    inspect(expected.lhs, a, lhs, false);
    if (sig.tensorIterationValid()) {
      if (sig.rhs_rank) inspect(expected.rhs, b, lhs, false); // shared shape, rhs is only the count
    } else if (!sig.contractIterationValid()) inspect(expected.rhs, b, rhs, sig.op == Op::ReshapeLike);
  }
  if (sig.op == Op::SelectCmp) {
    check(extra && expected.on_true && expected.on_false, "selection requires two additional arms");
    inspect(expected.on_true, extra[0], lhs, false);
    inspect(expected.on_false, extra[1], lhs, false);
    std::feraiseexcept(FE_INVALID);
  } else if (!sig.contractIterationValid())
    check(!extra, "non-selection and consuming leaves never receive extra input authority");
  out[0] = -813;
  if (expected.consumed) std::feraiseexcept(FE_INEXACT);
  if (expected.reenter) check(!expected.reenter->complete(f + 1), "reentry rejected");
  if (sig.op == Op::Exp || sig.op == Op::ScalarExp) {
    std::feraiseexcept(FE_UNDERFLOW | FE_INEXACT);
    errno = ERANGE;
  }
  if (expected.corrupt) std::fesetround(FE_UPWARD);
  return expected.result;
}

static void expectShape(const Value &out, std::initializer_list<U> dims) {
  check(out.valid() && out.rank() == dims.size(), "output rank");
  U axis = 0;
  for (auto size : dims) check(size == out.extent(axis++), "output dimension order");
}

static void loanInputs() {
  float data[24] = {std::bit_cast<float>(0x7f800123u), -0.0F, 1};
  const U dims[] = {1, 1, 1, 1, 1, 1, 1, 2};
  const auto old = snapshot({1, 1, 1, 1, 1, 1, 1, 2}, data);
  const auto prior = closed_fp_fixture::snapshot();
  const auto before = calls;
  Session s({forced});
  Loan x, y;
  {
    U local[] = {1, 1, 1, 1, 1, 1, 1, 2};
    check(s.borrowRanked(1, {data, 8, local, 2}, 8, local, x) &&
          s.borrowRanked(2, {data + 1, 8, local, 2}, 8, local, y),
          "two partially overlapping rank-eight loans");
    local[7] = 9;
  }
  check(s.checkMapInputs(3, tensorSpec(Op::Mul, 8, 8), Input{&x}, Input{&y}) &&
        !s.candidateReport().invocation_attempted && !s.allocationAttemptsForTesting() &&
        closed_fp_fixture::snapshot() == prior, "loan and producer need no snapshot or FP changes");
  const LoanProbe pair{data, data + 1, dims};
  expected = {4, tensorSpec(Op::MappedSum, 8, 8, 0, U(Op::Mul)), nullptr, nullptr};
  expected.loan = &pair;
  float scalar = 10;
  check(s.strictTensorInputs(4, expected.spec, Input{&x}, Input{&y}, 0, nullptr, &scalar) &&
        scalar == -813 && calls == before + 1 && !s.allocationAttemptsForTesting() &&
        closed_fp_fixture::snapshot() == prior, "loan mapped sum with no owned attempts");
  const LoanProbe mixed{old.data(), data, dims, data + 1, data};
  expected = {5, tensorSpec(Op::SelectCmp, 8, 8), nullptr, nullptr};
  expected.loan = &mixed;
  Value out;
  check(s.strictTensorInputs(5, expected.spec, Input{&old}, Input{&x}, 0, &out, nullptr,
                             Input{&y}, Input{&x}) &&
        out.data()[0] == -813 && calls == before + 2 && s.allocationAttemptsForTesting() == 3 &&
        std::bit_cast<unsigned>(data[0]) == 0x7f800123u &&
        std::bit_cast<unsigned>(data[1]) == 0x80000000u &&
        closed_fp_fixture::snapshot() == prior, "only result allocated, sNaN and -0 survive");
  expectShape(out, {1, 1, 1, 1, 1, 1, 1, 2});
  expected = {};

  auto mapPair = [&](Input a, Input b, const LoanProbe &probe) {
    const auto guard = s.status().completed_frontier + 1;
    const auto attempts = s.allocationAttemptsForTesting();
    const auto entries = calls;
    check(s.checkMapInputs(guard, tensorSpec(Op::Sub, 8, 8), a, b) &&
          !s.candidateReport().value_issued && !s.candidateReport().invocation_attempted &&
          s.allocationAttemptsForTesting() == attempts && calls == entries,
          "borrowed map producer retires without scratch or invocation");
    expected = {guard + 1, tensorSpec(Op::MapPair, 8, 8, U(Op::Div), U(Op::Sub)),
                nullptr, nullptr};
    expected.loan = &probe;
    Value result;
    check(s.strictTensorInputs(guard + 1, expected.spec, a, b, 0, &result, nullptr) &&
          calls == entries + 1 && s.allocationAttemptsForTesting() == attempts + 3 &&
          s.candidateReport().value_issued && result.valid() && result.data()[0] == -813 &&
          closed_fp_fixture::snapshot() == prior, "borrowed map pair issues only its fresh result");
    expectShape(result, {1, 1, 1, 1, 1, 1, 1, 2});
    expected = {};
  };
  mapPair(Input{&x}, Input{&y}, pair);
  mapPair(Input{&old}, Input{&y}, {old.data(), data + 1, dims});
  mapPair(Input{&x}, Input{&old}, {data, old.data(), dims});
  check(std::bit_cast<unsigned>(data[0]) == 0x7f800123u &&
        std::bit_cast<unsigned>(data[1]) == 0x80000000u && data[2] == 1,
        "overlapping loan payloads survive each map pair");
}

static void loanLifetimes() {
  float data[24] = {1, 2, 3}, separate = 0;
  const U dims[] = {2};
  auto owned = snapshot({1, 2}, data);
  const h::ResourceView view{data, 1, 2, 2};
  const U map = tensorSpec(Op::Add, 2, 2), sum = tensorSpec(Op::Sum, 2);
  const auto before = calls;
  Session missing({forced});
  Loan input;
  const auto scalarMap = tensorSpec(Op::Add, 2, 0);
  check(missing.borrow(1, view, 1, 2, input) &&
        missing.checkMapInputs(2, scalarMap, Input{&input}, {}).code == Code::invalid_value &&
        missing.status().failed_frontier == 2 && !missing.allocationAttemptsForTesting(),
        "tensor map guard cannot impersonate the scalar-RHS guard");
  Session scalarRhs({forced});
  check(scalarRhs.checkScalarRhsMap(1, scalarMap, owned).code == Code::ok,
        "the same signature is legal only at the scalar-RHS guard");
  Session s({forced}), other({forced}), clash({forced});
  Loan loan;
  float scalar = 19;
  check(s.borrow(1, view, 1, 2, loan) &&
        other.strictTensorInputs(2, sum, Input{&loan}, {}, 0, nullptr, &scalar).code ==
            Code::invalid_value && scalar == 19 &&
        clash.borrow(2, view, 1, 2, loan).code == Code::invalid_value &&
        s.checkMapInputs(2, map, Input{&loan}, Input{&owned}),
        "loan is bound to its issuing session, single-assignment and still valid there");
  check(s.publish(3, owned, {data + 1, 1, 2, 2, h::Access::read_write}) &&
        data[1] == 1 && data[2] == 2 &&
        s.strictTensorInputs(4, sum, Input{&loan}, {}, 0, nullptr, &scalar).code ==
            Code::invalid_value &&
        s.status().failed_frontier == 4 && s.status().completed_effect_frontier == 3 &&
        s.status().publications == 1 && scalar == 19 && !s.allocationAttemptsForTesting() &&
        !s.publishScalar(5, 32, {&separate, 0, nullptr, 1, h::Access::read_write}) &&
        separate == 0, "stale overlapping loan fails after publication, failure sticks");
  // Epochs are semantic, not inferred from touched ranges or byte counts.
  Session empty({forced});
  Loan consumed;
  const auto none = snapshot({0, 2});
  check(empty.borrow(1, view, 1, 2, consumed) &&
        empty.publish(2, none, {nullptr, 0, 2, 0, h::Access::read_write}) &&
        empty.checkMapInputs(3, map, Input{&consumed}, Input{&owned}).code == Code::invalid_value &&
        empty.status().failed_frontier == 3 && empty.status().completed_effect_frontier == 2 &&
        empty.status().publications == 1 && !empty.allocationAttemptsForTesting(),
        "empty publication must end a read loan");
  Session t({forced});
  Loan rhs;
  check(t.borrow(1, view, 1, 2, rhs) &&
        t.publishScalar(2, 17, {&separate, 0, nullptr, 1, h::Access::read_write}) &&
        t.checkMapInputs(3, map, Input{&owned}, Input{&rhs}).code == Code::invalid_value &&
        separate == 17 && !t.allocationAttemptsForTesting(),
        "even disjoint scalar publication invalidates the producer's rhs");
  Session u({forced});
  Loan arm;
  Value out;
  auto vector = snapshot({2}, data);
  check(u.borrowRanked(1, {data, 1, dims, 2}, 1, dims, arm) &&
        u.observeRanked(2, {data, 1, dims, 2}) &&
        u.checkMapInputs(3, tensorSpec(Op::Mul, 1, 1), Input{&arm}, Input{&arm}) &&
        u.publishRanked(4, vector, {data, 1, dims, 2, h::Access::read_write}) &&
        u.strictTensorInputs(5, tensorSpec(Op::SelectCmp, 1, 1), Input{&vector}, Input{&vector},
                             0, &out, nullptr, Input{&vector}, Input{&arm}).code ==
            Code::invalid_value && !out.valid() && calls == before,
        "observation keeps loan live, even identical ranked write invalidates an eager arm");
}

static void loanEmpty() {
  const U dims[] = {INT64_MAX, 0, INT64_MAX};
  const auto before = calls;
  Session s({forced});
  Loan x, matrix;
  float scalar = -1;
  Value out;
  check(s.borrowRanked(1, {nullptr, 3, dims}, 3, dims, x) &&
        s.strictTensorInputs(2, tensorSpec(Op::Sum, 3), Input{&x}, {}, 0, nullptr, &scalar) &&
        std::bit_cast<unsigned>(scalar) == 0 && s.candidateReport().actual == I::zero_reduction &&
        s.strictTensorInputs(3, tensorSpec(Op::Max, 3), Input{&x}, {}, 0, nullptr, &scalar) &&
        scalar == -std::numeric_limits<float>::infinity() && !s.allocationAttemptsForTesting(),
        "empty loan reductions use count and preserve their identities");
  float unused = 1;
  check(s.borrow(4, {&unused, 2, 0}, 2, 0, matrix) &&
        s.strictTensorInputs(5, tensorSpec(Op::SumAxis, 2, 0, 1), Input{&matrix}, {}, 0,
                             &out, nullptr) &&
        std::bit_cast<unsigned>(out.data()[1]) == 0 && s.candidateReport().actual == I::zero_reduction,
        "a non-null empty loan cannot enter the leaf");
  const auto count = s.allocationAttemptsForTesting();
  check(s.checkMapInputs(6, tensorSpec(Op::Sub, 3, 3), Input{&x}, Input{&x}) &&
        s.strictTensorInputs(7, tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Sub)),
                             Input{&x}, Input{&x}, 0, &out, nullptr).code == Code::extent_overflow &&
        s.status().failed_frontier == 7 && s.allocationAttemptsForTesting() == count &&
        calls == before, "removing zero exposes unrepresentable output only at the fold");
}

static void loanFaults(float *data) {
  const U dims[] = {1, 2};
  const h::ResourceView view{data, 1, 2, 2};
  const auto before = calls;
  auto y = snapshot({1, 2}, data), out = y;
  const auto *old = y.data();
  constexpr U pair = tensorSpec(Op::MapPair, 2, 2, U(Op::Sub), U(Op::Mul));
  const auto small = snapshot({2}, data), swapped = snapshot({2, 1}, data);
  auto rejectPair = [&](U spec, const Value &rhs, Value &dst, Code code) {
    Session s({forced});
    Loan x;
    check(s.borrow(1, view, 1, 2, x) &&
          s.strictTensorInputs(2, spec, Input{&x}, Input{&rhs}, 0, &dst, nullptr).code == code &&
          !s.allocationAttemptsForTesting() && !s.candidateReport().invocation_attempted &&
          dst.data() == old && calls == before, "invalid mixed pair refused before work");
  };
  rejectPair(pair, y, y, Code::invalid_value);
  rejectPair(pair, swapped, out, Code::shape_mismatch);
  rejectPair(projectedFusionSpec(pair, 1, 1), small, out, Code::invalid_value);

  Session stale({forced});
  Loan rhs;
  float sink = 0;
  check(stale.borrow(1, view, 1, 2, rhs) &&
        stale.checkMapInputs(2, tensorSpec(Op::Mul, 2, 2), Input{&y}, Input{&rhs}) &&
        stale.publishScalar(3, 9, {&sink, 0, nullptr, 1, h::Access::read_write}) &&
        stale.strictTensorInputs(4, pair, Input{&y}, Input{&rhs}, 0, &out, nullptr).code ==
            Code::invalid_value && stale.status().failed_frontier == 4 &&
        stale.status().completed_effect_frontier == 3 && sink == 9 && out.data() == old &&
        !stale.allocationAttemptsForTesting() && calls == before,
        "producer guard cannot extend the rhs loan through a publication");

  Session scalar({forced});
  Loan b;
  float sentinel = -7;
  check(scalar.borrow(1, view, 1, 2, b) &&
        scalar.strictTensorInputs(2, pair, Input{&y}, Input{&b}, 0, nullptr, &sentinel).code ==
            Code::invalid_value && sentinel == -7 && !scalar.allocationAttemptsForTesting(),
        "a mixed tensor pair cannot issue a scalar");

  Session alias({forced}), projected({forced}), missing({forced});
  Loan a, p;
  const auto nullLoan = static_cast<const Loan *>(nullptr);
  check(alias.borrow(1, view, 1, 2, a) &&
        alias.strictTensorInputs(2, tensorSpec(Op::MappedSumAxis, 2, 2, 1, U(Op::Add)),
                                 Input{&a}, Input{&y}, 0, &y, nullptr).code == Code::invalid_value &&
        y.data() == old && !alias.allocationAttemptsForTesting() &&
        projected.borrow(1, view, 1, 2, p) &&
        projected.strictTensorInputs(2, tensorSpec(Op::Div, 2, 1, 1, 128), Input{&p},
                                     Input{&y}, 0, &out, nullptr).code == Code::invalid_value &&
        missing.strictTensorInputs(1, tensorSpec(Op::Sqrt, 2), Input{&y}, Input{nullLoan}, 0,
                                   &out, nullptr).code == Code::invalid_value &&
        calls == before, "owned alias, projected combination and null loan refused");
  const auto prior = closed_fp_fixture::snapshot();
  const LoanProbe probe{data, old, dims};
  auto fault = [&](U spec, unsigned mode) {
    const auto entries = calls;
    Session s({forced});
    s.configureForTesting({mode == 1 ? 1u : 0u});
    Loan x;
    check(s.borrow(1, view, 1, 2, x) && !s.allocationAttemptsForTesting(), "allocation-free loan");
    expected = {2, spec, nullptr, nullptr, 0};
    expected.loan = &probe;
    if (mode == 2) failCapture = 1;
    auto status = s.strictTensorInputs(2, expected.spec, Input{&x}, Input{&y}, 0, &out, nullptr);
    check(status.code == (mode == 1 ? Code::allocation_failure :
                          mode == 2 ? Code::unsupported_fp_environment : Code::candidate_failure) &&
          status.failed_frontier == 2 && status.completed_frontier == 1 &&
          !s.candidateReport().value_issued && s.candidateReport().invocation_attempted == (mode == 3) &&
          calls == entries + unsigned(mode == 3) && out.data() == old &&
          closed_fp_fixture::snapshot() == prior, "loan failure does not issue partial result");
  };
  for (unsigned mode : {1u, 2u, 3u}) {
    fault(tensorSpec(Op::Mul, 2, 2), mode);
    fault(pair, mode);
  }
  expected = {};
}

static void bridgeInputs(float *data) {
  constexpr U broadcast = tensorSpec(Op::Broadcast, 2, 3, 1);
  constexpr U scalarMap = tensorSpec(Op::Mul, 3);
  const auto owned = snapshot({2, 3, 4}, data), w = snapshot({3, 4}, data);
  const auto prior = closed_fp_fixture::snapshot();
  const U dims[] = {2, 3, 4};
  float backing[25] = {3, -7, 11};
  // Same source signature, arbitrary read-only overlap and both mixed
  // orders. Every virtual step must finish before the single invocation.
  for (unsigned mask = 0; mask != 4; ++mask) {
    Session s({forced});
    const auto before = calls;
    Loan a, b;
    if (mask & 1) check(bool(s.borrowRanked(1, {backing, 3, dims, 24}, 3, dims, a)), "lhs loan");
    if (mask & 2) check(bool(s.borrowRanked(2, {backing + 1, 3, dims, 24}, 3, dims, b)), "rhs loan");
    const auto x = mask & 1 ? Input{&a} : Input{&owned};
    const auto y = mask & 2 ? Input{&b} : Input{&owned};
    const LoanProbe probe{mask & 1 ? backing : owned.data(), mask & 2 ? backing + 1 : owned.data(),
                          dims, nullptr, nullptr, w.data(), 0.375F};
    check(s.checkMapInputs(3, tensorSpec(Op::Sub, 3, 3), x, y) &&
          s.checkBroadcastInputs(4, broadcast, Input{&w}, x) &&
          s.checkMapInputs(5, tensorSpec(Op::Mul, 3, 3), x, x) &&
          s.checkScalarRhsMapInput(6, scalarMap, x) && s.status().completed_frontier == 6 &&
          calls == before && !s.allocationAttemptsForTesting() && closed_fp_fixture::snapshot() == prior,
          "checked broadcast and scalar map use the full input only as a shape witness");
    Value out;
    expected = {7, bridgeAxis, nullptr, nullptr};
    expected.loan = &probe;
    check(s.strictTensorInputs(7, bridgeAxis, x, y, probe.parameter, &out, nullptr, Input{&w}) &&
          calls == before + 1 && s.allocationAttemptsForTesting() == 2 && out.data()[0] == -813 &&
          closed_fp_fixture::snapshot() == prior, "one fresh axis result and no materialized maps");
    expectShape(out, {2, 4});
    float scalar = 81;
    expected = {8, bridgeFull, nullptr, nullptr};
    expected.loan = &probe;
    check(s.strictTensorInputs(8, bridgeFull, x, y, probe.parameter, nullptr, &scalar, Input{&w}) &&
          calls == before + 2 && s.allocationAttemptsForTesting() == 2 && scalar == -813 &&
          closed_fp_fixture::snapshot() == prior, "full bridge issues only a scalar");
    expected = {};
  }

  const auto before = calls;
  Value out = owned;
  for (bool guard : {true, false}) {
    Session s({forced});
    Loan small;
    check(bool(s.borrow(1, {data, 3, 4, 12}, 3, 4, small)), "otherwise valid weight loan");
    auto status = guard ? s.checkBroadcastInputs(2, broadcast, Input{&small}, Input{&owned})
        : s.strictTensorInputs(2, bridgeAxis, Input{&owned}, Input{&owned}, 0, &out, nullptr, Input{&small});
    check(status.code == Code::invalid_value && status.failed_frontier == 2 &&
          !s.allocationAttemptsForTesting() && calls == before, "both frontiers require owned weights");
  }
  for (unsigned site = 0; site < 4; ++site) {
    Session s({forced});
    Loan a;
    float sink = 0;
    check(s.borrowRanked(1, {backing, 3, dims, 24}, 3, dims, a) &&
          s.checkBroadcastInputs(2, broadcast, Input{&w}, Input{&a}) &&
          s.publishScalar(3, 9, {&sink, 0, nullptr, 1, h::Access::read_write}), "expire full loan");
    const auto status = site == 0 ? s.checkBroadcastInputs(4, broadcast, Input{&w}, Input{&a})
        : site == 1 ? s.checkScalarRhsMapInput(4, scalarMap, Input{&a})
        : s.strictTensorInputs(4, bridgeAxis, site == 2 ? Input{&a} : Input{&owned},
                               site == 3 ? Input{&a} : Input{&owned}, 0, &out, nullptr, Input{&w});
    check(status.code == Code::invalid_value && status.failed_frontier == 4 &&
          status.completed_effect_frontier == 3 && sink == 9 && out.data() == owned.data() &&
          !s.allocationAttemptsForTesting() && calls == before, "all bridge uses recheck loan epochs");
  }
}

static void bridgeFaults(float *data) {
  const auto x = snapshot({2, 3, 4}, data), w = snapshot({3, 4}, data);
  const U dims[] = {2, 3, 4};
  const LoanProbe probe{data, x.data(), dims, nullptr, nullptr, w.data(), 0.5F};
  const auto prior = closed_fp_fixture::snapshot();
  enum Failure { broadcastFP, scalarFP, sinkFP, allocation, leaf, controls };
  for (auto fault : {broadcastFP, scalarFP, sinkFP, allocation, leaf, controls}) {
    Session s({forced});
    s.configureForTesting({fault == allocation ? 1u : 0u});
    Loan loan;
    Value out = x;
    float effect = -1;
    check(s.publishScalar(1, 7, {&effect, 0, nullptr, 1, h::Access::read_write}) &&
          s.borrowRanked(2, {data, 3, dims, 24}, 3, dims, loan), "effect and late read");
    const auto before = calls;
    expected = {5, bridgeAxis, nullptr, nullptr};
    expected.loan = &probe;
    expected.result = fault == leaf ? 0 : 1;
    expected.corrupt = fault == controls;
    failCapture = fault == broadcastFP ? 1 : fault == scalarFP ? 2 : fault == sinkFP ? 3 : 0;
    const U failed = fault == broadcastFP ? 3 : fault == scalarFP ? 4 : 5;
    const bool invoked = fault == leaf || fault == controls;
    const auto code = invoked ? Code::candidate_failure :
                      fault == allocation ? Code::allocation_failure : Code::unsupported_fp_environment;
    check(bool(s.checkBroadcastInputs(3, tensorSpec(Op::Broadcast, 2, 3, 1), Input{&w}, Input{&loan})) ==
              (failed > 3) &&
          bool(s.checkScalarRhsMapInput(4, tensorSpec(Op::Mul, 3), Input{&loan})) == (failed > 4),
          "bridge guard failure sticks at its original frontier");
    const auto status = s.strictTensorInputs(5, bridgeAxis, Input{&loan}, Input{&x}, probe.parameter,
                                             &out, nullptr, Input{&w});
    check(!failCapture && status.code == code && status.failed_frontier == failed &&
          status.completed_frontier + 1 == failed && status.completed_effect_frontier == 1 &&
          effect == 7 && !s.complete(6) && calls == before + unsigned(invoked) &&
          s.candidateReport().invocation_attempted == invoked && !s.candidateReport().value_issued &&
          out.data() == x.data() && closed_fp_fixture::snapshot() == prior,
          "failed bridge preserves the earlier effect, FP state and unissued output");
    expected = {};
  }
}

static void emptyBridges() {
  const auto x = snapshot({2, 0, 4}), w = snapshot({0, 4});
  const auto huge = snapshot({INT64_MAX, 0, INT64_MAX}), zero = snapshot({0});
  const auto before = calls;
  Session s({forced}), overflow({forced});
  Value out;
  float scalar = 17;
  check(s.strictTensor(1, bridgeFull, x, &x, 0, nullptr, &scalar, &w) &&
        std::bit_cast<unsigned>(scalar) == 0 && !s.allocationAttemptsForTesting() &&
        s.strictTensor(2, bridgeAxis, x, &x, 0, &out, nullptr, &w) &&
        s.candidateReport().actual == I::zero_reduction, "empty bridge has a positive zero identity");
  expectShape(out, {2, 4});
  for (unsigned i = 0; i != 8; ++i)
    check(std::bit_cast<unsigned>(out.data()[i]) == 0, "positive zero on every surviving coordinate");
  constexpr U outer = tensorSpec(Op::MappedSumAxis, 3, 3, 0, U(Op::Mul));
  Value empty;
  check(s.strictTensor(3, bridgedFusionSpec(outer, 2, 1), x, &x, 0, &empty, nullptr, &w) &&
        s.candidateReport().actual == I::empty_output, "surviving zero axis keeps the bridge empty");
  expectShape(empty, {0, 4});
  constexpr U fold = tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Mul));
  const auto old = out;
  check(overflow.strictTensor(1, bridgedFusionSpec(fold, 1, 1), huge, &huge, 0, &out, nullptr, &zero).code ==
            Code::extent_overflow && !overflow.allocationAttemptsForTesting() && out.data() == old.data() &&
        calls == before, "empty bridge cannot hide an oversized reduction output");
}

static void projectedMaps(float *data) {
  const auto large = snapshot({1, 2, 3, 2}, data), small = snapshot({2, 3}, data);
  const U guard = tensorSpec(Op::Broadcast, 2, 4, 1);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for projections");
  const auto prior = closed_fp_fixture::snapshot();
  for (auto op : {Op::Add, Op::Sub, Op::Mul, Op::Div}) {
    Session s({forced});
    const auto before = calls;
    expected = {2, tensorSpec(op, 4, 2, 1, 128), &large, &small};
    check(bool(s.checkBroadcast(1, guard, small, large)) && s.status().completed_frontier == 1 &&
          !s.allocationAttemptsForTesting() && calls == before && closed_fp_fixture::snapshot() == prior,
          "producer retires its checks without a buffer or leaf");
    const auto report = s.candidateReport();
    check(report.frontier == 1 && report.requested == forced && report.actual == I::none &&
          report.numeric == h::Numeric::strict_f32 && report.code == Code::ok &&
          !report.invocation_attempted && !report.actual_threads && !report.value_issued,
          "guard receipt does not claim an invocation or a physical value");
    Value out;
    check(bool(s.strictTensor(2, expected.spec, large, &small, 0, &out, nullptr)) &&
          calls == before + 1 && s.allocationAttemptsForTesting() == 3 &&
          s.candidateReport().actual == I::generated_strict_tensor &&
          s.candidateReport().value_issued && s.status().completed_frontier == 2 &&
          out.data()[0] == -813 && large.data()[0] == 2 && small.data()[0] == 2 &&
          closed_fp_fixture::snapshot() == prior, "one fresh projected leaf at consumer frontier");
    expectShape(out, {1, 2, 3, 2});
  }
  const auto empty = snapshot({INT64_MAX, INT64_MAX, 0, 2});
  const auto tail = snapshot({2}, data);
  Session zero({forced});
  Value out;
  const auto before = calls;
  check(bool(zero.checkBroadcast(1, tensorSpec(Op::Broadcast, 1, 4, 3), tail, empty)) &&
        !zero.allocationAttemptsForTesting() &&
        bool(zero.strictTensor(2, tensorSpec(Op::Mul, 4, 1, 3, 128), empty, &tail, 0, &out, nullptr)) &&
        zero.candidateReport().actual == I::empty_output && zero.candidateReport().value_issued &&
        !zero.candidateReport().invocation_attempted && calls == before &&
        closed_fp_fixture::snapshot() == prior, "huge empty projection never issues a leaf");
  expectShape(out, {INT64_MAX, INT64_MAX, 0, 2});
  check(!std::fesetround(rounding), "restore caller rounding after projections");
}

static void scalarRhsGuards(const Value &x) {
  const auto huge = snapshot({INT64_MAX, INT64_MAX, 0});
  const auto before = calls;
  std::fenv_t saved;
  check(!std::fegetenv(&saved) && !std::fesetround(FE_DOWNWARD) && !std::feraiseexcept(FE_INEXACT),
        "set caller FP state for scalar RHS guards");
  const auto prior = closed_fp_fixture::snapshot();
  for (auto *a : {&x, &huge}) {
    for (auto op : {Op::Add, Op::Sub, Op::Mul, Op::Div}) {
      for (bool fault : {false, true}) {
        Session s({forced});
        s.configureForTesting({1});
        float published = 0;
        h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
        check(bool(s.publishScalar(1, 42, sink)), "prior publication before scalar RHS guard");
        failCapture = fault ? 1 : 0;
        const auto status = s.checkScalarRhsMap(2, tensorSpec(op, a->rank()), *a);
        const auto report = s.candidateReport();
        check(status.code == (fault ? Code::unsupported_fp_environment : Code::ok) &&
              status.completed_frontier == (fault ? 1u : 2u) && status.completed_effect_frontier == 1 &&
              report.code == status.code && report.frontier == 2 && report.requested == forced &&
              report.numeric == h::Numeric::strict_f32 && report.actual == I::none &&
              !report.invocation_attempted && !report.actual_threads && !report.value_issued &&
              !s.allocationAttemptsForTesting() && calls == before && !failCapture && a->valid() &&
              closed_fp_fixture::snapshot() == prior, "strict guard only, even for a late zero");
        if (fault)
          check(status.failed_frontier == 2 && !s.publishScalar(3, -1, sink) && published == 42,
                "guard FP failure keeps prior effects and blocks later publication");
      }
    }
  }
  check(!std::fesetenv(&saved), "restore caller FP state after scalar RHS guards");
}

static void fusedMaps(float *data) {
  const auto v = snapshot({24}, data);
  const auto x = snapshot({2, 1, 1, 3, 1, 4, 1, 1}, data);
  const auto y = snapshot({2, 1, 1, 3, 1, 4, 1, 1}, data);
  const auto middle = snapshot({3, 1, 4}, data), head = snapshot({2, 1}, data);
  const auto tail = snapshot({1}, data);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for fused maps");
  const auto prior = closed_fp_fixture::snapshot();
  auto apply = [&](Op map, const Value &a, const Value &b, Op kind, U axis = 0, U offset = 0) {
    Session s({forced});
    const bool full = kind == Op::MappedSum;
    const bool project = b.rank() < a.rank();
    const auto before = calls;
    const U dense = tensorSpec(kind, a.rank(), a.rank(), axis, U(map));
    const U terminal = project ? 3 : 2;
    expected = {terminal, project ? projectedFusionSpec(dense, b.rank(), offset) : dense, &a, &b};
    const h::TensorSignature sig(expected.spec);
    check(sig.valid() && sig.fusedMap() && !sig.binaryMap() && !sig.projected() &&
          sig.projectedFusion() == project && sig.projection_axis == offset &&
          sig.rank == a.rank() && sig.rhs_rank == b.rank() && sig.axis == axis && sig.axis2 == U(map) &&
          sig.mapPair() == (kind == Op::MapPair) && sig.mappedSum() == (kind != Op::MapPair),
          "fused signatures are distinct from maps and only mapped sums reduce");
    if (project) {
      check(s.checkBroadcast(1, tensorSpec(Op::Broadcast, b.rank(), a.rank(), offset), b, a) &&
            s.status().completed_frontier == 1 && !s.candidateReport().value_issued &&
            !s.allocationAttemptsForTesting() && calls == before && closed_fp_fixture::snapshot() == prior,
            "broadcast checks retire before the dense shape guard");
    }
    const auto status = s.checkMap(terminal - 1, tensorSpec(map, a.rank(), a.rank()), a, project ? a : b);
    const auto guard = s.candidateReport();
    check(status && status.completed_frontier == terminal - 1 && calls == before &&
          guard.frontier == terminal - 1 && guard.actual == I::none && guard.numeric == h::Numeric::strict_f32 &&
          !guard.invocation_attempted && !guard.actual_threads && !guard.value_issued &&
          !s.allocationAttemptsForTesting() && closed_fp_fixture::snapshot() == prior,
          "map checks retire without scratch, invocation or a value");
    Value out;
    float scalar = 53;
    check(bool(s.strictTensor(terminal, expected.spec, a, &b, 0, full ? nullptr : &out,
                              full ? &scalar : nullptr)) &&
          calls == before + 1 && s.status().completed_frontier == terminal &&
          s.allocationAttemptsForTesting() == (full ? 0u : out.rank() > 2 ? 3u : 2u) &&
          s.candidateReport().actual == I::generated_strict_tensor &&
          s.candidateReport().numeric == h::Numeric::strict_f32 &&
          s.candidateReport().invocation_attempted && s.candidateReport().value_issued &&
          closed_fp_fixture::snapshot() == prior && a.data()[0] == 2 && b.data()[0] == 2 &&
          (full ? scalar : out.data()[0]) == -813, "one issued result at the consumer frontier");
    return out;
  };
  for (auto map : {Op::Add, Op::Mul, Op::Sub, Op::Div}) {
    apply(map, v, v, Op::MappedSum);
    apply(map, x, y, Op::MappedSum);
    apply(map, x, tail, Op::MappedSum, 0, 7);
    expectShape(apply(map, x, middle, Op::MappedSumAxis, 5, 3), {2, 1, 1, 3, 1, 1, 1});
    expectShape(apply(map, x, head, Op::MappedSumAxis, 3), {2, 1, 1, 1, 4, 1, 1});
    expectShape(apply(map, x, y, Op::MappedSumAxis, 3), {2, 1, 1, 1, 4, 1, 1});
    expectShape(apply(map, x, x, Op::MappedSumAxis, 7), {2, 1, 1, 3, 1, 4, 1});
    for (auto consumer : {Op::Add, Op::Mul, Op::Sub, Op::Div}) {
      expectShape(apply(map, v, v, Op::MapPair, U(consumer)), {24});
      expectShape(apply(map, x, y, Op::MapPair, U(consumer)), {2, 1, 1, 3, 1, 4, 1, 1});
      expectShape(apply(map, x, middle, Op::MapPair, U(consumer), 3), {2, 1, 1, 3, 1, 4, 1, 1});
    }
  }
  check(!std::fesetround(rounding), "restore caller rounding after fused maps");
}

static void emptyMappedSums() {
  const auto huge = snapshot({INT64_MAX, 0, INT64_MAX}), zero = snapshot({2, 0, 3});
  const auto before = calls;
  constexpr U guard = tensorSpec(Op::Div, 3, 3);
  constexpr U full = tensorSpec(Op::MappedSum, 3, 3, 0, U(Op::Div));
  constexpr U axis = tensorSpec(Op::MappedSumAxis, 3, 3, 1, U(Op::Div));
  Session s({forced});
  float scalar = -47;
  check(s.checkMap(1, guard, huge, huge) &&
        s.strictTensor(2, full, huge, &huge, 0, nullptr, &scalar) &&
        std::bit_cast<unsigned>(scalar) == 0 && s.candidateReport().actual == I::zero_reduction &&
        !s.allocationAttemptsForTesting(), "full empty mapped sum is scalar +0");
  Value out;
  check(s.checkMap(3, guard, huge, huge) &&
        s.strictTensor(4, tensorSpec(Op::MappedSumAxis, 3, 3, 0, U(Op::Div)),
                       huge, &huge, 0, &out, nullptr) &&
        s.candidateReport().actual == I::empty_output, "surviving zero axis keeps the output empty");
  expectShape(out, {0, INT64_MAX});
  check(s.checkMap(5, guard, zero, zero) &&
        s.strictTensor(6, axis, zero, &zero, 0, &out, nullptr) &&
        s.candidateReport().actual == I::zero_reduction, "disappearing zero axis");
  expectShape(out, {2, 3});
  for (unsigned i = 0; i != 6; ++i)
    check(std::bit_cast<unsigned>(out.data()[i]) == 0, "each empty mapped fold starts at +0");
  Session overflow({forced});
  const auto old = out;
  check(overflow.checkMap(1, guard, huge, huge) &&
        overflow.strictTensor(2, axis, huge, &huge, 0, &out, nullptr).code == Code::extent_overflow &&
        overflow.status().completed_frontier == 1 && overflow.status().failed_frontier == 2 &&
        !overflow.allocationAttemptsForTesting() && out.data() == old.data() &&
        !overflow.candidateReport().value_issued && calls == before,
        "only the consumer loses the zero and must refuse its oversized output before allocation");
  for (unsigned capture : {1u, 2u}) {
    Session failure({forced});
    failCapture = capture;
    scalar = -47;
    check(bool(failure.checkMap(1, guard, huge, huge)) == (capture == 2) &&
          failure.strictTensor(2, full, huge, &huge, 0, nullptr, &scalar).code ==
              Code::unsupported_fp_environment &&
          !failCapture && failure.status().failed_frontier == capture && scalar == -47 &&
          !failure.allocationAttemptsForTesting() && calls == before,
          "empty full sum cannot bypass either FP scope");
  }
}

static void emptyMapPairs() {
  const auto huge = snapshot({INT64_MAX, INT64_MAX, 0});
  constexpr U guard = tensorSpec(Op::Div, 3, 3);
  constexpr U pair = tensorSpec(Op::MapPair, 3, 3, U(Op::Mul), U(Op::Div));
  const auto before = calls;
  for (unsigned capture : {0u, 1u, 2u}) {
    Session s({forced});
    Value out;
    failCapture = capture;
    check(bool(s.checkMap(1, guard, huge, huge)) == (capture != 1) &&
          !s.allocationAttemptsForTesting(), "empty map guard retains its own FP scope");
    const auto status = s.strictTensor(2, pair, huge, &huge, 0, &out, nullptr);
    const auto report = s.candidateReport();
    check(!failCapture && calls == before && !report.invocation_attempted &&
          s.allocationAttemptsForTesting() == (capture == 1 ? 0u : 2u),
          "late zero keeps only the result descriptor and extra extents, never a leaf");
    if (capture) {
      check(status.code == Code::unsupported_fp_environment && status.failed_frontier == capture &&
            status.completed_frontier + 1 == capture && !report.value_issued && !out.valid(),
            "neither FP scope may be skipped for an empty pair");
    } else {
      check(status && status.completed_frontier == 2 && report.actual == I::empty_output &&
            report.value_issued, "empty pair is not a reduction");
      expectShape(out, {INT64_MAX, INT64_MAX, 0});
    }
  }
}

static void emptyProjectedFusions(float *data) {
  const auto huge = snapshot({INT64_MAX, INT64_MAX, 0}), tail = snapshot({0});
  const auto zero = snapshot({2, 3, 0}), head = snapshot({2, 3}, data);
  const auto before = calls;
  constexpr U map = tensorSpec(Op::Div, 3, 3);
  constexpr U full = tensorSpec(Op::MappedSum, 3, 3, 0, U(Op::Div));
  constexpr U axis = tensorSpec(Op::MappedSumAxis, 3, 3, 2, U(Op::Div));
  constexpr U pair = tensorSpec(Op::MapPair, 3, 3, U(Op::Mul), U(Op::Div));
  const auto guards = [&](Session &s) {
    return s.checkBroadcast(1, tensorSpec(Op::Broadcast, 1, 3, 2), tail, huge) &&
           s.checkMap(2, map, huge, huge) && !s.allocationAttemptsForTesting();
  };
  for (unsigned capture : {0u, 1u, 2u, 3u}) {
    Session s({forced});
    float scalar = -47;
    failCapture = capture;
    check(guards(s) == (!capture || capture == 3), "empty projection guards retain FP checks");
    const auto status = s.strictTensor(3, projectedFusionSpec(full, 1, 2), huge, &tail,
                                       0, nullptr, &scalar);
    check(!failCapture && !s.allocationAttemptsForTesting() && calls == before &&
          !s.candidateReport().invocation_attempted, "empty projected fold has no leaf or allocation");
    if (capture) {
      check(status.code == Code::unsupported_fp_environment && status.failed_frontier == capture &&
            status.completed_frontier + 1 == capture && !s.candidateReport().value_issued && scalar == -47,
            "FP failure at any original site blocks the scalar result");
    } else {
      check(status && s.candidateReport().actual == I::zero_reduction &&
            std::bit_cast<unsigned>(scalar) == 0, "full projected empty sum is scalar +0");
    }
  }
  Session empty({forced}), overflow({forced}), reduction({forced});
  Value out = head;
  check(guards(overflow) &&
        overflow.strictTensor(3, projectedFusionSpec(axis, 1, 2), huge, &tail, 0, &out, nullptr).code ==
            Code::extent_overflow && overflow.status().completed_frontier == 2 &&
        overflow.status().failed_frontier == 3 && !overflow.allocationAttemptsForTesting() &&
        out.data() == head.data(), "only the sink loses the zero and exposes overflow");
  check(guards(empty) &&
        empty.strictTensor(3, projectedFusionSpec(pair, 1, 2), huge, &tail, 0, &out, nullptr) &&
        empty.candidateReport().actual == I::empty_output, "empty projected map pair");
  expectShape(out, {INT64_MAX, INT64_MAX, 0});
  check(reduction.checkBroadcast(1, tensorSpec(Op::Broadcast, 2, 3), head, zero) &&
        reduction.checkMap(2, map, zero, zero) &&
        reduction.strictTensor(3, projectedFusionSpec(axis, 2, 0), zero, &head, 0, &out, nullptr) &&
        reduction.candidateReport().actual == I::zero_reduction && calls == before,
        "empty reduction outside the projection skips even a nonempty RHS");
  expectShape(out, {2, 3});
  for (unsigned i = 0; i != 6; ++i)
    check(std::bit_cast<unsigned>(out.data()[i]) == 0, "projected empty axis fold starts at +0");
}

static void producerFaults(float *data) {
  const auto x = snapshot({1, 2, 3, 2}, data), small = snapshot({2, 3}, data);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding before faults");
  const auto prior = closed_fp_fixture::snapshot();

  // Keep one prior effect. Suppressed producers have no allocation fault
  // opportunity, but their original numerical scopes remain fallible.
  enum class Failure { producerFP, consumerFP, allocation, leaf, controls };
  auto fault = [&](U spec, Failure failure, unsigned allocation = 0) {
    const h::TensorSignature sig(spec);
    const bool full = sig.op == Op::MappedSum || sig.op == Op::ProjectedMappedSum;
    const auto &rhs = sig.projected() || sig.projectedFusion() ? small : x;
    const U terminal = sig.projectedFusion() ? 4 : 3;
    Session s({forced});
    s.configureForTesting({allocation});
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "earlier publication");
    Value result = small;
    float scalar = 53;
    const auto priorCalls = calls;
    const bool first = failure == Failure::producerFP;
    const bool fp = first || failure == Failure::consumerFP;
    const bool invoke = failure == Failure::leaf || failure == Failure::controls;
    const auto code = fp ? Code::unsupported_fp_environment :
                      invoke ? Code::candidate_failure : Code::allocation_failure;
    expected = {terminal, spec, &x, &rhs, failure == Failure::leaf ? 0u : 1u,
                failure == Failure::controls};
    if (sig.projectedFusion())
      check(bool(s.checkBroadcast(2, tensorSpec(Op::Broadcast, 2, 4, 1), small, x)),
            "projection precedes the map guard");
    failCapture = first ? 1 : fp ? 2 : 0;
    const auto guard = sig.projected()
        ? s.checkBroadcast(2, tensorSpec(Op::Broadcast, 2, 4, 1), small, x)
        : s.checkMap(terminal - 1, tensorSpec(Op::Div, 4, 4), x, x);
    check(bool(guard) == !first &&
          !s.allocationAttemptsForTesting(), "producer FP failure precedes consumer allocation");
    const auto status = s.strictTensor(terminal, spec, x, &rhs, 0, full ? nullptr : &result,
                                       full ? &scalar : nullptr);
    const auto report = s.candidateReport();
    check(!failCapture && status.code == code && status.failed_frontier == terminal - first &&
          status.completed_frontier + 1 == status.failed_frontier &&
          status.completed_effect_frontier == 1 && report.frontier == status.failed_frontier &&
          report.code == code && report.invocation_attempted == invoke && !report.value_issued &&
          calls == priorCalls + invoke && result.data() == small.data() && scalar == 53 &&
          x.data()[0] == 2 && s.allocationAttemptsForTesting() ==
              (allocation ? allocation : (first || full) ? 0u : 3u) &&
          !s.publishScalar(terminal + 1, -5, sink) && published == 42 && closed_fp_fixture::snapshot() == prior,
          "exact failure frontier, sticky prefix, caller state and old output preserved");
  };
  constexpr U full = tensorSpec(Op::MappedSum, 4, 4, 0, U(Op::Div));
  constexpr U axis = tensorSpec(Op::MappedSumAxis, 4, 4, 1, U(Op::Div));
  constexpr U pair = tensorSpec(Op::MapPair, 4, 4, U(Op::Sub), U(Op::Div));
  for (U spec : {tensorSpec(Op::Div, 4, 2, 1, 128), full, axis, pair,
                 projectedFusionSpec(full, 2, 1), projectedFusionSpec(axis, 2, 1),
                 projectedFusionSpec(pair, 2, 1)}) {
    fault(spec, Failure::producerFP);
    fault(spec, Failure::consumerFP);
    if (spec != full && spec != projectedFusionSpec(full, 2, 1))
      for (unsigned i = 1; i <= 3; ++i) fault(spec, Failure::allocation, i);
    fault(spec, Failure::leaf);
    fault(spec, Failure::controls);
  }
  check(!std::fesetround(rounding), "restore caller rounding after faults");
}

static void scalarMaps() {
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for scalar maps");
  const auto prior = closed_fp_fixture::snapshot();
  for (auto op : {Op::ScalarSub, Op::ScalarDiv, Op::ScalarSqrt, Op::ScalarExp, Op::ScalarIterate}) {
    const bool loop = op == Op::ScalarIterate;
    const bool host = op == Op::ScalarExp;
    for (unsigned mode = 0; mode < 5; ++mode) {
      Session s({forced});
      s.configureForTesting({1});
      float published = 0;
      h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
      check(bool(s.publishScalar(1, 42, sink)), "earlier scalar publication");
      float slot = -0.F;
      expected = {2, tensorSpec(op, 0), nullptr, nullptr, mode == 1 ? 0u : mode == 2 ? 2u : 1u, mode == 3};
      expected.scalar_slot = &slot;
      if (mode == 4) expected.reenter = &s;
      const auto before = calls;
      errno = EDOM;
      expected.trips = mode == 0 ? 0 : mode == 4 ? INT64_MAX : 17;
      const float y = std::bit_cast<float>(0x80000001u);
      const auto status = loop ? s.strictIterate(2, slot, y, expected.trips, slot)
                               : s.strictScalarMap(2, expected.spec, slot, y, slot);
      const auto report = s.candidateReport();
      const auto code = !mode ? Code::ok : mode == 4 ? Code::reentrant_use : Code::candidate_failure;
      check((!host || errno == EDOM) && status.code == code && calls == before + 1 &&
            !s.allocationAttemptsForTesting() && closed_fp_fixture::snapshot() == prior &&
            status.completed_effect_frontier == 1 && status.publications == 1 &&
            report.code == code && report.frontier == 2 && report.actual_threads == 1 &&
            report.invocation_attempted && report.value_issued == !mode &&
            report.actual == (loop ? I::generated_strict_scalar_iterate :
                              host ? I::generated_host_libm_scalar_exp : I::generated_strict_scalar_map) &&
            report.numeric == (host ? h::Numeric::host_libm_f32 : h::Numeric::strict_f32),
            "single scalar attempt, exact profile and effect prefix, caller controls restored");
      if (!mode) check(slot == -813 && status.completed_frontier == 2 && !status.failed_frontier,
                       "successful invocation issues the private result");
      else check(std::bit_cast<unsigned>(slot) == 0x80000000u &&
                 status.failed_frontier == 2 && status.completed_frontier == 1 &&
                 !s.publishScalar(3, slot, sink) && published == 42,
                 "partial scratch discarded; prior effect and old scalar slot survive");
    }
  }
  check(!std::fesetround(rounding), "restore caller rounding after scalar maps");
}

static void tensorIterationBypasses() {
  const auto before = calls;
  const auto prior = closed_fp_fixture::snapshot();
  auto bypass = [&](std::initializer_list<U> dims, U trips, float *data, bool field,
                    const Value *matrix = nullptr, Op contract = Op::ContractIterate) {
    const U spec = matrix ? tensorSpec(contract, dims.size(), 2, 1)
                          : tensorSpec(Op::TensorIterate, dims.size(), field ? dims.size() : 0);
    Value held;
    {
      const auto seed = snapshot(dims, data);
      const auto invariant = field ? snapshot(dims, data) : Value{};
      auto invoke = [&](Session &s, Value &out) {
        if (matrix) return s.strictIterateContract(1, spec, seed, *matrix, trips, out);
        return field ? s.strictIterateTensorField(1, spec, seed, invariant, trips, out)
                     : s.strictIterateTensor(1, spec, seed, -0.F, trips, out);
      };
      Session s({forced});
      s.configureForTesting({1});
      check(bool(invoke(s, held)) &&
            held.data() == seed.data() && !s.allocationAttemptsForTesting() &&
            s.candidateReport().actual == (trips ? I::empty_output : I::zero_iterations) &&
            !s.candidateReport().invocation_attempted && !s.candidateReport().actual_threads &&
            s.candidateReport().value_issued && !s.status().completed_effect_frontier &&
            bool(s.complete(2)), "checked immutable forwarding without allocation or execution");
      Session consume({forced});
      Value taken;
      check(consume.consumeTensor(1, tensorSpec(Op::Add, dims.size()), held, nullptr, 1, taken).code ==
                Code::invalid_value && held.valid() && held.data() == seed.data() && !taken.valid(),
            "a retained handle cannot be consumed while the seed remains live");
      Session fault({forced});
      Value out;
      failCapture = 1;
      check(invoke(fault, out).code == Code::unsupported_fp_environment && !failCapture && !out.valid() &&
            !fault.candidateReport().value_issued && !fault.allocationAttemptsForTesting(),
            "no bypass may skip FP validation");
    }
    expectShape(held, dims);
    if (data) {
      data[0] = data[1] = 9;
      check(std::bit_cast<unsigned>(held.data()[0]) == 0x80000000u &&
            std::bit_cast<unsigned>(held.data()[1]) == 0x7fa12345u,
            "retained signed zero and signaling NaN outlive the seed and its session");
    }
    check(calls == before && closed_fp_fixture::snapshot() == prior, "no leaf or stale FP state");
  };
  float data[24]{};
  for (bool field : {false, true}) {
    data[0] = -0.F;
    data[1] = std::bit_cast<float>(0x7fa12345u);
    bypass({2}, 0, data, field);
    bypass({INT64_MAX, INT64_MAX, 0}, 0, nullptr, field);
    bypass({INT64_MAX, INT64_MAX, 0}, INT64_MAX, nullptr, field);
  }
  const auto matrix = snapshot({2, 2}, data), zero = snapshot({0, 0});
  data[0] = -0.F;
  data[1] = std::bit_cast<float>(0x7fa12345u);
  bypass({2}, 0, data, false, &matrix);
  bypass({INT64_MAX, INT64_MAX, 0, 2}, INT64_MAX, nullptr, false, &matrix);
  bypass({INT64_MAX, INT64_MAX, 0}, INT64_MAX, nullptr, false, &zero);
  data[0] = -0.F;
  data[1] = std::bit_cast<float>(0x7fa12345u);
  bypass({3, 2}, 0, data, false, &matrix, Op::SlicedContractIterate);
  bypass({INT64_MAX, INT64_MAX, 0, 2}, INT64_MAX, nullptr, false, &matrix, Op::SlicedContractIterate);
  bypass({INT64_MAX, INT64_MAX, 0}, INT64_MAX, nullptr, false, &zero, Op::SlicedContractIterate);

  Session s({forced});
  Loan loan;
  Value out;
  check(bool(s.borrow(1, {data, 1, 2, 2}, 1, 2, loan)) &&
        s.strictTensorInputs(2, tensorSpec(Op::TensorIterate, 2), Input{&loan}, {}, 3,
                             &out, nullptr).code == Code::invalid_value &&
        !out.valid() && calls == before, "a valid loan cannot authorize a count-less iteration");
  Session scalar({forced});
  Loan live;
  check(scalar.borrow(1, {data, 1, 2, 2}, 1, 2, live) &&
        scalar.strictIterateTensorInput(2, tensorSpec(Op::TensorIterate, 2, 2),
                                        Input{&live}, 3, 0, out).code == Code::invalid_value &&
        !out.valid() && !scalar.allocationAttemptsForTesting() && calls == before,
        "a loan and scalar cannot authorize a field tag");
  Session contract({forced});
  Loan borrowed;
  check(contract.borrow(1, {data, 2, 2, 4}, 2, 2, borrowed) &&
        contract.strictTensorInputs(2, tensorSpec(Op::ContractIterate, 2, 2),
                                    Input{&borrowed}, Input{&matrix}, 0, &out, nullptr).code ==
            Code::invalid_value && !out.valid() && !contract.allocationAttemptsForTesting() &&
        calls == before, "a live loan cannot enter a whole-state recurrence");
}

static void tensorIterationLoans() {
  const auto before = calls;
  const auto prior = closed_fp_fixture::snapshot();
  float data[24] = {-0.F, std::bit_cast<float>(0x7fa12345u)};
  const auto old = snapshot({1}, data);
  auto bypass = [&](std::initializer_list<U> dims, U trips, bool empty) {
    const U spec = tensorSpec(Op::TensorIterate, dims.size());
    const h::RankedResourceView view{empty ? nullptr : data, dims.size(), dims.begin(), empty ? 0u : 2u};
    const U attempts = 1 + (dims.size() > 2) + !empty; // handle, optional extents and payload
    auto reject = [&](U tag, U count, Code code, U allocation = 0) {
      Session s({forced});
      Loan loan;
      Value out = old;
      s.configureForTesting({allocation});
      check(bool(s.borrowRanked(1, view, view.rank, view.extents, loan)), "loan before refusal");
      const bool capture = code == Code::unsupported_fp_environment;
      if (capture) failCapture = 1;
      check(s.strictIterateTensorInput(2, tag, Input{&loan}, 3, count, out).code == code &&
            s.status().failed_frontier == 2 && s.status().completed_frontier == 1 &&
            !failCapture && s.allocationAttemptsForTesting() == (capture ? attempts : allocation) &&
            !s.candidateReport().value_issued && !s.candidateReport().invocation_attempted &&
            out.data() == old.data() && !s.complete(3), "checked failure before issuing a loan result");
    };
    reject(spec, U{1} << 63, Code::extent_overflow);
    reject(tensorSpec(Op::TensorIterate, 8), trips, Code::shape_mismatch);
    for (U i = 1; i <= attempts; ++i) reject(spec, trips, Code::allocation_failure, i);
    reject(spec, trips, Code::unsupported_fp_environment);

    Value held;
    {
      Session s({forced}), foreign({forced});
      Loan loan;
      Value out = old;
      check(s.borrowRanked(1, view, view.rank, view.extents, loan) &&
            foreign.strictIterateTensorInput(2, spec, Input{&loan}, 3, trips, out).code ==
                Code::invalid_value && !foreign.allocationAttemptsForTesting() && out.data() == old.data(),
            "another session cannot use even a bypassed loan");
      check(s.strictIterateTensorInput(2, spec, Input{&loan}, 3, trips, held) &&
            s.allocationAttemptsForTesting() == attempts && s.candidateReport().value_issued &&
            s.candidateReport().actual == (trips ? I::empty_output : I::zero_iterations) &&
            !s.candidateReport().invocation_attempted && !s.candidateReport().actual_threads,
            "one owned bypass result without invoking the leaf");
      check(s.publishScalar(3, 9, {data, 0, nullptr, 1, h::Access::read_write}) &&
            s.strictIterateTensorInput(4, spec, Input{&loan}, 3, trips, out).code == Code::invalid_value &&
            s.status().completed_effect_frontier == 3 && s.status().failed_frontier == 4 &&
            s.allocationAttemptsForTesting() == attempts && out.data() == old.data() && data[0] == 9,
            "a scalar publication ends the loan but preserves the earlier result");
    }
    expectShape(held, dims);
    if (!empty)
      check(held.data() != data && std::bit_cast<unsigned>(held.data()[0]) == 0x80000000u &&
            std::bit_cast<unsigned>(held.data()[1]) == 0x7fa12345u,
            "zero-trip result preserves exact bits after publication and session teardown");
    check(calls == before && closed_fp_fixture::snapshot() == prior, "no bypass leaf or FP leaks");
  };
  bypass({2}, 0, false);
  bypass({INT64_MAX, INT64_MAX, 0}, 0, true);
  bypass({INT64_MAX, INT64_MAX, 0}, INT64_MAX, true);

  Session s({forced});
  Loan matrix;
  Value out = old;
  check(s.borrow(1, {data, 1, 2, 2}, 1, 2, matrix) &&
        s.publish(2, snapshot({0, 2}), {nullptr, 0, 2, 0, h::Access::read_write}) &&
        s.strictIterateTensorInput(3, tensorSpec(Op::TensorIterate, 2), Input{&matrix},
                                   3, 1, out).code == Code::invalid_value &&
        !s.allocationAttemptsForTesting() && out.data() == old.data() && calls == before,
        "an empty publication also forbids positive-step execution on an earlier loan");
}

static void tensorIterationExecution(float *data) {
  const U dims[] = {2, 1, 2, 1, 3, 1, 2, 1};
  const LoanProbe probe{data, nullptr, dims};
  const auto seed = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, data);
  float values[24] = {7};
  const auto field = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, values);
  const auto matrix = snapshot({2, 2}, values);
  const auto right = snapshot({1, 1}, values);
  const auto old = snapshot({1}, data);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for tensor iteration");
  const auto prior = closed_fp_fixture::snapshot();
  enum class Fault { none, allocation, capture, refused, unexpected, controls, reentry };
  enum class Form { scalar, loan, distinctField, sameField, contract, slice };
  const auto allocations = [](Form form) {
    // Rank-eight state (header, extents, payload), plus a second state
    // or a rank-one spare (header, payload) for multi-trip contractions.
    return form == Form::contract ? 6u : form == Form::slice ? 5u : 3u;
  };
  auto exercise = [&](Form form, Fault fault, unsigned allocation = 0) {
    const bool borrow = form == Form::loan;
    const bool contract = form == Form::contract || form == Form::slice;
    const Value *rhs = form == Form::slice ? &right : contract ? &matrix :
                       form == Form::distinctField ? &field : form == Form::sameField ? &seed : nullptr;
    const U spec = form == Form::slice ? tensorSpec(Op::SlicedContractIterate, 8, 2, 1, 1)
                 : contract ? tensorSpec(Op::ContractIterate, 8, 2, 0, 1)
                 : tensorSpec(Op::TensorIterate, 8, rhs ? 8 : 0);
    Session s({forced});
    s.configureForTesting({allocation});
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)), "earlier scalar publication");
    Loan loan;
    if (borrow)
      check(s.borrowRanked(2, {data, 8, dims, 24}, 8, dims, loan) &&
            !s.allocationAttemptsForTesting(), "borrow in the current publication epoch");
    const U f = borrow ? 3 : 2;
    Value out = old;
    const bool success = fault == Fault::none;
    const bool invoke = fault != Fault::allocation && fault != Fault::capture;
    const auto code = success ? Code::ok : allocation ? Code::allocation_failure :
                      fault == Fault::capture ? Code::unsupported_fp_environment :
                      fault == Fault::reentry ? Code::reentrant_use : Code::candidate_failure;
    expected = {f, spec, borrow ? nullptr : &seed, rhs};
    if (borrow) expected.loan = &probe;
    expected.trips = success ? INT64_MAX : 17; // strong double checks transport; no trip execution
    expected.result = fault == Fault::refused ? 0u : fault == Fault::unexpected ? 2u : 1u;
    expected.corrupt = fault == Fault::controls;
    expected.unissued = &out;
    if (fault == Fault::reentry) expected.reenter = &s;
    if (fault == Fault::capture) failCapture = 1;
    const auto before = calls;
    const float invariant = std::bit_cast<float>(0x80000001u);
    const auto status = contract ? s.strictIterateContract(f, spec, seed, *rhs, expected.trips, out)
        : rhs ? s.strictIterateTensorField(f, spec, seed, *rhs, expected.trips, out)
        : borrow ? s.strictIterateTensorInput(f, spec, Input{&loan}, invariant, expected.trips, out)
                 : s.strictIterateTensor(f, spec, seed, invariant, expected.trips, out);
    const auto report = s.candidateReport();
    check(!failCapture && status.code == code && status.completed_effect_frontier == 1 &&
          status.publications == 1 && report.frontier == f && report.code == code &&
          report.requested == forced && report.numeric == h::Numeric::strict_f32 &&
          report.actual == (!invoke ? I::none : contract ? I::generated_strict_contract_iterate
                                                        : I::generated_strict_tensor_iterate) &&
          report.invocation_attempted == invoke && report.actual_threads == unsigned(invoke) &&
          report.value_issued == success && calls == before + invoke &&
          s.allocationAttemptsForTesting() == (allocation ? allocation : allocations(form)) &&
          matrix.data()[0] == 7 && right.data()[0] == 7 &&
          seed.data()[0] == 2 && field.data()[0] == 7 && old.data()[0] == 2 && data[0] == 2 &&
          closed_fp_fixture::snapshot() == prior, "checked tensor iteration, isolated scratch and FP scope");
    if (success) {
      expectShape(out, {2, 1, 2, 1, 3, 1, 2, 1});
      check(status.completed_frontier == f && !status.failed_frontier &&
            (!contract || (out.data() == expected.contract_output && out.data()[23] == -814)) &&
            out.data() != seed.data() && out.data() != old.data() && out.data()[0] == -813 &&
            bool(s.complete(f + 1)), "one owned result issued only after successful completion");
    } else {
      check(status.failed_frontier == f && status.completed_frontier == f - 1 && out.data() == old.data() &&
            !s.strictIterateTensor(f + 1, tensorSpec(Op::TensorIterate, 8), seed, 3, 0, out) &&
            out.data() == old.data() &&
            !s.publishScalar(f + 2, -1, sink) && published == 42 && s.candidateReport().frontier == f,
            "failed tensor iteration discards partial writes and keeps the prior prefix");
    }
  };
  for (auto form : {Form::scalar, Form::loan, Form::distinctField, Form::sameField,
                    Form::contract, Form::slice}) {
    for (unsigned i = 1; i <= allocations(form); ++i)
      exercise(form, Fault::allocation, i);
    for (auto fault : {Fault::none, Fault::capture, Fault::refused, Fault::unexpected,
                       Fault::controls, Fault::reentry}) exercise(form, fault);
  }
  check(!std::fesetround(rounding), "restore caller rounding after tensor iteration");
}

static void contractIterationDestinations(float *data) {
  const auto matrix = snapshot({2, 2}, data);
  const auto prior = closed_fp_fixture::snapshot();
  for (U side : {0u, 1u}) {
    for (U axis : {0u, 1u}) {
      for (U count : {1u, 2u, 3u}) {
        auto run = [&](const Value &seed, Op op = Op::ContractIterate) {
          const auto before = calls;
          Session s({forced});
          // A distinct output slot can already share the seed's storage.
          Value out = seed;
          const U spec = tensorSpec(op, seed.rank(), 2, side, axis);
          const U full = seed.rank() > 2 ? 3 : 2;
          const U spare = op == Op::SlicedContractIterate ? 2 : full;
          const U allocations = full + (count == 1 ? 0 : spare);
          s.configureForTesting({allocations + 1});
          expected = {1, spec, &seed, &matrix};
          expected.trips = count;
          expected.unissued = &out;
          check(s.strictIterateContract(1, spec, seed, matrix, count, out) &&
                calls == before + 1 && s.allocationAttemptsForTesting() == allocations &&
                out.data() == expected.contract_output && out.data()[0] == -813 &&
                out.rank() == seed.rank() && seed.data()[0] == 2 && matrix.data()[0] == 2 &&
                closed_fp_fixture::snapshot() == prior && s.complete(2),
                "only the final-state buffer escapes, even with identical owners");
          U elements = 1;
          for (U i = 0; i < seed.rank(); ++i) {
            check(out.extent(i) == seed.extent(i), "contraction preserves state axes");
            elements *= seed.extent(i);
          }
          check(out.data()[elements - 1] == -814, "the entire private destination is retained");
        };
        run(matrix);
        run(snapshot({2}, data));
        run(side ? snapshot({3, 2}, data) : snapshot({2, 3}, data));
        if (side) {
          run(matrix, Op::SlicedContractIterate);
          run(snapshot({3, 2}, data), Op::SlicedContractIterate);
          const auto grid = snapshot({3, 4, 2}, data);
          run(grid);
          run(grid, Op::SlicedContractIterate);
        }
      }
    }
  }
}

static void consumeMaps(float *data) {
  const U dims[] = {2, 1, 2, 1, 3, 1, 2, 1};
  const h::RankedResourceView source{data, 8, dims, 24};
  const auto y = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, data);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for consumption");
  const auto prior = closed_fp_fixture::snapshot();
  for (auto op : {Op::Add, Op::Mul, Op::Sub, Op::Div}) {
    for (unsigned mode = 0; mode != 3; ++mode) {
      Value out;
      {
        Session s({forced});
        s.configureForTesting({4});
        Value x;
        check(bool(s.readRanked(1, source, 8, dims, x)) && s.allocationAttemptsForTesting() == 3,
              "private read allocates handle, shape and payload");
        const auto *original = x.data();
        const Value *rhs = !mode ? nullptr : mode == 1 ? &y : &x;
        expected = {2, tensorSpec(op, 8, rhs ? 8 : 0), &x, rhs, 1, false, original, dims, &out};
        const auto before = calls;
        check(bool(s.consumeTensor(2, expected.spec, x, rhs, 3, out)) &&
              !x.valid() && out.data() == original && calls == before + 1 &&
              s.allocationAttemptsForTesting() == 3 && s.status().completed_frontier == 2 &&
              !s.status().completed_effect_frontier && closed_fp_fixture::snapshot() == prior,
              "same buffer without allocation or early publication");
        const auto report = s.candidateReport();
        check(report.frontier == 2 && report.requested == forced &&
              report.actual == I::generated_strict_tensor && report.numeric == h::Numeric::strict_f32 &&
              report.code == Code::ok && report.actual_threads == 1 &&
              report.invocation_attempted && report.value_issued, "consumed map receipt");
        if (mode == 2) {
          float sink[24]{};
          check(bool(s.publishRanked(3, out, {sink, 8, dims, 24, h::Access::read_write})) &&
                bool(s.complete(4)) && sink[0] == -813 && sink[1] == -7 &&
                s.status().publications == 1 && s.allocationAttemptsForTesting() == 3,
                "normal publication consumes no fresh allocation");
        } else {
          Value unused;
          check(s.consumeTensor(3, expected.spec, x, rhs, 3, unused).code == Code::invalid_value &&
                !unused.valid() && calls == before + 1, "dead input cannot be consumed twice");
        }
      }
      expectShape(out, {2, 1, 2, 1, 3, 1, 2, 1});
      check(out.data()[0] == -813 && out.data()[1] == -7 && y.data()[0] == 2 && data[0] == 2,
            "output outlives session, contents do not alias caller or distinct RHS");
    }
  }
  Session zero({forced});
  zero.configureForTesting({1});
  auto empty = snapshot({0, INT64_MAX, INT64_MAX});
  Value out;
  const auto before = calls;
  check(bool(zero.consumeTensor(1, tensorSpec(Op::Add, 3, 3), empty, &empty, 3, out)) &&
        !empty.valid() && zero.candidateReport().actual == I::empty_output &&
        !zero.candidateReport().invocation_attempted && !zero.candidateReport().actual_threads &&
        zero.candidateReport().value_issued && !zero.allocationAttemptsForTesting() &&
        closed_fp_fixture::snapshot() == prior && calls == before, "empty transfer without a leaf");
  expectShape(out, {0, INT64_MAX, INT64_MAX});

  for (unsigned mode = 0; mode != 4; ++mode) {
    Session s({forced});
    float published = 0;
    h::RankedResourceView sink{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, sink)) && bool(s.observeRanked(2, sink)), "prior effects");
    const auto attempts = s.allocationAttemptsForTesting();
    auto x = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, data);
    Value failed;
    expected = {3, tensorSpec(Op::Mul, 8, 8), &x, &x, mode < 2 ? mode * 2 : 1u,
                mode == 2, x.data(), dims, &failed, mode == 3 ? &s : nullptr};
    const auto status = s.consumeTensor(3, expected.spec, x, &x, 3, failed);
    const auto code = mode == 3 ? Code::reentrant_use : Code::candidate_failure;
    check(status.code == code && status.failed_frontier == 3 && status.completed_frontier == 2 &&
          status.completed_effect_frontier == 2 && status.publications == 1 && status.observations == 1 &&
          s.candidateReport().invocation_attempted && !s.candidateReport().value_issued &&
          s.candidateReport().code == code && !x.valid() && !failed.valid() &&
          s.allocationAttemptsForTesting() == attempts && closed_fp_fixture::snapshot() == prior,
          "partial write, damaged controls or reentry destroys unissued storage");
    auto live = snapshot({1}, data);
    check(!s.consumeTensor(4, tensorSpec(Op::Add, 1), live, nullptr, 3, failed) &&
          !s.publishScalar(5, -1, sink) && live.valid() && published == 42 &&
          s.candidateReport().frontier == 3 && s.observation(0).data()[0] == 42,
          "sticky failure preserves live values, candidate receipt and prior effects");
  }
  check(calls == before + 4 && !std::fesetround(rounding), "one invocation per damaged map");
}

static void nonempty(const Value &x, float *data) {
  Session s({forced});
  U f = 0;
  auto apply = [&](U spec, const Value &a, const Value *b, std::initializer_list<U> dims) {
    Value result;
    expected = {++f, spec, &a, b};
    check(bool(s.strictTensor(f, spec, a, b, 3, &result, nullptr)) &&
          s.candidateReport().actual == I::generated_strict_tensor &&
          s.candidateReport().actual_threads == 1 && s.candidateReport().value_issued &&
          s.candidateReport().invocation_attempted && result.data()[0] == -813,
          "one matched general invocation");
    expectShape(result, dims);
  };
  const auto high = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, data);
  const auto m = snapshot({2, 3}, data);
  const auto v = snapshot({3}, data);
  for (auto op : {Op::Add, Op::Mul, Op::Sub, Op::Div}) {
    apply(tensorSpec(op, 8, 8), high, &high, {2, 1, 2, 1, 3, 1, 2, 1});
    apply(tensorSpec(op, 4), x, nullptr, {1, 2, 3, 2});
  }
  apply(tensorSpec(Op::Sqrt, 1), v, nullptr, {3});
  apply(tensorSpec(Op::SumAxis, 4, 0, 2), x, nullptr, {1, 2, 2});
  apply(tensorSpec(Op::MaxAxis, 4, 0, 1), x, nullptr, {1, 3, 2});
  apply(tensorSpec(Op::Contract, 4, 2, 2, 1), x, &m, {1, 2, 2, 2});
  apply(tensorSpec(Op::Contract, 1, 2, 0, 1), v, &m, {2});
  apply(tensorSpec(Op::Broadcast, 2, 4, 1), m, &x, {1, 2, 3, 2});
  apply(tensorSpec(Op::SwapAxes, 2, 0, 0, 1), m, nullptr, {3, 2});
  apply(tensorSpec(Op::SwapAxes, 8, 0, 7, 4), high, nullptr, {2, 1, 2, 1, 1, 1, 2, 3});
  const auto flat = snapshot({24}, data);
  const auto other = snapshot({2, 1, 3, 2}, data);
  apply(tensorSpec(Op::ReshapeLike, 8, 1), high, &flat, {24});
  apply(tensorSpec(Op::ReshapeLike, 1, 8), flat, &high, {2, 1, 2, 1, 3, 1, 2, 1});
  apply(tensorSpec(Op::ReshapeLike, 4, 4), x, &other, {2, 1, 3, 2});
  apply(tensorSpec(Op::ReshapeLike, 4, 4), x, &x, {1, 2, 3, 2});
  Session sum({forced});
  sum.configureForTesting({1});
  expected = {++f, tensorSpec(Op::Sum, 8), &high, nullptr};
  float result = 99;
  check(bool(sum.strictTensor(f, expected.spec, high, nullptr, 3, nullptr, &result)) &&
        result == -813 && !sum.allocationAttemptsForTesting() && calls == f,
        "no heap scalar, no extra invocation");
  expected = {++f, tensorSpec(Op::Max, 4), &x, nullptr};
  result = 71;
  check(bool(sum.strictTensor(f, expected.spec, x, nullptr, 3, nullptr, &result)) &&
        result == -813 && !sum.allocationAttemptsForTesting() && calls == f &&
        sum.candidateReport().numeric == h::Numeric::strict_f32, "full max scalar slot");
}

static void selections(float *data) {
  const auto x = snapshot({12}, data), y = snapshot({12}, data);
  const auto t = snapshot({12}, data), f = snapshot({12}, data);
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding for selection");
  const auto prior = closed_fp_fixture::snapshot();
  Session s({forced});
  const auto before = calls;
  // A valid predicate need not be a valid axis of the operand.
  for (U p = 0; p < 6; ++p) {
    Value result;
    expected = {p + 1, tensorSpec(Op::SelectCmp, 1, 1, p), &x, &y};
    expected.on_true = &t;
    expected.on_false = &f;
    check(bool(s.strictTensor(p+1, expected.spec, x, &y, 3, &result, nullptr, &t, &f)) &&
          calls == before + p + 1 && s.candidateReport().numeric == h::Numeric::strict_f32 &&
          s.candidateReport().actual == I::generated_strict_tensor && s.candidateReport().value_issued &&
          result.data()[0] == -813 && closed_fp_fixture::snapshot() == prior,
          "selection uses one fresh invocation and restores caller state");
    expectShape(result, {12});
  }
  const auto high = snapshot({2, 1, 2, 1, 3, 1, 2, 1}, data);
  expected = {7, tensorSpec(Op::SelectCmp, 8, 8, 3), &high, &high};
  expected.on_true = expected.on_false = &high;
  Value out;
  check(bool(s.strictTensor(7, expected.spec, high, &high, 3, &out, nullptr, &high, &high)) &&
        calls == before + 7 && high.data()[0] == 2 && out.data()[0] == -813,
        "four identical immutable inputs do not alias the destination");
  expectShape(out, {2, 1, 2, 1, 3, 1, 2, 1});
  for (unsigned i = 1; i <= 3; ++i) {
    Session fault({forced});
    fault.configureForTesting({i});
    check(fault.strictTensor(1, expected.spec, high, &high, 3, &out, nullptr, &high, &high).code ==
              Code::allocation_failure && !fault.candidateReport().invocation_attempted &&
          out.data()[0] == -813, "all selection storage checks precede invocation");
  }
  const auto *saved = out.data();
  for (bool corrupt : {false, true}) {
    Session bad({forced});
    expected = {1, tensorSpec(Op::SelectCmp, 1, 1, 2), &x, &y, corrupt ? 1u : 0u, corrupt};
    expected.on_true = &t;
    expected.on_false = &f;
    check(bad.strictTensor(1, expected.spec, x, &y, 3, &out, nullptr, &t, &f).code ==
              Code::candidate_failure && bad.candidateReport().invocation_attempted &&
          !bad.candidateReport().value_issued && out.data() == saved &&
          closed_fp_fixture::snapshot() == prior && t.data()[0] == 2 && f.data()[0] == 2,
          "partial write or FP corruption cannot issue selection scratch");
  }
  check(calls == before + 9 && !std::fesetround(rounding), "one invocation per attempted selection");
}

static void emptyCases(const Value &empty) {
  const unsigned before = calls;
  const auto a = snapshot({2, 0, 3}), b = snapshot({4, 0});
  const auto c = snapshot({3, 0, 2}), d = snapshot({0, 2, 2});
  Session s({forced});
  Value out;
  check(bool(s.strictTensor(1, tensorSpec(Op::Add, 3, 3), empty, &empty, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_output, "huge empty map");
  expectShape(out, {0, INT64_MAX, INT64_MAX});
  check(bool(s.strictTensor(2, tensorSpec(Op::Contract, 3, 3, 2, 0), a, &c, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_output, "K>0 and empty output");
  expectShape(out, {2, 0, 0, 2});
  check(bool(s.strictTensor(3, tensorSpec(Op::Contract, 3, 2, 1, 1), a, &b, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::zero_reduction, "K=0 contraction");
  expectShape(out, {2, 3, 4});
  for (unsigned i = 0; i < 24; ++i)
    check(std::bit_cast<unsigned>(out.data()[i]) == 0, "contract positive zero");
  check(bool(s.strictTensor(4, tensorSpec(Op::SumAxis, 3), d, nullptr, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::zero_reduction, "empty axis");
  expectShape(out, {2, 2});
  for (unsigned i = 0; i < 4; ++i)
    check(std::bit_cast<unsigned>(out.data()[i]) == 0, "sum axis positive zero");
  float scalar = -55;
  check(bool(s.strictTensor(5, tensorSpec(Op::Sum, 3), empty, nullptr, 0, nullptr, &scalar)) &&
        std::bit_cast<unsigned>(scalar) == 0 && !s.candidateReport().invocation_attempted &&
        s.candidateReport().value_issued && calls == before, "empty sum, no leaf");
  constexpr auto identity = -std::numeric_limits<float>::infinity();
  check(bool(s.strictTensor(6, tensorSpec(Op::Max, 3), empty, nullptr, 0, nullptr, &scalar)) &&
        scalar == identity && s.candidateReport().actual == I::empty_maximum, "empty max identity");
  check(bool(s.strictTensor(7, tensorSpec(Op::MaxAxis, 3, 0, 1), a, nullptr, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_maximum, "empty axis max identity");
  expectShape(out, {2, 3});
  for (unsigned i = 0; i < 6; ++i)
    check(out.data()[i] == identity, "all empty axis maxima are negative infinity");
  const auto prior = out;
  for (auto op : {Op::SumAxis, Op::MaxAxis}) {
    Session tooBig({forced});
    check(tooBig.strictTensor(1, tensorSpec(op, 3), empty, nullptr, 0, &out, nullptr).code ==
              Code::extent_overflow && !tooBig.allocationAttemptsForTesting() &&
          out.data() == prior.data(), "dropped zero extent reveals oversized output");
  }
  check(bool(s.strictTensor(8, tensorSpec(Op::Exp, 3), empty, nullptr, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_output &&
        s.candidateReport().numeric == h::Numeric::host_libm_f32 && calls == before,
        "empty exp preserves profile without invoking the leaf");
  expectShape(out, {0, INT64_MAX, INT64_MAX});
  const auto lateZero = snapshot({INT64_MAX, INT64_MAX, 2, 0});
  check(bool(s.strictTensor(9, tensorSpec(Op::SwapAxes, 3, 0, 2, 0), empty, nullptr, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_output && calls == before, "swap moves the zero extent");
  expectShape(out, {INT64_MAX, INT64_MAX, 0});
  check(bool(s.strictTensor(10, tensorSpec(Op::ReshapeLike, 3, 4), empty, &lateZero, 0, &out, nullptr)) &&
        s.candidateReport().actual == I::empty_output && calls == before, "both footprints empty");
  expectShape(out, {INT64_MAX, INT64_MAX, 2, 0});
  check(bool(s.strictTensor(11, tensorSpec(Op::SelectCmp, 4, 4, 5), lateZero, &lateZero,
                            0, &out, nullptr, &lateZero, &lateZero)) &&
        s.candidateReport().actual == I::empty_output && !s.candidateReport().invocation_attempted &&
        s.candidateReport().value_issued && calls == before, "validated empty selection skips leaf");
  expectShape(out, {INT64_MAX, INT64_MAX, 2, 0});
}

static void faults(const Value &x) {
  const U spec = tensorSpec(Op::Sqrt, 4);
  Value out = x;
  for (unsigned i = 1; i <= 3; ++i) {
    Session fault({forced});
    fault.configureForTesting({i});
    check(fault.strictTensor(1, spec, x, nullptr, 3, &out, nullptr).code == Code::allocation_failure &&
          !fault.candidateReport().invocation_attempted && out.data() == x.data(),
          "handle, shape and element allocation failures precede the leaf");
    Session swap({forced}), reshape({forced});
    swap.configureForTesting({i});
    reshape.configureForTesting({i});
    check(swap.strictTensor(1, tensorSpec(Op::SwapAxes, 4, 0, 1, 3), x, nullptr, 3, &out, nullptr).code ==
              Code::allocation_failure && !swap.candidateReport().invocation_attempted &&
          reshape.strictTensor(1, tensorSpec(Op::ReshapeLike, 4, 4), x, &x, 3, &out, nullptr).code ==
              Code::allocation_failure && !reshape.candidateReport().invocation_attempted &&
          out.data() == x.data(), "reindexing requires fresh storage even for equal shapes");
  }
  const int rounding = std::fegetround();
  check(rounding != -1 && !std::fesetround(FE_DOWNWARD), "set caller rounding");
  const auto prior = closed_fp_fixture::snapshot();
  for (unsigned mode = 0; mode < 3; ++mode) {
    Session s({forced});
    Value value = x;
    expected = {1, tensorSpec(Op::Exp, 4), &x, nullptr, mode == 1 ? 0u : 1u, mode == 2};
    errno = EDOM;
    auto result = s.strictTensor(1, expected.spec, x, nullptr, 3, &value, nullptr);
    check(errno == EDOM && closed_fp_fixture::snapshot() == prior &&
          s.candidateReport().numeric == h::Numeric::host_libm_f32 &&
          s.candidateReport().actual == I::generated_host_libm_exp,
          "exp profile and caller errno/control/status restored on every return");
    if (!mode) check(bool(result) && value.data()[0] == -813, "exp slot issued");
    else check(result.code == Code::candidate_failure && value.data() == x.data() &&
               !s.candidateReport().value_issued, "exp failure discards scratch");
  }
  for (unsigned result : {0u, 1u, 2u}) {
    Session s({forced});
    float published = 0;
    h::RankedResourceView view{&published, 0, nullptr, 1, h::Access::read_write};
    check(bool(s.publishScalar(1, 42, view)) && bool(s.observeRanked(2, view)), "earlier effects");
    expected = {3, spec, &x, nullptr, result, result == 1};
    const auto failure = s.strictTensor(3, spec, x, nullptr, 3, &out, nullptr);
    check(failure.code == Code::candidate_failure && failure.failed_frontier == 3 &&
          failure.completed_effect_frontier == 2 && !s.candidateReport().value_issued &&
          s.candidateReport().invocation_attempted && closed_fp_fixture::snapshot() == prior &&
          out.data() == x.data(), "unmatched leaf status or damaged controls discard private output");
    check(!s.publishScalar(4, -66, view) && published == 42, "sticky failure prevents publication");
    published = 0;
    check(s.observation(0).data()[0] == 42, "earlier observation still owns its bytes");
  }
  Session sum({forced});
  float scalar = 83;
  expected = {1, tensorSpec(Op::Sum, 4), &x, nullptr, 0};
  check(sum.strictTensor(1, expected.spec, x, nullptr, 3, nullptr, &scalar).code ==
            Code::candidate_failure && scalar == 83 && closed_fp_fixture::snapshot() == prior,
        "rejected scalar scratch not issued");
  check(!std::fesetround(rounding), "restore caller rounding");
}
#endif

int main() {
  float data[24] = {2, -7, 4};
  const auto x = snapshot({1, 2, 3, 2}, data);
  const auto empty = snapshot({0, INT64_MAX, INT64_MAX});
  loanGuards(data);
  refusals(x, empty, data);
  selectRefusals(x, empty, data);
  scalarRefusals(data);
  tensorIterationRefusals(x, empty, data);
  fieldIterationRefusals(x, empty, data);
  contractIterationRefusals(data);
  consumeRefusals(data);
  projectionRefusals(data);
  scalarRhsGuardRefusals(x, empty, data);
  projectedFusionSignatures();
  fusedMapRefusals(data);
  bridgeRefusals(data);
#if defined(MDSLC_CLOSED_HOST_SOURCE_GENERAL)
  nonempty(x, data);
  loanInputs();
  loanLifetimes();
  loanEmpty();
  loanFaults(data);
  bridgeInputs(data);
  bridgeFaults(data);
  emptyBridges();
  projectedMaps(data);
  scalarRhsGuards(x);
  fusedMaps(data);
  emptyMappedSums();
  emptyMapPairs();
  emptyProjectedFusions(data);
  producerFaults(data);
  scalarMaps();
  tensorIterationBypasses();
  tensorIterationLoans();
  tensorIterationExecution(data);
  contractIterationDestinations(data);
  selections(data);
  emptyCases(empty);
  faults(x);
  consumeMaps(data);
#else
  Session s({forced}), zero({forced});
  Value out = x;
  float scalar = -4;
  check(s.strictTensor(1, tensorSpec(Op::Mul, 4), x, nullptr, 3, &out, nullptr).code ==
            Code::candidate_unavailable && !s.allocationAttemptsForTesting() && out.data() == x.data() &&
        zero.strictTensor(1, tensorSpec(Op::Sum, 3), empty, nullptr, 3, nullptr, &scalar).code ==
            Code::candidate_unavailable && scalar == -4, "missing source kit rejects even empty math");
  Session max({forced}), exp({forced});
  check(max.strictTensor(1, tensorSpec(Op::Max, 3), empty, nullptr, 0, nullptr, &scalar).code ==
            Code::candidate_unavailable && scalar == -4 &&
        exp.strictTensor(1, tensorSpec(Op::Exp, 4), x, nullptr, 0, &out, nullptr).code ==
            Code::candidate_unavailable && !exp.allocationAttemptsForTesting() && out.data() == x.data(),
        "max and exp cannot use a stock candidate");
  Session swap({forced}), reshape({forced});
  check(swap.strictTensor(1, tensorSpec(Op::SwapAxes, 4, 0, 1, 3), x, nullptr, 0, &out, nullptr).code ==
            Code::candidate_unavailable && !swap.allocationAttemptsForTesting() &&
        reshape.strictTensor(1, tensorSpec(Op::ReshapeLike, 3, 3), empty, &empty, 0, &out, nullptr).code ==
            Code::candidate_unavailable && !reshape.allocationAttemptsForTesting() &&
        out.data() == x.data(), "no stock reindex fallback, even when empty");
#endif
}
