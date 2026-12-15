// Adapter-only tests. In the source-kit configuration the strong leaf symbols
// below are test doubles, NOT compiler-produced math or source/DSO receipts.
#include "closed_host_v1.h"
#include "../support/closed_fp_fixture.h"

#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>

namespace h = matcore::mdslc::runtime::closed_host_v1;
using U = std::uint64_t;
using O = h::MatrixOrientation;
constexpr auto strict = h::Numeric::strict_f32;
constexpr auto generated = h::Candidate::generated_strict;
constexpr auto rw = h::Access::read_write;
static unsigned checks;
static void check(bool v, const char *what) {
  ++checks;
  if (!v) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
static h::ResourceView matrix(float *p, U m, U k, U capacity) {
  return {p, m, k, capacity, rw};
}
static h::RankedResourceView ranked(float *p, U rank, const U *dims, U capacity) {
  return {p, rank, dims, capacity, rw, h::DType::F32};
}
static void read(h::Session &s, U f, h::RankedResourceView v, h::Value &out) {
  check(bool(s.readRanked(f, v, v.rank, v.extents, out)), "read owned ranked value");
}

#if defined(MDSLC_TEST_GEMV_SLOTS)
namespace {
template<int R> struct Memref {
  float *allocated, *aligned;
  std::int64_t offset, sizes[R], strides[R];
};
static unsigned calls[2];
static bool corrupt_fp;
void stub(bool transpose, Memref<2> *a, Memref<1> *x, Memref<1> *y) {
  ++calls[transpose ? 1 : 0];
  check(a->allocated == a->aligned && x->allocated == x->aligned && y->allocated == y->aligned &&
        a->offset == 0 && x->offset == 0 && y->offset == 0 && a->strides[1] == 1 &&
        a->strides[0] == a->sizes[1] && x->strides[0] == 1 && y->strides[0] == 1 &&
        x->sizes[0] == a->sizes[transpose ? 0 : 1] && y->sizes[0] == a->sizes[transpose ? 1 : 0] &&
        x->aligned != y->aligned && a->aligned != y->aligned, "true dense rank-(2,1,1) ABI");
  check(std::fegetround() == FE_TONEAREST, "leaf entered under strict private FP controls");
  for (std::int64_t i = 0; i < y->sizes[0]; ++i) {
    float sum = 0;
    for (std::int64_t k = 0; k < x->sizes[0]; ++k)
      sum += a->aligned[transpose ? k * a->strides[0] + i : i * a->strides[0] + k] * x->aligned[k];
    y->aligned[i] = sum;
  }
  if (corrupt_fp) {
    y->aligned[0] = -991; // Only private unissued scratch is damaged.
    std::fesetround(FE_UPWARD);
  }
}
} // namespace
extern "C" void _mlir_ciface___matcore_strict_gemv_normal_f32_v1(Memref<2>* a, Memref<1>* x, Memref<1>* y) {
  stub(false, a, x, y);
}
extern "C" void _mlir_ciface___matcore_strict_gemv_transpose_f32_v1(Memref<2>* a, Memref<1>* x, Memref<1>* y) {
  stub(true, a, x, y);
}
#endif

static void ownership() {
  h::Session s;
  h::Value value;
  float data[4] = {1, 2, 3, 4}, dest[4] = {};
  U dims[3] = {2, 1, 2};
  read(s, 1, ranked(data, 3, dims, 4), value);
  dims[2] = 0; data[1] = -7;
  check(value.rank() == 3 && value.extent(2) == 2 && value.extent(3) == 0 &&
        value.rows() == 0 && value.columns() == 0 && value.data()[1] == 2, "snapshot owns shape and bytes");
  dims[2] = 2;
  auto destination = ranked(dest, 3, dims, 4);
  check(bool(s.publishRanked(2, value, destination)) && dest[1] == 2, "ranked publish");
  check(bool(s.observeRanked(3, destination)) && bool(s.complete(4)), "ranked observation");
  auto obs = std::move(s).takeResult().observation(0);
  dims[0] = 0; dest[1] = 17;
  check(obs.valid() && obs.rank() == 3 && obs.extent(0) == 2 && obs.extent(1) == 1 &&
        obs.extent(2) == 2 && obs.extent(3) == 0 && obs.rows() == 0 && obs.columns() == 0 &&
        obs.data()[1] == 2, "observation outlives Result and external shape/data");

  h::Session scalar_tensor;
  read(scalar_tensor, 1, ranked(data, 0, nullptr, 1), value);
  check(value.valid() && value.rank() == 0 && value.data()[0] == 1, "rank-zero tensor owns one element");
  h::Session empty; U zero = 0;
  read(empty, 1, ranked(nullptr, 1, &zero, 0), value);
  check(value.valid() && value.rank() == 1 && value.extent(0) == 0, "empty vector is not scalar or matrix");
  check(empty.publish(2, value, matrix(nullptr, 0, 0, 0)).code == h::Code::shape_mismatch,
        "rank-one empty cannot publish as rank-two empty");
  h::Session mul;
  check(mul.gemm(1, value, value, strict, value).code == h::Code::shape_mismatch, "not a degenerate GEMM");
  h::Session pair({generated});
  check(pair.gemmStrictFusedPair(1, 2, value, value, value, strict, strict, value).code == h::Code::shape_mismatch,
        "legacy fused pair rejects wrong-rank arguments even if empty");
  h::Session forwarded;
  check(forwarded.readForwarded(1, matrix(nullptr, 0, 0, 0), 0, 0, value, value).code ==
        h::Code::shape_mismatch, "legacy forwarded read cannot erase rank");
}

static void invalids() {
  constexpr U huge = U(std::numeric_limits<std::int64_t>::max());
  U dims[] = {huge, huge, 0};
  h::Session empty;
  h::Value value;
  read(empty, 1, ranked(nullptr, 3, dims, 0), value);
  check(value.extent(0) == huge && value.extent(2) == 0, "huge-empty shape preserved");
  dims[2] = 1;
  check(empty.readRanked(2, ranked(nullptr, 3, dims, 0), 3, dims, value).code ==
        h::Code::extent_overflow && value.extent(2) == 0, "full nonempty extent checked before allocation");
  dims[2] = 0; dims[1] = huge + 1;
  h::Session invalid_empty;
  check(invalid_empty.observeRanked(1, ranked(nullptr, 3, dims, 0)).code ==
        h::Code::extent_overflow, "all dims checked even for empty");
  h::Session missing;
  check(missing.readRanked(1, ranked(nullptr, 1, nullptr, 0), 1, nullptr, value).code ==
        h::Code::invalid_view, "nonzero rank requires live shape array");
  U one = 1; float f = 3;
  auto v = ranked(&f, 1, &one, 1); v.dtype = static_cast<h::DType>(99);
  h::Session dtype;
  check(dtype.observeRanked(1, v).code == h::Code::invalid_view, "unsupported dtype refused");
  h::Session prefix; v = ranked(&f, 1, &one, 1); read(prefix, 1, v, value);
  check(bool(prefix.observeRanked(2, v)), "initial effect");
  v.capacity_elements = 0; v.access = h::Access::read_only;
  auto failed = prefix.publishRanked(3, value, v);
  check(failed.code == h::Code::insufficient_capacity && failed.failed_frontier == 3 &&
        failed.observations == 1 && failed.completed_effect_frontier == 2 &&
        prefix.complete(4).failed_frontier == 3, "capacity before write permission; sticky effect prefix");
  h::Session injected; injected.configureForTesting({2}); // First record, then owned shape suffix.
  dims[0] = 1; dims[1] = 1; dims[2] = 1;
  check(injected.readRanked(1, ranked(&f, 3, dims, 1), 3, dims, value).code ==
        h::Code::allocation_failure && value.rank() == 1, "shape OOM retains old handle");
}

static void scalarSnapshotBits() {
  h::Session s;
  s.configureForTesting({1});
  std::fenv_t saved;
  check(std::fegetenv(&saved) == 0 && std::fesetround(FE_DOWNWARD) == 0 &&
        std::feclearexcept(FE_ALL_EXCEPT) == 0 && std::feraiseexcept(FE_INEXACT) == 0,
        "prepare caller FP state for scalar snapshots");
  closed_fp_fixture::enableFlush();
  const auto before = closed_fp_fixture::snapshot();
  U frontier = 0;
  // Include both zeros, subnormals, infinities and quiet/signaling NaN payloads.
  constexpr std::array patterns{0U, 0x80000000U, 1U, 0x80000001U, 0x7f800000U,
                                0xff800000U, 0xffc12345U, 0x7f812345U};
  for (unsigned bits : patterns) {
    float data = std::bit_cast<float>(bits), slot = 37;
    const auto st = s.readScalar(++frontier, ranked(&data, 0, nullptr, 1), slot);
    check(st && st.completed_frontier == frontier && !st.completed_effect_frontier &&
          !st.publications && !st.observations && std::bit_cast<unsigned>(slot) == bits &&
          std::bit_cast<unsigned>(data) == bits, "scalar read copies exact bits without an effect");
  }
  check(closed_fp_fixture::snapshot() == before, "scalar read preserves caller controls and flags");
  check(std::fesetenv(&saved) == 0, "restore caller FP state");
  check(!s.allocationAttemptsForTesting() && !s.candidateReport().frontier,
        "scalar snapshots require no owned allocation or candidate");
  h::Value tensor;
  float data = 1;
  check(s.readRanked(++frontier, ranked(&data, 0, nullptr, 1), 0, nullptr, tensor).code ==
            h::Code::allocation_failure && !tensor.valid(),
        "rank-zero owned tensor still attempts the first allocation");
}

static void scalarSnapshotGuards() {
  float data = 17;
  auto reject = [](h::RankedResourceView input, h::Code expected) {
    h::Session s, owned;
    h::Value tensor;
    float slot = -0.0F;
    const auto st = s.readScalar(7, input, slot);
    check(st.code == expected && st.failed_frontier == 7 && !st.completed_frontier &&
          !s.allocationAttemptsForTesting() && std::bit_cast<unsigned>(slot) == 0x80000000U &&
          owned.readRanked(7, input, 0, nullptr, tensor).code == expected,
          "scalar and ranked reads share guard order, failure leaves scalar slot intact");
  };
  const U one = 1;
  reject(ranked(&data, 1, &one, 1), h::Code::shape_mismatch);
  auto malformed = ranked(nullptr, 1, nullptr, 0);
  malformed.dtype = static_cast<h::DType>(99);
  reject(malformed, h::Code::shape_mismatch);
  malformed.rank = 0;
  reject(malformed, h::Code::invalid_view);
  malformed.dtype = h::DType::F32;
  malformed.access = static_cast<h::Access>(99);
  reject(malformed, h::Code::invalid_view);
  reject(ranked(nullptr, 0, nullptr, 0), h::Code::insufficient_capacity);
  reject(ranked(nullptr, 0, nullptr, 1), h::Code::invalid_view);
  auto *unaligned = reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(&data) + 1);
  const auto lastAligned = std::numeric_limits<std::uintptr_t>::max() - (alignof(float) - 1);
  reject(ranked(unaligned, 0, nullptr, 1), h::Code::invalid_view);
  reject(ranked(reinterpret_cast<float *>(lastAligned), 0, nullptr, 1), h::Code::extent_overflow);
  h::Session s;
  float slot = 42;
  check(s.readScalar(0, malformed, slot).code == h::Code::invalid_frontier && slot == 42,
        "frontier check precedes view validation");
}

static void scalarSnapshotOrder() {
  h::Session s;
  float data[] = {3, 19}, early = 0, late = 0;
  const auto output = ranked(data, 0, nullptr, 1);
  auto input = ranked(data, 0, nullptr, 2);
  input.access = h::Access::read_only;
  check(s.readScalar(1, input, early) && s.publishScalar(2, 11, output) &&
        s.observeRanked(3, output) && s.readScalar(4, input, late) &&
        early == 3 && late == 11 && data[1] == 19, "late alias read sees the publication only at its frontier");
  const auto attempts = s.allocationAttemptsForTesting();
  input.capacity_elements = 0;
  const auto failed = s.readScalar(5, input, early);
  check(failed.code == h::Code::insufficient_capacity && failed.failed_frontier == 5 &&
        failed.completed_frontier == 4 && failed.completed_effect_frontier == 3 &&
        failed.publications == 1 && failed.observations == 1 && early == 3,
        "late scalar read retains the successful effect prefix and old slot");
  check(s.readScalar(6, output, early).failed_frontier == 5 && early == 3 &&
        s.publishScalar(7, 99, output).failed_frontier == 5 && data[0] == 11 &&
        s.allocationAttemptsForTesting() == attempts, "sticky failure blocks subsequent reads and effects");
  data[0] = 73;
  const auto held = s.observation(0);
  check(held.valid() && held.rank() == 0 && held.data()[0] == 11 && late == 11,
        "scalar and owning observation are independent of aliased storage");
}

static void operation() {
  const U three = 3, two = 2, zero = 0;
  float a[] = {2,3,5,7,11,13}, x[] = {17,19,23};
  h::Session s({generated});
  h::Value av,xv,yv;
  check(bool(s.read(1, matrix(a, 2, 3, 6), av)), "read legacy matrix");
  read(s, 2, ranked(x, 1, &three, 3), xv);
  h::Session mismatch({generated});
  check(mismatch.gemv(1, av, xv, O::Transpose, strict, yv).code == h::Code::shape_mismatch,
        "transpose contracts matrix rows, not columns");
  h::Session no_auto({h::Candidate::automatic});
  check(no_auto.gemv(1, av, xv, O::Normal, strict, yv).code == h::Code::candidate_incompatible,
        "automatic selection has no GEMV authority");
  h::Session reassoc({generated});
  check(reassoc.gemv(1, av, xv, O::Normal, h::Numeric::reassociate_f32, yv).code ==
        h::Code::candidate_incompatible, "strict-only GEMV");
  h::Session z({generated}); h::Value az,xz;
  check(bool(z.read(1, matrix(nullptr, 2, 0, 0), az)), "read zero-reduction matrix");
  read(z, 2, ranked(nullptr, 1, &zero, 0), xz);
#if defined(MDSLC_TEST_GEMV_SLOTS)
  check(bool(s.gemv(3, av, xv, O::Normal, strict, xv)) && xv.rank() == 1 && xv.extent(0) == 2 &&
        xv.data()[0] == 206 && xv.data()[1] == 627 &&
        s.candidateReport().actual == h::Implementation::generated_strict_gemv_normal,
        "normal ABI with retained output/input handle alias");
  read(s, 4, ranked(x, 1, &two, 2), xv);
  check(bool(s.gemv(5, av, xv, O::Transpose, strict, yv)) && yv.extent(0) == 3 &&
        yv.data()[0] == 167 && yv.data()[1] == 260 && yv.data()[2] == 332 &&
        s.candidateReport().actual == h::Implementation::generated_strict_gemv_transpose,
        "transpose ABI and non-square results");
  check(bool(z.gemv(3, az, xz, O::Normal, strict, yv)) && yv.extent(0) == 2 &&
        std::bit_cast<unsigned>(yv.data()[0]) == 0 && std::bit_cast<unsigned>(yv.data()[1]) == 0 &&
        !z.candidateReport().invocation_attempted && calls[0] == 1, "K=0 produces positive zeros without leaf");
  check(bool(z.gemv(4, az, xv, O::Transpose, strict, yv)) && yv.extent(0) == 0 &&
        z.candidateReport().actual == h::Implementation::empty_output && calls[1] == 1, "empty output bypass");
  h::Session fail({generated});
  read(fail, 1, ranked(x, 1, &two, 2), xv);
  check(bool(fail.publishRanked(2, xv, ranked(x, 1, &two, 2))) &&
        bool(fail.observeRanked(3, ranked(x, 1, &two, 2))), "pre-failure publication and observation");
  std::fenv_t saved; std::fegetenv(&saved); std::fesetround(FE_DOWNWARD);
  std::feraiseexcept(FE_INEXACT); closed_fp_fixture::enableFlush();
  const auto before = closed_fp_fixture::snapshot();
  corrupt_fp = true;
  auto st = fail.gemv(4, av, xv, O::Transpose, strict, xv);
  check(closed_fp_fixture::snapshot() == before, "restore exact raw caller FP after bad leaf");
  std::fesetenv(&saved);
  check(st.code == h::Code::candidate_failure && st.failed_frontier == 4 &&
        st.completed_effect_frontier == 3 && st.publications == 1 && st.observations == 1 &&
        !fail.candidateReport().value_issued && xv.extent(0) == 2 && xv.data()[0] == 17 &&
        fail.publishRanked(5, xv, ranked(x, 1, &two, 2)).publications == 1,
        "leaf scratch writes and FP fault never issue output or retire later publication");
  h::Session oom({generated}); oom.configureForTesting({2});
  check(oom.gemv(1, av, xv, O::Transpose, strict, xv).code == h::Code::allocation_failure &&
        !oom.candidateReport().invocation_attempted && xv.extent(0) == 2, "output allocation precedes leaf");
#else
  (void)two;
  check(s.gemv(3, av, xv, O::Normal, strict, yv).code == h::Code::candidate_unavailable &&
        !yv.valid(), "stock has no generated GEMV slot or GEMM fallback");
  check(z.gemv(3, az, xz, O::Normal, strict, yv).code == h::Code::candidate_unavailable &&
        !z.candidateReport().value_issued, "availability required before zero-reduction shortcut");
#endif
}

int main() {
  ownership(); invalids();
  scalarSnapshotBits(); scalarSnapshotGuards(); scalarSnapshotOrder();
  operation();
  std::printf("ranked GEMV adapter: %u checks passed (no generated source-execution claim)\n", checks);
}
