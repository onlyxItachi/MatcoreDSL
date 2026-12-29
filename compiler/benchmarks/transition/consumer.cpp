// Strict right multiplication, four trips. Only the recurrent variants
// accept other counts. Keep all checked calls at the whole-region boundary.
#include "client.h"
#include "../installed_trial.h"

namespace {
using E = m::Error;
struct Arm {
  char tag;
  decltype(&propagateR) entry;
};
#if defined(STUDY_STREAM) && defined(STUDY_SLICE)
#error "Select only one transition study"
#elif defined(STUDY_STREAM)
constexpr Arm third{'T', propagateT}, fourth{'S', propagateS};
constexpr SV withChecks = "RKTSC", dynamic = "RKTSCD";
constexpr SV orders[]{"RKTSCD", "RKDTCS", "KTRSDC", "TSKCRD", "SCTDKR", "CDSRTK", "DRCKST",
                      "DRCKST", "CDSRTK", "SCTDKR", "TSKCRD", "KTRSDC", "RKDTCS"};
#elif defined(STUDY_SLICE)
constexpr Arm third{'S', propagateS}, fourth{'F', propagateF};
constexpr SV withChecks = "RKSC", dynamic = "RKSCD";
constexpr SV orders[]{"RKSFCD", "RKDSCF", "KSRFDC", "SFKCRD", "FCSDKR", "CDFRSK", "DRCKFS",
                      "DRCKFS", "CDFRSK", "FCSDKR", "SFKCRD", "KSRFDC", "RKDSCF"};
#else
constexpr Arm third{'M', propagateM}, fourth{'F', propagateF};
constexpr SV withChecks = "RKC", dynamic = "RKCD";
constexpr SV orders[]{"RKMFCD", "RKDMCF", "KMRFDC", "MFKCRD", "FCMDKR", "CDFRMK", "DRCKFM",
                      "DRCKFM", "CDFRMK", "FCMDKR", "MFKCRD", "KMRFDC", "RKDMCF"};
#endif
constexpr Arm arms[]{{'R', propagateR}, {'K', propagateK}, third, fourth};
constexpr float guard = -10007.25F;
constexpr Shape high = 1ULL << 63;

struct Cell {
  Shape h, k, steps;
  Vec x, a, answer;

  Cell(Shape h, Shape k, Shape steps = 4) : h(h), k(k), steps(steps), x(h*k), a(k*k) {
    for (Shape i = 0; i < h*k; ++i)
      x[i] = float(int((37*i+11)%103)-51) * 0x1p-5F;
    for (Shape i = 0; i < k; ++i)
      for (Shape j = 0; j < k; ++j)
        a[i*k+j] = float(int((5*i+19*j+7*i*j+1)%37)-18) * 0x1p-6F;
    solve();
  }

  void solve() {
    // Step-major scalar oracle, independent of the two Clang controls.
    // Round through binary32 after each individual binary64 product and sum.
    resetFP();
    answer = x;
    if (!h || !k || steps >= high) return;
    for (Shape t = 0; t < steps; ++t) {
      const Vec prior = answer;
      for (Shape j = 0; j < k; ++j)
        for (Shape i = 0; i < h; ++i) {
          float s = 0.F;
          for (Shape p = 0; p < k; ++p) {
            float product = float(double(prior[i*k+p]) * a[p*k+j]);
            s = float(double(s) + product);
          }
          answer[i*k+j] = s;
        }
    }
    resetFP();
  }
};

enum Case { normal, overlapX, overlapA, shortX, wrongX, shortA, shortY, denied, wrongY };

template<char arm>
[[gnu::noinline]] void batch(const Cell &c, Case mode = normal, unsigned reps = 1, int trial = -1,
                             const char *label = nullptr) {
  constexpr bool explicitGraph = arm == 'M' || arm == 'F';
  constexpr bool sdk = arm != 'C' && arm != 'D';
  constexpr Shape publish = explicitGraph ? 7 : 4;
  const auto h = c.h, k = c.k, n = h*k, msize = k*k, steps = c.steps;
  const bool timed = trial >= 0;
  REQUIRE(!timed || (mode == normal && steps == 4 && n && label));
  REQUIRE(!explicitGraph || steps == 4);
  REQUIRE(arm != 'D' || (mode == normal && steps < high));
  REQUIRE(mode == normal || n);
  Vec input(n+3, guard), matrix(std::max(n, msize)+3, guard), dest(n+2, guard),
      temp(k+2, guard);
  std::copy(c.x.begin(), c.x.end(), input.begin()+1);
  std::copy(c.a.begin(), c.a.end(), matrix.begin()+1);
  auto refX = input, refA = matrix, refY = dest;
  float *dst = mode == overlapX ? input.data()+2 :
               mode == overlapA ? matrix.data()+2 : dest.data()+1;
  Matrix x{input.data()+1, {h,k}, n-(mode == shortX)};
  Matrix a{matrix.data()+1, {k,k}, msize-(mode == shortA)};
  Matrix y{dst, {h,k}, n-(mode == shortY),
           mode == denied ? m::Access::read_only : m::Access::read_write};
  if (mode == wrongX) ++x.extents[0];
  if (mode == wrongY || mode == denied) std::swap(y.extents[0], y.extents[1]);

  const Shape fail = mode == shortX || mode == wrongX ? 1 : mode == shortA ? 2 :
                     steps >= high ? 3 : mode >= shortY ? publish : 0;
  const E error = !fail ? E::ok : fail == 3 ? E::extent_overflow :
                  mode == wrongX || mode == wrongY ? E::shape_mismatch :
                  mode == denied ? E::access_denied : E::insufficient_capacity;

  m::Observation last;
  std::shared_ptr<const Snapshot> retained;
  const int before = pinned();
  resetFP();
  if (!timed && arm != 'D') {
    REQUIRE(std::fesetround(FE_DOWNWARD) == 0 && std::feraiseexcept(FE_DIVBYZERO) == 0);
    _mm_setcsr(_mm_getcsr() | 0x8040u);
  }
  const auto saved = state();
  const auto t = timed ? start(CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  for (unsigned i = 0; i < reps; ++i) {
    if constexpr (sdk) {
      constexpr auto entry = [] {
        for (auto a : arms) if (arm == a.tag) return a.entry;
        std::abort();
      }();
      auto r = entry(x, a, y, h, k, steps);
      REQUIRE(r.ok() == !fail && r.failed_frontier() == fail && r.error() == error);
      REQUIRE(r.completed_frontier() == (fail ? fail-1 : publish+2));
      REQUIRE(r.completed_effect_frontier() == (fail ? 0 : publish+1));
      REQUIRE(r.publication_count() == !fail && r.observation_count() == !fail);
      if (fail) REQUIRE(r.failure_location().file && r.failure_location().line);
      else if (i+1 == reps) last = r.observation(0);
    } else if constexpr (arm == 'C') {
      auto r = checkedTransition(x, a, y, h, k, steps);
      REQUIRE(r.error == error && r.failed == fail && r.completed == (fail ? fail-1 : publish+2));
      REQUIRE(r.effect == (fail ? 0 : publish+1) && r.published == !fail && bool(r.observation) == !fail);
      if (!fail && i+1 == reps) retained = r.observation;
    } else {
      directTransition(x.data, a.data, dst, temp.data()+1, h, k, steps);
    }
  }
  const auto delta = timed ? elapsed(t, CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  auto afterState = state();
  if constexpr (arm == 'D') afterState.mxcsr &= ~63U;
  REQUIRE(afterState == saved);
  resetFP();
  const int after = pinned();
  auto hash = timed ? checksum(dst, n) : 0;
  if (!fail) {
    auto &expected = mode == overlapX ? refX : mode == overlapA ? refA : refY;
    std::copy(c.answer.begin(), c.answer.end(), expected.begin() + (mode == normal ? 1 : 2));
  }
  same("input", input.data(), refX);
  same("matrix", matrix.data(), refA);
  same("output", dest.data(), refY);
  REQUIRE(temp.front() == guard && temp.back() == guard);
  if (!fail) {
    std::fill_n(dst, n, guard);
    if constexpr (sdk) {
      REQUIRE(last.valid() && last.rank()==2 && last.rows()==h && last.columns()==k);
      same("SDK owns observation", last.data(), c.answer);
    } else if constexpr (arm == 'C') {
      REQUIRE(retained && retained->h==h && retained->k==k && retained->values.size()==n);
      same("C++ owns observation", retained->values.data(), c.answer);
    }
  }
  if (timed) {
    std::printf("%s,%d,%c,%u,%lld,%lld,%lld,%d,%d,%016llx,PASS\n", label, trial,
                arm, reps, delta.raw, delta.mono, delta.cpu, before, after, hash);
    REQUIRE(std::fflush(stdout) == 0);
  }
}

void run(const Cell &cell, char tag, Case mode=normal, unsigned reps=1,
         int trial=-1, const char *name=nullptr) {
  switch (tag) {
    case 'R': return batch<'R'>(cell, mode, reps, trial, name);
    case 'K': return batch<'K'>(cell, mode, reps, trial, name);
    case third.tag: return batch<third.tag>(cell, mode, reps, trial, name);
    case fourth.tag: return batch<fourth.tag>(cell, mode, reps, trial, name);
    case 'C': return batch<'C'>(cell, mode, reps, trial, name);
    case 'D': return batch<'D'>(cell, mode, reps, trial, name);
    default: std::abort();
  }
}

void controls() {
  Cell zero(1, 2, 0);
  zero.x = {-0.F, std::bit_cast<float>(0x7fc12345u)};
  zero.solve();
  Cell rounding(1, 2, 1);
  // The rounded square cancels the first term; an FMA leaves 2^-46.
  rounding.x = {-0x1.000004p0F, 0x1.000002p0F};
  rounding.a = {1.F,0.F, 0x1.000002p0F,0x1p-149F};
  rounding.solve();
  REQUIRE(rounding.answer[0] == 0.F && std::fma(rounding.x[1], rounding.a[2], rounding.x[0]) != 0.F);
  REQUIRE(rounding.answer[1] == 0x1p-149F);
  Cell odd(3, 5, 5), even(3, 5, 2), bad(2, 3, high);
  for (char arm : dynamic) {
    for (auto p : {&zero, &rounding, &odd, &even}) run(*p, arm);
    if (arm != 'D')
      for (auto mode : {shortX,shortA,denied}) run(bad, arm, mode);
  }
  Cell invalidEmpty(0, 3, high);
  for (char arm : withChecks) run(invalidEmpty, arm);
  Cell empty(0, 3), none(3, 0), singleton(2, 1);
  singleton.x = {-0.F,0x1p-149F};
  singleton.a = {1.F};
  singleton.solve();
  REQUIRE(std::bit_cast<unsigned>(singleton.answer[0]) == 0 &&
          std::bit_cast<unsigned>(singleton.answer[1]) == 1);
  for (char arm : orders[0]) {
    run(singleton, arm);
    run(empty, arm);
    run(none, arm);
  }
}

void study(const char *name, Shape h, Shape k, int count, bool timed) {
  Cell c(h,k);
  auto verify = [&] {
    for (char arm : orders[0]) {
      run(c, arm);
      if (arm != 'D')
        for (auto mode : {overlapX, overlapA, shortX, wrongX, shortA, shortY, denied, wrongY})
          run(c, arm, mode);
    }
  };
  verify();
  if (!timed) {
    std::printf("ORACLE,%s,%016llx\n",name,checksum(c.answer.data(),c.answer.size()));
    return;
  }
  for (unsigned i=0; i<std::size(orders); ++i)
    for (char arm : orders[i]) run(c, arm, normal, i ? count : count/8, i, name);
  verify();
}
} // namespace

int main(int argc, char **argv) {
  alarm(50);
  if (argc != 12 || std::strlen(argv[2]) != 32 ||
      (SV(argv[1]) != "check" && SV(argv[1]) != "measure")) {
    std::fputs("usage: compare check|measure TOKEN32 RUNTIME_PATH "
               "FIRST_SYMBOL FIRST_PATH SECOND_SYMBOL SECOND_PATH "
               "THIRD_SYMBOL THIRD_PATH FOURTH_SYMBOL FOURTH_PATH\n",
               stderr);
    return EXIT_FAILURE;
  }
  const bool timed = SV(argv[1]) == "measure";
  resetFP();
  // Adversarial FP controls set FTZ and DAZ. Do not set a reserved bit.
  alignas(16) unsigned char fx[512];
  _fxsave(fx);
  unsigned mask;
  std::memcpy(&mask, fx + 28, sizeof(mask)); // MXCSR_MASK
  REQUIRE((mask & 0x8040u) == 0x8040u);
  const int before = pinned();
  owners(argv + 4, arms);
  mappings(argv[3]);

  const auto startTime = timed ? start(CLOCK_PROCESS_CPUTIME_ID) : Stamp{};
  controls();
  study("small-5x9", 5, 9, 8192, timed);
  study("large-127x33", 127, 33, 32, timed);
  if (timed)
    controls();
  const auto delta = timed ? elapsed(startTime, CLOCK_PROCESS_CPUTIME_ID) : Stamp{};

  owners(argv + 4, arms);
  mappings(argv[3]);
  std::printf("HOST,%s,%s,%d,%lld,%lld,%lld,%d,%d,PASS\n", argv[1], argv[2],
              int(getpid()), delta.raw, delta.mono, delta.cpu, before, pinned());
  REQUIRE(std::fflush(stdout) == 0 && !std::ferror(stdout));
}
