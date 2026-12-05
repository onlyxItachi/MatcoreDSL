// Private executable built with issued control/leaf IR and the TESTING adapter;
// not evidence about the optimized production ABI shims or source-private DSO.
#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pair_probe {
namespace md = matcore::mdsl;
using Cells = std::array<float, 4>;
struct Entry { char kind; std::uint64_t frontier; };
struct State {
  std::uint64_t failAllocation{}, allocations{}, offeredSecond{};
  unsigned failCapture{}, captures{}, used{}, callbacks{};
  bool inPair{}, rejectCallback{};
  std::array<Entry, 12> trace{};
  mch::CandidateReport report{};
} state;
void check(bool ok, const char *why) {
  if (!ok) throw std::runtime_error(std::string(why) + " (allocation=" +
      std::to_string(state.failAllocation) + ", FP capture=" + std::to_string(state.failCapture) + ")");
}
mch::Code singleOnly(mch::detail::CandidateInput, mch::detail::CandidateInput,
                     mch::detail::CandidateOutput, void *) {
  ++state.callbacks;
  return mch::Code::ok;
}
} // namespace pair_probe

extern "C" void b1Arm(mch::Session &s) noexcept {
  auto &p = pair_probe::state;
  s.configureForTesting({p.failAllocation, p.rejectCallback ? pair_probe::singleOnly : nullptr, nullptr});
}
extern "C" void b1Trace(char kind, std::uint64_t frontier) noexcept {
  auto &p = pair_probe::state;
  p.inPair = false;
  if (p.used < p.trace.size()) p.trace[p.used] = {kind, frontier};
  ++p.used;
}
extern "C" void b1Pair(std::uint64_t f1, std::uint64_t f2) noexcept {
  b1Trace('q', f1);
  pair_probe::state.offeredSecond = f2;
  pair_probe::state.inPair = true;
}
extern "C" void b1Record(mch::Session &s) noexcept {
  auto &p = pair_probe::state;
  p.inPair = false;
  p.allocations = s.allocationAttemptsForTesting();
  p.report = s.candidateReport();
}
// This test executable alone wraps capture. Fail before the original scope
// has modified any state; never intercept restoration or replace the math.
extern "C" int __real_fegetenv(std::fenv_t *) noexcept;
extern "C" int __wrap_fegetenv(std::fenv_t *out) noexcept {
  auto &p = pair_probe::state;
  if (p.inPair && ++p.captures == p.failCapture) return -1;
  return __real_fegetenv(out);
}

namespace pair_probe {
std::uint64_t run(std::uint64_t allocation, unsigned capture, bool rejectCallback = false) {
  state = {};
  state.failAllocation = allocation;
  state.failCapture = capture;
  state.rejectCallback = rejectCallback;
  Cells a{1,2,3,4}, b{5,6,7,8}, d{0,1,2,0};
  const Cells first = a, final{44,19,100,43}, untouched{-7,-7,-7,-7};
  Cells prefix = untouched, e = untouched;
  std::fenv_t original{}, before{}, after{};
  check(std::fegetenv(&original) == 0 && std::fesetround(FE_DOWNWARD) == 0 &&
        std::feraiseexcept(FE_INVALID) == 0 && std::fegetenv(&before) == 0, "set caller FP state");
  auto result = B1_TEST_ENTRY({a.data(),2,2,4}, {b.data(),2,2,4}, {d.data(),2,2,4},
      {prefix.data(),2,2,4,md::Access::read_write}, {e.data(),2,2,4,md::Access::read_write},
      2,2,2,2,2,2);
  check(std::fegetenv(&after) == 0 && std::memcmp(&before,&after,sizeof(before)) == 0,
        "caller FP state changed");
  check(std::fesetenv(&original) == 0, "restore probe FP state");
  const auto f = result.failed_frontier(), through = f ? f-1 : 10;
  check(f <= 10 && result.ok() == !f && result.completed_frontier() == through, "wrong retired prefix");
  // q is one actual call offering both frontiers, not a fictitious second
  // shim invocation (including when f1 rejects before f2 can begin).
  constexpr Entry expected[] = {{'r',1},{'r',2},{'r',3},{'p',4},{'o',5},{'q',6},{'p',8},{'o',9},{'c',10}};
  unsigned used = 0;
  for (const auto &step : expected) {
    if (f && step.frontier > f) break;
    check(used < state.used && state.trace[used].kind == step.kind &&
          state.trace[used].frontier == step.frontier, "wrong actual control path");
    ++used;
  }
  check(used == state.used && state.offeredSecond == (!f || f >= 6 ? 7U : 0U),
        "late/extra shim or wrong compound frontier");
  check(result.completed_effect_frontier() == (through >= 9 ? 9U : through >= 8 ? 8U :
        through >= 5 ? 5U : through >= 4 ? 4U : 0U), "wrong last completed effect");
  check(result.publication_count() == unsigned(through >= 4) + unsigned(through >= 8) &&
        result.observation_count() == unsigned(through >= 5) + unsigned(through >= 9), "wrong effect counts");
  check(prefix == (through >= 4 ? first : untouched) && e == (through >= 8 ? final : untouched),
        "missing/premature publication");
  prefix.fill(999); e.fill(999);
  for (unsigned i=0; i<result.observation_count(); ++i) {
    const auto o = result.observation(i);
    check(o.valid() && o.rows() == 2 && o.columns() == 2 &&
          std::equal(o.data(),o.data()+4,(i ? final : first).begin()), "lost owning observation");
  }
  if (f) {
    const auto loc = result.failure_location();
    check(loc.file && std::strstr(loc.file,"strict_fused_pair.mdsl") && loc.line == f+17 && loc.column != 0,
          "wrong original physical location");
  }
  if (allocation)
    check(f && state.allocations == allocation && result.error() == md::Error::allocation_failure,
          "actual numbered allocation did not fail");
  else if (capture)
    check(f == 5+capture && state.captures == capture && result.error() == md::Error::unsupported_fp_environment,
          "FP capture rejected at wrong source frontier");
  else if (rejectCallback)
    check(f == 6 && state.captures == 0 && result.error() == md::Error::candidate_incompatible,
          "single-GEMM callback was not rejected by the original producer guard");
  else check(result.ok(), "issued pair failed");
  check(state.callbacks == 0, "single-GEMM callback was invoked");
  if (f == 6 || f == 7) {
    check(state.report.frontier == f && state.report.code == result.error() &&
          state.report.actual == mch::Implementation::none && !state.report.invocation_attempted &&
          !state.report.value_issued, "failed guard claimed a math call/value");
    if (allocation) check(f == 7 && state.captures == 1, "wrong FP/allocation order");
  } else if (!f || f > 7) {
    check(state.captures == 2 && state.report.frontier == 7 && state.report.code == mch::Code::ok &&
          state.report.actual == mch::Implementation::generated_strict_fused_pair &&
          state.report.invocation_attempted && state.report.value_issued, "missing real strict pair result");
  } else check(state.captures == 0 && state.report.frontier == 0, "pair ran after early failure");
  return f;
}
} // namespace pair_probe

int main() {
  using namespace pair_probe;
  try {
    run(0,0);
    const auto attempts = state.allocations;
    check(attempts > 0 && attempts <= 64, "unexpected allocation count");
    std::array<unsigned,11> faults{};
    for (std::uint64_t n=1; n<=attempts; ++n) ++faults.at(run(n,0));
    check(faults[1] && faults[2] && faults[3] && faults[5] && !faults[6] &&
          faults[7] == 4 && faults[9], "missed snapshot, final output or panel workspace allocation");
    run(0,1); run(0,2); run(0,0,true);
    std::printf("Issued pair control: %llu real allocation faults, both FP capture failures, callback refusal, success\n",
                static_cast<unsigned long long>(attempts));
    return 0;
  } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
