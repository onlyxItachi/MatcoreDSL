// Included only after the issued helper in fault_test.cpp's private probe.
#include <algorithm>
#include <array>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace b1 {
namespace md = matcore::mdsl;
using Cells = std::array<float, 4>;
struct State {
  std::uint64_t failAllocation = 0, allocations = 0;
  unsigned failCandidate = 0, called = 0, used = 0;
  bool fpFault = false, enteredScope = true, injected = false, changedControls = false;
  std::array<char, 16> kinds{};
  std::array<std::uint64_t, 16> frontiers{};
};
State state;
void check(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(std::string(what) + " (allocation=" +
      std::to_string(state.failAllocation) + ", candidate=" + std::to_string(state.failCandidate) + ")");
}
mch::Code candidate(mch::detail::CandidateInput a, mch::detail::CandidateInput b,
                    mch::detail::CandidateOutput c, void *) {
  ++state.called;
  // A thrown assertion here would be translated by Session into the very
  // candidate_failure the test expects. Record independently observed facts.
  state.enteredScope &= std::fegetround() == FE_TONEAREST;
  if (state.called == state.failCandidate) {
    c.data[0] = 999; // partial mutation of adapter-private scratch, never public storage
    state.injected = true;
    if (state.fpFault) {
      state.changedControls = std::fesetround(FE_UPWARD) == 0 && std::fegetround() == FE_UPWARD;
      return mch::Code::ok; // Must be detected by Session itself.
    }
    return mch::Code::candidate_failure;
  }
  for (std::uint64_t i=0; i<c.rows; ++i) for (std::uint64_t j=0; j<c.columns; ++j) {
    float sum = 0;
    for (std::uint64_t k=0; k<a.columns; ++k) sum += a.data[i*a.columns+k] * b.data[k*b.columns+j];
    c.data[i*c.columns+j] = sum;
  }
  return mch::Code::ok;
}
} // namespace b1
extern "C" void b1Arm(mch::Session &s) noexcept {
  s.configureForTesting({b1::state.failAllocation, b1::state.failCandidate ? b1::candidate : nullptr, nullptr});
}
extern "C" void b1Record(mch::Session &s) noexcept {
  b1::state.allocations = s.allocationAttemptsForTesting();
}
extern "C" void b1Trace(char kind, std::uint64_t number) noexcept {
  auto &s = b1::state;
  if (s.used < s.kinds.size()) { s.kinds[s.used] = kind; s.frontiers[s.used] = number; }
  ++s.used;
}

namespace b1 {
std::uint64_t run(std::uint64_t allocation, unsigned failCandidate, bool fpFault, bool badPublish=false) {
  state = {};
  state.failAllocation = allocation;
  state.failCandidate = failCandidate;
  state.fpFault = fpFault;
  Cells a{1,2,3,4}, b{5,6,7,8}, d{0,1,2,0}, c{-3,-3,-3,-3}, e{-7,-7,-7,-7};
  const Cells first{19,22,43,50}, second{43,50,38,44};
  const auto untouchedC = c, untouchedE = e;
  std::fenv_t original{}, before{}, after{};
  check(std::fegetenv(&original) == 0 && std::fesetround(FE_DOWNWARD) == 0 &&
        std::feraiseexcept(FE_INVALID) == 0 && std::fegetenv(&before) == 0, "establish caller FP state");
  auto result = B1_TEST_ENTRY({a.data(),2,2,4}, {b.data(),2,2,4}, {d.data(),2,2,4},
      {c.data(),2,2,4,md::Access::read_write},
      {e.data(),2,2,badPublish ? 0ULL : 4ULL,md::Access::read_write}, 2,2,2);
  check(std::fegetenv(&after) == 0 && std::memcmp(&before, &after, sizeof(before)) == 0,
        "whole caller FP environment not restored");
  check(std::fesetenv(&original) == 0, "restore probe FP environment");
  const auto f = result.failed_frontier();
  const auto through = f ? f-1 : 10;
  check(result.ok() == (f == 0) && result.completed_frontier() == through, "wrong checked prefix");
  check(state.used == (f ? f : 10) && state.used <= state.kinds.size(), "wrong real shim invocation count");
  constexpr char kinds[] = "rrgporgpoc";
  for (unsigned i=0; i<state.used; ++i)
    check(state.frontiers[i] == i+1 && state.kinds[i] == kinds[i], "reordered or missing real operation");
  check(result.completed_effect_frontier() == (through >= 9 ? 9U : through >= 8 ? 8U :
        through >= 5 ? 5U : through >= 4 ? 4U : 0U), "wrong last observable effect");
  check(result.publication_count() == unsigned(through >= 4) + unsigned(through >= 8) &&
        result.observation_count() == unsigned(through >= 5) + unsigned(through >= 9), "wrong effect counts");
  check(c == (through >= 4 ? first : untouchedC) && e == (through >= 8 ? second : untouchedE),
        "a publication was incomplete, premature, or rolled back");
  c.fill(777); e.fill(888);
  for (unsigned i=0; i<result.observation_count(); ++i) {
    const auto o = result.observation(i);
    check(o.valid() && o.rows() == 2 && o.columns() == 2 &&
          std::equal(o.data(), o.data()+4, (i ? second : first).begin()), "observation lost owned snapshot");
  }
  if (f) {
    const auto where = result.failure_location();
    check(where.file && std::strstr(where.file,"two_gemm.mdsl") && where.line == f+10 && where.column != 0,
          "failure lost physical original source location");
  }
  if (failCandidate) {
    check(state.enteredScope && state.injected && state.changedControls == fpFault &&
          state.called == failCandidate && f == (failCandidate == 1 ? 3U : 7U) &&
          result.error() == md::Error::candidate_failure, "wrong candidate/FP-control failure");
  } else if (badPublish) {
    check(f == 8 && result.error() == md::Error::insufficient_capacity, "publication preparation did not fail");
  } else if (allocation) {
    check(state.allocations == allocation && f != 0 && result.error() == md::Error::allocation_failure,
          "numbered real allocation did not fail as requested");
  } else {
    check(f == 0 && result.ok(), "normal actual issued leaf path failed");
  }
  return f;
}
} // namespace b1

int main() {
  using namespace b1;
  try {
    run(0, 0, false); // Unmodified generated-strict math from the issued graph.
    const auto attempts = state.allocations;
    check(attempts > 0 && attempts <= 64, "unexpected actual test allocation count");
    std::array<bool, 11> faulted{};
    for (std::uint64_t n=1; n<=attempts; ++n) faulted.at(run(n, 0, false)) = true;
    check(faulted[1] && faulted[3] && faulted[5] && faulted[7] && faulted[9],
          "fault sweep missed a read, GEMM, or observation on an actual path");
    for (unsigned site : {1U,2U})
      for (bool fpFault : {false,true}) run(0, site, fpFault);
    run(0,0,false,true);
    std::printf("B1 issued control: %llu actual allocation faults, both scratch/FP failures, publication guard, success\n",
                static_cast<unsigned long long>(attempts));
    return 0;
  } catch (const std::exception &err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 1;
  }
}
