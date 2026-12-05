// Generated testing shell only: calls the unchanged issued CFG, with the real
// TESTING Session. No candidate override; even fault sweeps use issued math.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
namespace sweep {
namespace md = matcore::mdsl;
using Cells = std::array<float,4>;
struct State {
  mch::Session *session{};
  std::uint64_t failAt{}, attempts{};
  unsigned calls{};
  std::array<char,16> kinds{};
  std::array<std::uint64_t,16> frontiers{}, entryAttempts{};
};
State state;
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
}
extern "C" void b1Arm(mch::Session &s) noexcept {
  sweep::state.session = &s;
  s.configureForTesting({sweep::state.failAt,nullptr,nullptr});
}
extern "C" void b1Trace(char kind, std::uint64_t frontier) noexcept {
  auto &s = sweep::state;
  if (s.calls < s.kinds.size()) {
    s.kinds[s.calls] = kind;
    s.frontiers[s.calls] = frontier;
    s.entryAttempts[s.calls] = s.session->allocationAttemptsForTesting();
  }
  ++s.calls;
}
extern "C" void b1Record(mch::Session &s) noexcept { sweep::state.attempts = s.allocationAttemptsForTesting(); }
namespace sweep {
std::uint64_t run(std::uint64_t number, bool expectFailure) {
  state = {};
  state.failAt = number;
  Cells a{1,2,3,4}, b{5,6,7,8}, c{-3,-3,-3,-3}, d{0,1,2,0}, e{-7,-7,-7,-7};
  const Cells first{19,22,43,50}, second{44,19,100,43}, oldC=c, oldE=e;
  auto result = B1_TEST_ENTRY({a.data(),2,2,4},{b.data(),2,2,4},{c.data(),2,2,4,md::Access::read_write},
      {d.data(),2,2,4},{e.data(),2,2,4,md::Access::read_write},2,2);
  auto f = result.failed_frontier();
  const auto through = f ? f-1 : 11;
  check(state.calls == (f ? f : 11) && state.calls <= state.kinds.size(), "operations attempted beyond failure");
  constexpr auto kinds = B1_TEST_FORWARD ? "rrgpofrgpoc" : "rrgporrgpoc";
  for (unsigned i=0; i<state.calls; ++i)
    check(state.frontiers[i]==i+1 && state.kinds[i]==kinds[i], "wrong operation/version on actual path");
  check(result.completed_frontier()==through && result.completed_effect_frontier()==
        (through>=10?10U:through>=9?9U:through>=5?5U:through>=4?4U:0U), "wrong completed frontier prefix");
  check(result.publication_count()==unsigned(through>=4)+unsigned(through>=9) &&
        result.observation_count()==unsigned(through>=5)+unsigned(through>=10), "wrong effect prefix");
  check(c==(through>=4?first:oldC) && e==(through>=9?second:oldE), "incorrect destination prefix");
  c.fill(777); e.fill(888);
  for (unsigned i=0; i<result.observation_count(); ++i) {
    auto o = result.observation(i);
    const auto &want = i ? second : first;
    check(o.valid() && o.rows()==2 && o.columns()==2 && std::equal(want.begin(),want.end(),o.data()),
          "earlier owning observation changed");
  }
  if (expectFailure) {
    auto loc = result.failure_location();
    check(!result.ok() && f && state.attempts==number && result.error()==md::Error::allocation_failure &&
          loc.file && std::strstr(loc.file,"forward.mdsl") && loc.line==f+5,
          "injected allocation reported wrong error/source");
  } else check(result.ok() && !f, "successful control/missing allocation should not fail");
  return f;
}
} // namespace sweep
int main() {
  using namespace sweep;
  try {
    run(0,false);
    const auto total = state.attempts;
    // Counters at actual f6/f7 shim entry isolate only the checked late read.
    const auto before = state.entryAttempts[5], after = state.entryAttempts[6];
    check(total>0 && total<=64 && after>=before, "invalid measured allocation envelope");
    const auto late = after-before;
    check(B1_TEST_FORWARD ? late==0 : late>0, "incorrect real late-read allocation behavior");
    std::uint64_t lateFaults=0;
    for (std::uint64_t n=1; n<=total; ++n) lateFaults += run(n,true)==6;
    check(lateFaults==late, "numbered faults at late read differ from its measured allocations");
    run(total+1,false);
    check(state.attempts==total, "out-of-range fault invented an allocation");
    std::printf("observed_allocations %llu %llu\n", static_cast<unsigned long long>(total),
                static_cast<unsigned long long>(late));
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what()); return 1;
  }
}
