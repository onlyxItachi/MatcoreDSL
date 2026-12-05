// Ordinary host oracle only. The selected region is fully written in the TU.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {
using Cells = std::array<float,4>;
void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
md::Storage view(float *p, unsigned n=4) { return {p,2,2,n,md::Access::read_write}; }
void run(unsigned alias, unsigned bad) {
  Cells a{1,2,3,4}, b{5,6,7,8}, d{0,1,2,0}, e{-9,-9,-9,-9}, separate{-8,-8,-8,-8};
  const Cells first{19,22,43,50}, untouched = e;
  // Clobber starts at C+1 for a partial overlap (all views are valid).
  std::array<float,7> arena{-77,-3,-3,-3,-3,-4,-88};
  auto *c = arena.data()+1;
  auto *clobber = alias==0 ? separate.data() : alias==1 ? c : c+1;
  const auto rr = bad==2 ? std::numeric_limits<md::Shape>::max() : bad==1 ? md::Shape{1} : md::Shape{2};
  const auto cc = bad==2 ? md::Shape{0} : md::Shape{2};
  auto result = pipeline(view(a.data()),view(b.data()),view(c),view(d.data(),bad?0:4),view(e.data()),
#ifdef MDSLC_TEST_CLOBBER
                         view(clobber),
#endif
                         rr,cc);
#ifdef MDSLC_TEST_CLOBBER
  constexpr unsigned late=7, prior=6;
  check(std::equal(a.begin(),a.end(),clobber),"intervening publication lost");
#else
  constexpr unsigned late=6, prior=5;
#endif
  const Cells expected_c = alias==1?a:alias==2?Cells{19,1,2,3}:first;
  // Hard-coded noncommuting products, independent of the compiled program.
  const Cells expected_e = alias==1?Cells{4,1,8,3}:alias==2?Cells{2,19,6,2}:Cells{44,19,100,43};
  check(std::equal(expected_c.begin(),expected_c.end(),c),"wrong latest physical C");
  check(arena.front()==-77 && arena.back()==-88 && (alias==2 || arena[5]==-4),"clobber escaped its extent");
  if (bad) {
    const auto failed = late + unsigned(bad==3);
    const auto error = bad==1?md::Error::shape_mismatch:bad==2?md::Error::extent_overflow:md::Error::insufficient_capacity;
    const auto loc = result.failure_location();
    check(!result.ok() && result.error()==error && result.failed_frontier()==failed &&
          result.completed_frontier()==failed-1 && result.completed_effect_frontier()==prior,
          "competing failure before late invalid D was reordered or lost");
    check(loc.file && !std::strcmp(loc.file,fixture_file) && loc.line==late_read_line+unsigned(bad==3) &&
          loc.column>0, "wrong original read location");
    check(result.publication_count()==prior-4 && result.observation_count()==1 && e==untouched,
          "failed read advanced effects");
  } else {
    check(result.ok() && result.completed_frontier()==late+5 && result.completed_effect_frontier()==late+4 &&
          result.publication_count()==prior-3 && result.observation_count()==2 && e==expected_e,
          "wrong complete source output/effect trace");
  }
  auto first_owner = result.observation(0);
  std::fill_n(c,4,777); e.fill(888);
  check(first_owner.valid() && first_owner.rows()==2 && first_owner.columns()==2 &&
        std::equal(first.begin(),first.end(),first_owner.data()),"first owning observation was not retained");
  if (!bad) {
    auto second = result.observation(1);
    check(second.valid() && second.rows()==2 && second.columns()==2 &&
          std::equal(expected_e.begin(),expected_e.end(),second.data()),"final observation is not owned");
  }
}
} // namespace
int main() {
  try {
#ifdef MDSLC_TEST_CLOBBER
    for (unsigned alias : {0U,1U,2U}) for (unsigned bad : {0U,1U,2U,3U}) run(alias,bad);
    std::puts("PASS invalidation: disjoint/exact/partial x four source traces");
#else
    for (unsigned bad : {0U,1U,2U,3U}) run(0,bad);
    std::puts("PASS forwarding: success, late shape, extent priority, subsequent capacity");
#endif
  } catch (const std::exception &e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
