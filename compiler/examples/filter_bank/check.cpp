#include "api.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <vector>

enum Mode { normal, alias, badTaps, swapped, shortOut };
static unsigned caseId;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"case %u line %d: %s\n",caseId,__LINE__,#x); std::exit(1); } } while (0)

static void same(float actual, int expected) {
  CHECK(std::bit_cast<unsigned>(actual) == std::bit_cast<unsigned>(float(expected)));
}

static void check(Mode mode, Shape n, Shape k, Shape h, Shape w, Shape b, Shape c) {
  ++caseId;
  const Shape taps = k + (mode == badTaps);
  const Shape tb = mode == swapped ? c : b, tc = mode == swapped ? b : c;
  const Shape count = n*h*w*b*c;
  constexpr int guard = -555555;
  std::vector<float> x(n*k*h*w), a(b*c*taps), t(b*c);
  std::vector<float> pred(count+2,guard), out(n*b+2,guard);
  for (Shape i=0; i<x.size(); ++i) x[i] = int((i*7+i/4+2)%11)-5;
  for (Shape i=0; i<a.size(); ++i) a[i] = int((i*3+i/5+5)%7)-3;
  for (Shape i=0; i<t.size(); ++i) t[i] = int((i*5+1)%9)-4;

  // Scatter every source band into all filters. Then sum squared error
  // directly into per-scene bank bins, skipping the three axis reductions.
  // All integers stay below 2^24 in magnitude for these bounded cases.
  std::vector<int> p(count), loss(n*b);
  if (mode!=badTaps) {
    for (Shape i=0; i<x.size(); ++i) {
      const Shape band = i/(h*w)%k, pixel = i/(h*w*k)*(h*w) + i%(h*w);
      for (Shape f=0; f<b*c; ++f)
        p[pixel*b*c+f] += int(x[i])*int(a[f*k+band]);
    }
    for (Shape i=0; i<count; ++i) {
      const Shape f = i%(b*c), scene = i/(h*w*b*c);
      const int d = p[i] - (mode==alias ? p[f] : int(t[f]));
      loss[scene*b+f/c] += d*d;
    }
  }

  const Shape fail = mode==badTaps ? 3 : mode==swapped ? 7 : mode==shortOut ? 13 : 0;
  const Shape effects = fail==3 ? 0 : fail ? 1 : 2;
  constexpr auto rw = m::Access::read_write;
  m::Observation prior, final;
  {
    // Alias reads the just-published first pixel. All negative cases also
    // present an invalid final capacity, which cannot mask earlier failures.
    auto r = score({x.data(),{n,k,h,w},x.size()},{a.data(),{b,c,taps},a.size()},
                   {mode==alias ? pred.data()+1 : t.data(),{tb,tc},t.size()},
                   {pred.data()+1,{n,h,w,b,c},count,rw},{out.data()+1,{n,b},n*b-(fail!=0),rw},
                   n,k,h,w,b,c,taps,tb,tc);
    CHECK(r.ok()==!fail);
    CHECK(r.error()==(!fail ? m::Error::ok : fail==13 ? m::Error::insufficient_capacity : m::Error::shape_mismatch));
    CHECK(r.failed_frontier()==fail && r.completed_frontier()==(fail ? fail-1 : 15));
    CHECK(r.completed_effect_frontier()==(effects==2 ? 14 : effects ? 5 : 0));
    CHECK(r.publication_count()==effects && r.observation_count()==effects);
    if (fail) {
      auto loc = r.failure_location();
      CHECK(loc.file && std::string_view(loc.file).ends_with("score.mdsl") && loc.column);
      CHECK(loc.line==fail+6);
    }
    prior = r.observation(0);
    final = r.observation(1);
  }
  CHECK(pred.front()==guard && pred.back()==guard && out.front()==guard && out.back()==guard);
  for (Shape i=0; i<count; ++i) same(pred[i+1],effects ? p[i] : guard);
  for (Shape i=0; i<n*b; ++i) same(out[i+1],fail ? guard : loss[i]);
  std::fill(pred.begin(),pred.end(),-111.F);
  std::fill(out.begin(),out.end(),-222.F);
  CHECK(prior.valid()==bool(effects) && final.valid()==!fail);
  if (effects) {
    const Shape dims[]{n,h,w,b,c};
    CHECK(prior.rank()==5 && (!count || prior.data()));
    for (Shape i=0; i<5; ++i) CHECK(prior.extent(i)==dims[i]);
    for (Shape i=0; i<count; ++i) same(prior.data()[i],p[i]);
  }
  if (!fail) {
    CHECK(final.rank()==2 && final.rows()==n && final.columns()==b && final.data());
    for (Shape i=0; i<n*b; ++i) same(final.data()[i],loss[i]);
  }
}

int main() {
  for (Mode mode : {normal,alias,badTaps,swapped,shortOut}) check(mode,2,5,3,4,3,2);
  check(normal,3,2,1,7,2,4);
  check(normal,2,0,3,2,3,4);
  for (Mode mode : {normal,badTaps,swapped}) check(mode,1,4,0,3,2,3);
  std::printf("PASS: %u independent filter-bank cases\n",caseId);
}
