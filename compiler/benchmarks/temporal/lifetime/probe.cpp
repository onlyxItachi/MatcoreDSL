// Untimed, Linux x64, one external scalar Release SDK DSO per process.
// src = unchanged compiler/examples/iterate_exposure; issue libexposure.so
// as in its README, into separate fresh absolute $arm directories, with or
// without --retire-temporaries. In each, using the matching $sdk and $src:
// /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict
//   -ffp-contract=off -I"$sdk/include" -I"$src" probe.cpp "$arm/libexposure.so"
//   -Xlinker -rpath -Xlinker "$arm" -o "$arm/probe"
// "$arm/probe"    # append --retire-temporaries only for that arm
// The argument selects expectations only. Verify DSO identity separately.
#include "api.h"
#include <algorithm>
#include <cfenv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string_view>
#include <vector>

#pragma STDC FENV_ACCESS ON
#pragma STDC FP_CONTRACT OFF

namespace {
void check(bool ok, int line, unsigned index = 0) {
  if (!ok) {
    std::fprintf(stderr, "FAIL probe.cpp:%d index=%u\n", line, index);
    std::_Exit(1);
  }
}

// Empirical model, not an ABI rule: ordinary replaceable new/new[] on this
// thread, libstdc++ vector<float> allocates the exact requested extent, and
// only tensor payloads exceed 512 B for these shapes. Reject extra/missing
// large requests; ignore control blocks and rank suffixes entirely. Peak is
// simultaneous requested payload bytes, not RSS, allocator capacity or time.
constexpr std::size_t cutoff = 512;
enum Phase { inside, returned, held };
struct Event {
  void *live{};
  std::size_t bytes{};
  unsigned after{}; // large requests seen at delete, not a source frontier
  Phase phase{};
};
struct Trace {
  Event events[8]{};
  unsigned count{}, inject{};
  std::size_t live{}, peak{};
  Phase phase{};
};
thread_local constinit Trace *watch = nullptr;

void *acquire(std::size_t bytes) {
  auto *t = watch;
  Event *e = nullptr;
  if (t && t->phase == inside && bytes > cutoff) {
    check(t->count < 8, __LINE__);
    e = &t->events[t->count++];
    e->bytes = bytes;
    if (t->count == t->inject) throw std::bad_alloc{};
  }
  void *p = std::malloc(bytes ? bytes : 1);
  if (!p) throw std::bad_alloc{};
  if (e) {
    e->live = p;
    t->live += bytes;
    t->peak = std::max(t->peak, t->live);
  }
  return p;
}

void dispose(void *p) noexcept {
  if (p && watch) {
    for (auto &e : watch->events) {
      if (p != e.live) continue;
      e.live = nullptr;
      e.after = watch->count;
      e.phase = watch->phase;
      watch->live -= e.bytes;
      break;
    }
  }
  std::free(p);
}
} // namespace

void *operator new(std::size_t n) { return acquire(n); }
void *operator new[](std::size_t n) { return acquire(n); }
void operator delete(void *p) noexcept { dispose(p); }
void operator delete[](void *p) noexcept { dispose(p); }
void operator delete(void *p, std::size_t) noexcept { dispose(p); }
void operator delete[](void *p, std::size_t) noexcept { dispose(p); }

namespace {
using Floats = std::vector<float>;
constexpr Shape a = 2, b = 3, d = 5, e = 11, cells = a*b*d*e;
constexpr Shape overflow = Shape{1} << 63;
static_assert(sizeof(float) == 4 && cells*sizeof(float) > cutoff);

float stage(float x, Shape trips, float rate) {
  for (Shape i = 0; i < trips; ++i) {
    volatile float product = x * rate;
    x = x + product;
  }
  return x;
}

void status(const m::Result &r, unsigned f, m::Error code) {
  const unsigned done = f ? f-1 : 8;
  check(r.ok() == !f && r.error() == code && r.failed_frontier() == f &&
        r.completed_frontier() == done && r.observation_count() == (done >= 4) &&
        r.publication_count() == Shape(done >= 3) + (done >= 7) &&
        r.completed_effect_frontier() == (done >= 7 ? 7 : done >= 4 ? 4 : done >= 3 ? 3 : 0),
        __LINE__, f);
  const auto loc = r.failure_location();
  constexpr unsigned column[] = {0,16,16,3,3,17,18,3};
  const std::string_view path = loc.file ? loc.file : "";
  check(f ? (path == "exposure.mdsl" || path.ends_with("/exposure.mdsl")) &&
            loc.line == 11+f && loc.column == column[f]
          : path.empty() && !loc.line && !loc.column, __LINE__, f);
}

// One payload per nonempty read, positive stage, snapshot and reduction.
// A stage with no trips extends its input's backing to the next consumer.
struct Expected {
  unsigned site[5]{}, count{};
  Expected(Shape k, Shape n1, Shape n2) {
    if (k) {
      site[count++] = 1;
      if (n1) site[count++] = 2;
      site[count++] = 4;
      if (n2) site[count++] = 5;
    }
    site[count++] = 6;
  }
  unsigned through(unsigned f) const {
    unsigned i = 0;
    while (i < count && site[i] <= f) ++i;
    return i;
  }
  void verify(const Trace &t, Shape k, bool retire, unsigned f) const {
    const auto attempts = t.inject ? t.inject : f ? through(f-1) : count;
    check(t.count == attempts && t.live == 0, __LINE__, t.count);
    for (unsigned i = 0; i < attempts; ++i) {
      const Event &got = t.events[i];
      const unsigned s = site[i];
      check(!got.live && got.bytes == cells*sizeof(float)*(s == 6 ? 1 : k), __LINE__, s);
      if (i+1 == t.inject) {
        check(got.after == 0, __LINE__, s);
        continue;
      }
      check(got.after >= i+1 && got.phase == (s == 4 ? held : inside), __LINE__, s);
      if (f) continue; // Failure cleanup need not follow successful exit intervals.
      unsigned last = 6;
      if (retire && s == 1 && through(2) == 2) last = 2;
      else if (retire && s <= 2 && through(5) != through(4)) last = 5;
      check(got.after == through(last), __LINE__, s);
    }
  }
};

void exercise(bool retire, Shape k, Shape n1, Shape n2, bool shifted,
              unsigned deny = 0, unsigned inject = 0) {
  const Expected plan(k,n1,n2);
  check(inject <= plan.count && (!k || k >= 3), __LINE__);
  const unsigned f = inject ? plan.site[inject-1] : deny == 1 ? 1 :
                     n1 >= overflow ? 2 : deny == 3 ? 3 : n2 >= overflow ? 5 : deny;
  const auto code = inject ? m::Error::allocation_failure :
                    f == 1 ? m::Error::insufficient_capacity :
                    f == 2 || f == 5 ? m::Error::extent_overflow :
                    f ? m::Error::access_denied : m::Error::ok;
  const Shape n = cells*k, offset = shifted ? 2 : n+2;
  constexpr float guard = -99991.f;
  Floats storage(n+offset+1,guard), out(cells+2,guard), first(n);
  for (Shape i = 0; i < n; ++i) storage[i+1] = float(int(i*31%137)-59)/23.f;
  if (k) {
    storage[1] = 0x1p24f;
    storage[1+d*e] = 1.f;
    storage[1+2*d*e] = -0x1p24f;
    for (Shape t = 3; t < k; ++t) storage[1+t*d*e] = 0.f;
    storage[2] = -0.f;
    storage[3] = 0x1.000002p0f;
  }
  const float r1 = n1 == 1 ? -0x1.fffffep-1f : 0.137f, r2 = -0.171f;
  auto want = storage, sums = out;
  if (!f) std::fill_n(sums.data()+1,cells,0.f);
  if (!f || f > 3) {
    for (Shape i = 0; i < n; ++i) {
      want[offset+i] = first[i] = stage(storage[1+i],n1,r1);
      if (!f) {
        // Increasing flat input order, scatter to the matching [a,b,d,e].
        const Shape j = (i/(k*d*e))*(d*e) + i%(d*e);
        sums[1+j] += stage(first[i],n2,r2);
      }
    }
  }
  constexpr auto rw = m::Access::read_write, ro = m::Access::read_only;
  const Signal signal{storage.data()+1,{a,b,k,d,e},deny == 1 ? 0 : n};
  const Signal checkpoint{storage.data()+offset,{a,b,k,d,e},n,deny == 3 ? ro : rw};
  const Totals totals{out.data()+1,{a,b,d,e},cells,deny == 7 ? ro : rw};
  Trace trace;
  trace.inject = inject;
  std::size_t retained = 0;
  const bool observed = !f || f > 4;
  {
    m::Observation snap;
    {
      watch = &trace;
      auto result = exposure(signal,checkpoint,totals,a,b,k,d,e,n1,r1,n2,r2);
      trace.phase = returned;
      status(result,f,code);
      check(!std::memcmp(storage.data(),want.data(),want.size()*sizeof(float)) &&
            !std::memcmp(out.data(),sums.data(),out.size()*sizeof(float)), __LINE__, f);
      if (observed) snap = result.observation(0);
    }
    trace.phase = held;
    std::fill(storage.begin(),storage.end(),guard);
    retained = trace.live;
    check(retained == (observed ? n*sizeof(float) : 0), __LINE__, f);
    if (observed) {
      check(snap.valid() && snap.rank() == 5, __LINE__, f);
      for (Shape i = 0; i < 5; ++i) check(snap.extent(i)==signal.extents[i], __LINE__, f);
      if (n) check(snap.data() && snap.data() == trace.events[plan.through(4)-1].live &&
                   !std::memcmp(snap.data(),first.data(),n*sizeof(float)),
                   __LINE__, f);
    }
  }
  watch = nullptr;
  plan.verify(trace,k,retire,f);
  if (!f) {
    std::printf("retire=%d k=%llu counts=%llu,%llu shift=%d payload=",retire,k,n1,n2,shifted);
    for (unsigned i = 0; i < trace.count; ++i) {
      const auto &x = trace.events[i];
      std::printf("%sf%u:%zu@%u%c",i ? "," : "",plan.site[i],x.bytes,x.after,
                  x.phase == held ? 'H' : 'I');
    }
    std::printf(" peak=%zu retained=%zu\n",trace.peak,retained);
  }
}
} // namespace

int main(int argc, char **argv) {
  const bool retire = argc == 2 && std::string_view(argv[1]) == "--retire-temporaries";
  check((argc == 1 || retire) && !std::fesetenv(FE_DFL_ENV), __LINE__);
  std::setbuf(stdout,nullptr);
  exercise(retire,13,3,5,false);
  exercise(retire,13,3,5,true);
  exercise(retire,13,0,5,true);
  exercise(retire,13,3,0,true);
  exercise(retire,13,0,0,true);
  exercise(retire,3,1,1,true);
  exercise(retire,0,2,4,false);
  exercise(retire,13,overflow,overflow,true,1);
  exercise(retire,13,overflow,overflow,true,3);
  exercise(retire,13,1,overflow,true,3);
  exercise(retire,13,0,overflow,true,7);
  exercise(retire,0,0,overflow,false,7);
  exercise(retire,13,3,5,true,7);
  for (unsigned slot = 1; slot <= Expected(13,3,5).count; ++slot)
    exercise(retire,13,3,5,true,0,slot);
  exercise(retire,0,0,0,false,0,1);
  std::printf("PASS exposure retire=%d\n",retire);
}
