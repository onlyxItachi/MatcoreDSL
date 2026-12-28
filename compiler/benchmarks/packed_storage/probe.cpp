// Untimed consumer. Count requests on the calling thread, not resident pages.
// No runtime hooks or compiler internals. See README.md for the limits.
#include "packed.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <vector>

#ifdef NDEBUG
#error "The packed probe requires active checks"
#endif

namespace {
struct Request {
  void *address;
  std::size_t bytes;
  bool array;
  unsigned begin, end;
};

struct Stats {
  std::array<Request, 512> entries;
  unsigned count, tick;
  std::size_t total, live, peak;
};
thread_local Stats *tracking = nullptr;

void *acquire(std::size_t bytes, bool array) {
  auto *p = std::malloc(bytes ? bytes : 1);
  if (!p) throw std::bad_alloc();
  if (auto *s = tracking) {
    assert(s->count < s->entries.size());
    s->entries[s->count++] = {p, bytes, array, ++s->tick, 0};
    s->total += bytes;
    s->live += bytes;
    s->peak = std::max(s->peak, s->live);
  }
  return p;
}

void release(void *p, bool array) noexcept {
  if (!p) return;
  if (auto *s = tracking) {
    unsigned i = s->count;
    while (i && s->entries[i-1].address != p) --i;
    assert(i && "untracked delete");
    auto &item = s->entries[i-1];
    assert(item.array == array && item.bytes <= s->live);
    s->live -= item.bytes;
    item.address = nullptr;
    item.end = ++s->tick;
  }
  std::free(p);
}
} // namespace

void *operator new(std::size_t n) { return acquire(n, false); }
void *operator new[](std::size_t n) { return acquire(n, true); }
void operator delete(void *p) noexcept { release(p, false); }
void operator delete[](void *p) noexcept { release(p, true); }
void operator delete(void *p, std::size_t) noexcept { release(p, false); }
void operator delete[](void *p, std::size_t) noexcept { release(p, true); }


// Identical small and large shapes to the paired latency study. The zero
// query makes weights exactly 1/S at these power-of-two S; the separate,
// uninstrumented example drives the nontrivial numerical and failure cases.
static void run(Shape s, Shape b, Shape t, Shape d) {
  const auto n = s * b * t * d;
  std::vector<float> x(n, 1.f), g(d, 1.f), q(d, 0.f), out(b * t * d);
  History values{x.data(), {s, b, t, d}, n};
  Vector gain{g.data(), {d}, d}, query{q.data(), {d}, d};
  Output end{out.data(), {b, t, d}, b * t * d, m::Access::read_write};
  const auto call = [&] {
    return pipeline(values, gain, query, end, s, b, t, d, float(d), 1.e-5f);
  };
  { auto warm = call(); assert(warm.ok()); }
  std::fill(out.begin(), out.end(), -1.f);
  Stats stats{};
  std::size_t resultLive = 0;
  unsigned returned = 0;
  tracking = &stats;
  {
    auto result = call();
    resultLive = stats.live;
    returned = stats.tick;
    assert(result.ok() && result.completed_frontier() == 26 &&
           result.completed_effect_frontier() == 25 &&
           result.publication_count() == 1 && result.observation_count() == 1);
    const auto held = result.observation(0);
    assert(held.valid() && held.data() && held.rank() == 3 &&
           held.extent(0) == b && held.extent(1) == t && held.extent(2) == d);
    constexpr auto one = std::bit_cast<unsigned>(1.f);
    for (float &v : out) {
      assert(std::bit_cast<unsigned>(v) == one);
      v = -2.f;
    }
    for (std::size_t i = 0; i < out.size(); ++i)
      assert(std::bit_cast<unsigned>(held.data()[i]) == one);
  }
  tracking = nullptr;
  assert(stats.count && stats.live == 0);
  unsigned dense = 0;
  for (const auto &r : stats.entries) {
    assert(!r.address);
    dense += r.bytes == n * sizeof(float);
  }
  std::printf("%zu,%u,%zu,%zu,%zu,%u,%u,", std::size_t(n), stats.count,
              stats.total, stats.peak, resultLive, dense, returned);
  for (unsigned i = 0; i < stats.count; ++i) {
    const auto &r = stats.entries[i];
    std::printf("%s%u:%u:%zu", i ? ";" : "", r.begin, r.end, r.bytes);
  }
  std::putchar('\n');
}

int main() {
  std::puts("input_elements,allocs,requested_B,peak_live_B,result_live_B,input_sized_requests,return_tick,requests");
  run(4, 1, 8, 32);
  run(8, 2, 32, 64);
}
