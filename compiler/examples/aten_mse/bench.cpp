// Optional Linux host comparison, not an ATen benchmark. Link the actual
// generated-strict shared region from producer.mdsl (see README.md):
// From this directory, with absolute paths for the matching SDK and DSO:
// clang++-21 -std=c++20 -O3 -fno-fast-math -ffp-contract=off -fno-lto -I"$sdk/include" bench.cpp -L"$dir" -Wl,-rpath,"$dir" -lmse -o "$dir/bench"
// taskset -c "$allowed_cpu" "$dir/bench" > "$dir/batches.csv"
// Retain both streams, exact compiler/flags, host info and both binary hashes.
//
// A = direct native loop. B = checked DSO call including private allocation,
// snapshots, publication, status check and Result destruction. Both use the
// same disjoint caller buffers, with no timed caller allocation or I/O.
// Per shape: eight fixed AB/BA pairs, no filtering or retries. Require every
// batch >= 1 ms, each arm max/min <= 1.20, and ALL paired B/A times <= 0.95
// or ALL >= 1.05 to name the lower wall time. Otherwise inconclusive. These
// are local, warm, repeated-call measurements, not a general speed claim.
// Define MDSLC_BENCH_REUSE to pair two checked regions instead, identical
// except for entry name and --optimization. Link both with one installed SDK.
#include "producer.h"
#ifdef MDSLC_BENCH_REUSE
decltype(pipeline) recycled;
#endif

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sched.h>
#include <vector>

namespace {
namespace m = matcore::mdsl;
using m::Shape;
using Clock = std::chrono::steady_clock;
using Nanoseconds = std::chrono::nanoseconds;

[[noreturn]] void fail(const char *message) {
  std::fprintf(stderr, "invalid run: %s\n", message);
  std::exit(EXIT_FAILURE);
}

[[gnu::noinline]] void native(const float *__restrict x, const float *__restrict y,
                              float *__restrict out, Shape count) noexcept {
  for (Shape i = 0; i < count; ++i) {
    const float difference = x[i] - y[i];
    out[i] = difference * difference;
  }
}

struct Pair {
  long long a, b; // total nanoseconds
};

void measure(Shape n, Shape c, Shape h, Shape w, int iterations) {
  const Shape count = n * c * h * w;
  std::vector<float> x(count), y(count), out(count), expected(count);
  for (Shape i = 0; i < count; ++i) {
    x[i] = (int(i % 251) - 125) / 17.0f;
    y[i] = (int(i % 233) - 116) / 13.0f;
    // For these bounded inputs each double operation is exact. Independently
    // round to binary32 after each operation in the untimed scalar oracle.
    const float diff = static_cast<float>(double(x[i]) - double(y[i]));
    expected[i] = static_cast<float>(double(diff) * double(diff));
  }
  const auto originalX = x, originalY = y;
  using View = m::tensor_view<float, 4>;
  const View input{x.data(), {n, c, h, w}, count, m::Access::read_only};
  const View target{y.data(), {n, c, h, w}, count, m::Access::read_only};
  const View loss{out.data(), {n, c, h, w}, count, m::Access::read_write};
  auto batch = [&](auto invoke, int repetitions) -> long long {
    std::fill(out.begin(), out.end(), -1.0f);
    const auto start = Clock::now();
    for (int i = 0; i < repetitions; ++i) {
      // Make inputs opaque; force every invocation's stores to be observable.
      asm volatile("" : : "r"(input.data), "r"(target.data), "r"(loss.data) : "memory");
      invoke();
      asm volatile("" : : "r"(loss.data) : "memory");
    }
    const auto stop = Clock::now();
    const auto bytes = count * sizeof(float);
    if (std::memcmp(expected.data(), out.data(), bytes) ||
        std::memcmp(originalX.data(), x.data(), bytes) ||
        std::memcmp(originalY.data(), y.data(), bytes))
      fail("output or read-only input bit mismatch");
    return std::chrono::duration_cast<Nanoseconds>(stop - start).count();
  };
  auto checked = [&](auto function) {
    const auto result = function(input, target, loss, n, c, h, w);
    if (!result.ok())
      fail(result.message());
  };

#ifdef MDSLC_BENCH_REUSE
  auto a = [&] { checked(pipeline); };
  auto b = [&] { checked(recycled); };
#else
  auto a = [&] { native(input.data, target.data, loss.data, count); };
  auto b = [&] { checked(pipeline); };
#endif

  // Single-call checks, then a fixed untabulated warmup of each path.
  batch(a, 1);
  batch(b, 1);
  batch(a, iterations / 8);
  batch(b, iterations / 8);
  std::array<Pair, 8> pairs;
  for (unsigned i = 0; i < pairs.size(); ++i) {
    if (i % 2 == 0) {
      pairs[i].a = batch(a, iterations);
      pairs[i].b = batch(b, iterations);
    } else {
      pairs[i].b = batch(b, iterations);
      pairs[i].a = batch(a, iterations);
    }
  }
  batch(b, 1);
  batch(a, 1);

  bool bLower = true, aLower = true;
  for (unsigned i = 0; i < pairs.size(); ++i) {
    const auto [ta, tb] = pairs[i];
    std::printf("%llux%llux%llux%llu,%d,%u,%s,%lld,%lld\n", n, c, h, w,
                iterations, i + 1, i % 2 ? "BA" : "AB", ta, tb);
    bLower &= 100 * tb <= 95 * ta;
    aLower &= 100 * tb >= 105 * ta;
  }
  auto stable = [&](auto member) {
    const auto [lo, hi] = std::ranges::minmax_element(pairs, {}, member);
    return (*lo).*member >= 1'000'000 && 5 * ((*hi).*member) <= 6 * ((*lo).*member);
  };
  const bool bothStable = stable(&Pair::a) && stable(&Pair::b);
  std::fprintf(stderr, "%llux%llux%llux%llu: %s\n", n, c, h, w,
               !bothStable ? "inconclusive (floor or stability)"
               : bLower    ? "B lower wall time"
               : aLower    ? "A lower wall time"
                           : "inconclusive (separation)");
}
} // namespace

int main() {
  cpu_set_t cpus;
  if (sched_getaffinity(0, sizeof(cpus), &cpus) != 0 || CPU_COUNT(&cpus) != 1)
    fail("use taskset -c with one allowed CPU");
  if (std::fesetenv(FE_DFL_ENV) != 0)
    fail("cannot set default FP environment");
#ifdef MDSLC_BENCH_REUSE
  std::fprintf(stderr, "CPU %d; A=fresh B=reuse; batch wall time\n", sched_getcpu());
  std::puts("shape,iterations,pair,order,fresh_ns,reuse_ns");
#else
  std::fprintf(stderr, "CPU %d; A=native B=issued; batch wall time\n", sched_getcpu());
  std::puts("shape,iterations,pair,order,native_ns,issued_ns");
#endif
  measure(1, 1, 16, 16, 131072);
  measure(2, 8, 64, 64, 512);
}
