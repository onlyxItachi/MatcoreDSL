// Linux x86-64 developer comparison. Keep all five arms in one consumer;
// preparation, full-buffer validation and output are outside batch timestamps.
#include "client.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <filesystem>
#include <iterator>
#include <link.h>
#include <sched.h>
#include <string_view>
#include <unistd.h>
#include <immintrin.h>

#pragma STDC FENV_ACCESS ON

namespace {
namespace fs = std::filesystem;
using Ns = long long;
using SV = std::string_view;
constexpr float sentinel = -913719.F;
constexpr auto write = m::Access::read_write;

#define REQUIRE(expr)                                                          \
  do {                                                                         \
    if (!(expr)) {                                                             \
      std::fprintf(stderr, "%s:%d: comparison failed: %s\n", __FILE__,         \
                   __LINE__, #expr);                                           \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (false)

// The launcher chooses the CPU. The first check, before any batch, fixes
// the only acceptable logical CPU for the rest of this process.
int pinned() {
  cpu_set_t set;
  REQUIRE(sched_getaffinity(0, sizeof set, &set) == 0);
  if (CPU_COUNT(&set) != 1) {
    std::fputs("pin this process to one logical CPU with taskset\n", stderr);
    std::exit(EXIT_FAILURE);
  }
  const int cpu = sched_getcpu();
  REQUIRE(cpu >= 0 && CPU_ISSET(cpu, &set));
  static const int initial = cpu;
  if (cpu != initial) {
    std::fprintf(stderr, "CPU changed: started on %d, now on %d\n", initial, cpu);
    std::exit(EXIT_FAILURE);
  }
  REQUIRE(std::distance(fs::directory_iterator("/proc/self/task"),
                        fs::directory_iterator{}) == 1);
  return cpu;
}

struct State {
  unsigned mxcsr;
  unsigned short cw, sw;
  bool operator==(const State &) const = default;
};

State state() {
  State s{_mm_getcsr(), 0, 0};
  asm volatile("fnstcw %0" : "=m"(s.cw));
  asm volatile("fnstsw %0" : "=am"(s.sw));
  return s;
}

void resetFP() {
  REQUIRE(std::fesetenv(FE_DFL_ENV) == 0);
  REQUIRE(std::fegetround() == FE_TONEAREST && state().mxcsr == 0x1f80);
}

Ns clockNs(clockid_t id) {
  timespec t{};
  REQUIRE(clock_gettime(id, &t) == 0);
  return Ns(t.tv_sec) * 1000000000LL + t.tv_nsec;
}

struct Stamp {
  Ns raw, mono, cpu;
};

// RAW is the innermost clock on both edges.
Stamp start(clockid_t id) {
  auto cpu = clockNs(id), mono = clockNs(CLOCK_MONOTONIC);
  return {clockNs(CLOCK_MONOTONIC_RAW), mono, cpu};
}

Stamp elapsed(Stamp t, clockid_t id) {
  return {clockNs(CLOCK_MONOTONIC_RAW) - t.raw,
          clockNs(CLOCK_MONOTONIC) - t.mono, clockNs(id) - t.cpu};
}

void owners(char **args) {
  void *addresses[4]{};
  for (int index = 0; index < 4; ++index) {
    auto symbol = args[index * 2], expected = args[index * 2 + 1];
    Dl_info info{};
    auto address = addresses[index] = dlsym(RTLD_DEFAULT, symbol);
    REQUIRE(address && dladdr(address, &info) && info.dli_fname && info.dli_sname);
    REQUIRE(SV(info.dli_sname) == symbol && fs::canonical(info.dli_fname) == expected);
    for (int i = 0; i < index; ++i)
      REQUIRE(addresses[i] != address);
    std::printf("OWNER|%s|%s\n", symbol, expected);
  }
  REQUIRE(std::fflush(stdout) == 0);
}

void mappings() {
  REQUIRE(dl_iterate_phdr([](dl_phdr_info *info, std::size_t, void *) {
    SV file = info->dlpi_name;
    if (!file.starts_with("linux-vdso")) {
      auto path = fs::canonical(file.empty() ? SV("/proc/self/exe") : file);
      std::printf("MAP|%s\n", path.c_str());
    }
    return 0;
  }, nullptr) == 0);
  REQUIRE(std::fflush(stdout) == 0);
}

// FNV-1a-64 over binary32 bytes, least significant first (including signed zero).
unsigned long long checksum(const float *values, std::size_t count) {
  static_assert(sizeof(unsigned long long) == 8);
  unsigned long long hash = 14695981039346656037ULL;
  for (std::size_t i = 0; i < count; ++i) {
    const auto bits = std::bit_cast<std::uint32_t>(values[i]);
    for (unsigned shift = 0; shift < 32; shift += 8)
      hash = (hash ^ ((bits >> shift) & 0xffu)) * 1099511628211ULL;
  }
  return hash;
}

void same(const char *what, const float *got, const Vec &expected) {
  if (expected.empty())
    return;
  REQUIRE(got);
  if (!std::memcmp(got, expected.data(), expected.size() * sizeof(float)))
    return;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    const auto actual = std::bit_cast<unsigned>(got[i]);
    const auto wanted = std::bit_cast<unsigned>(expected[i]);
    if (actual != wanted) {
      std::fprintf(stderr, "%s[%zu]: got %08x, expected %08x\n",
                   what, i, actual, wanted);
      std::exit(EXIT_FAILURE);
    }
  }
  std::abort();
}

struct Shape4 {
  Shape b, r, h, d;
  Shape n() const { return b * r * h * d; }
};

struct Cell {
  Shape4 shape;
  Vec x, y, oldX, oldY, expected, out;

  Cell(Shape4 dims, Vec a = {}, Vec c = {}) : shape(dims), x(a), y(c) {
    const auto [b, r, h, d] = dims;
    const auto n = dims.n();
    if (x.empty() && n) {
      // Restart for each size; consume the entire X stream before Y.
      std::uint32_t seed = 20261217;
      for (auto *v : {&x, &y}) {
        v->resize(n);
        for (auto &t : *v) {
          seed = seed * 1664525u + 1013904223u;
          t = float(int(seed >> 8) - 8388608) * (v == &x ? 0x1p-23F : 0x1p-24F);
        }
      }
    }
    REQUIRE(x.size() == n && y.size() == n);
    oldX = x;
    oldY = y;

    // Independent output-index gather in binary64. Round each operation
    // separately to binary32, including every step of the increasing-row sum.
    expected.resize(b * h * d);
    for (Shape k = 0; k < expected.size(); ++k) {
      const auto first = (k / (h * d)) * r * h * d + k % (h * d);
      float sum = 0;
      for (Shape j = 0; j < r; ++j) {
        const auto i = first + j * h * d;
        const float p = float(double(x[i]) - y[i]);
        const float q = float(double(p) * p);
        sum = float(double(sum) + q);
      }
      expected[k] = sum;
    }
    out.resize(expected.size() + 2);
  }
};

enum Case { regular, overX, overY, shortX, shortY, badMap, shortOut, deniedOut };

// Separate instantiations keep each arm's call edge visible at the final link.
template<char arm>
[[gnu::noinline]] void batch(Cell &c, Case mode, int count, int trial,
                             const char *label) {
  constexpr bool sdk = arm != 'C';
  const bool timed = trial >= 0, alias = mode == overX || mode == overY;
  const Shape fail = mode == shortX ? 1
                     : mode == shortY ? 2
                     : mode == badMap ? 3
                     : mode == shortOut || mode == deniedOut ? 6 : 0;
  const auto error = mode == badMap ? m::Error::shape_mismatch
                     : mode == deniedOut ? m::Error::access_denied
                     : fail ? m::Error::insufficient_capacity : m::Error::ok;
  const auto [b, r, h, d] = c.shape;
  const Shape s = r - (mode == badMap), n = c.shape.n(), len = c.expected.size();
  REQUIRE(mode == regular || (!timed && count == 1 && n > len && len > 0));
  std::fill(c.out.begin(), c.out.end(), sentinel);
  auto *dst = mode == overX ? c.x.data() + 1
              : mode == overY ? c.y.data() + 1 : c.out.data() + 1;

  // Deliberately compete: short X also shortens Y, and every earlier
  // failure competes with a short output. Only the first fault may win.
  Batch x{c.x.data(), {b, r, h, d}, n - (mode == shortX)};
  Batch y{c.y.data(), {b, s, h, d}, n - bool(fail && fail <= 2)};
  Scores out{dst, {b, h, d}, len - bool(fail && mode != deniedOut),
             mode == deniedOut ? m::Access::read_only : write};
  m::Observation observed;
  std::shared_ptr<const Snapshot> retained;
  const int before = pinned();
  resetFP();
  if (!timed) {
    REQUIRE(std::fesetround(FE_UPWARD) == 0 && std::feraiseexcept(FE_DIVBYZERO) == 0);
    _mm_setcsr(_mm_getcsr() | 0x8040u); // FTZ and DAZ
    REQUIRE((_mm_getcsr() & 0x8040u) == 0x8040u &&
            std::fegetround() == FE_UPWARD && std::fetestexcept(FE_DIVBYZERO));
  }
  const auto saved = state();

  // Batch boundary includes status checks, result destruction on every
  // call and retention of the last successful observation.
  const auto t = timed ? start(CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  for (int i = 0; i < count; ++i) {
    if constexpr (sdk) {
      constexpr auto entry = arm == 'S' ? sdkChainS : arm == 'T' ? sdkChainT
                            : arm == 'U' ? sdkChainU : sdkChainV;
      auto result = entry(x, y, out, b, r, h, d, s);
      REQUIRE(result.ok() == !fail && result.error() == error &&
              result.failed_frontier() == fail);
      REQUIRE(result.completed_frontier() == (fail ? fail - 1 : 8));
      REQUIRE(result.completed_effect_frontier() == (fail ? 0 : 7));
      REQUIRE(result.publication_count() == !fail && result.observation_count() == !fail);
      if (fail) {
        constexpr auto file = arm == 'S' ? "chainS.mdsl" : arm == 'T' ? "chainT.mdsl"
                             : arm == 'U' ? "chainU.mdsl" : "chainV.mdsl";
        auto loc = result.failure_location();
        REQUIRE(loc.file && SV(loc.file).ends_with(file) &&
                loc.line == 4 + fail && loc.column);
      } else if (i + 1 == count) {
        observed = result.observation(0);
      }
    } else {
      auto result = checkedChain(x, y, out, b, r, h, d, s);
      REQUIRE(result.error == error && result.failed == fail &&
              result.completed == (fail ? fail - 1 : 8));
      REQUIRE(result.effect == (fail ? 0 : 7) && result.published == !fail &&
              bool(result.observation) == !fail);
      if (!fail && i + 1 == count)
        retained = result.observation;
    }
  }
  const auto delta = timed ? elapsed(t, CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  REQUIRE(state() == saved);
  resetFP();
  const int after = pinned();

  auto checkInput = [&](Vec &values, const Vec &old, Case which) {
    const char *name = which == overX ? "X" : "Y";
    if (mode == which) {
      auto modified = old;
      std::copy(c.expected.begin(), c.expected.end(), modified.begin() + 1);
      same(name, values.data(), modified);
    } else {
      same(name, values.data(), old);
    }
  };
  checkInput(c.x, c.oldX, overX);
  checkInput(c.y, c.oldY, overY);
  REQUIRE(c.out.front() == sentinel && c.out.back() == sentinel);
  if (fail || alias)
    REQUIRE(std::all_of(c.out.begin(), c.out.end(), [](float v) { return v == sentinel; }));

  const auto outputHash = timed ? checksum(dst, len) : 0;
  if (!fail) {
    // Clobber after result destruction to test ownership, not just equality.
    same("destination", dst, c.expected);
    std::fill_n(dst, len, sentinel);
    if constexpr (sdk) {
      REQUIRE(observed.valid() && observed.rank() == 3 && observed.extent(0) == b &&
              observed.extent(1) == h && observed.extent(2) == d);
      same("SDK observation", observed.data(), c.expected);
    } else {
      REQUIRE(retained && retained->b == b && retained->h == h &&
              retained->d == d && retained->values.size() == len);
      same("C++ observation", retained->values.data(), c.expected);
    }
  }
  if (alias) {
    std::copy(c.oldX.begin(), c.oldX.end(), c.x.begin());
    std::copy(c.oldY.begin(), c.oldY.end(), c.y.begin());
  }
  if (timed) {
    std::printf("%s,%d,%c,%d,%lld,%lld,%lld,%d,%d,%016llx,PASS\n", label,
                trial, arm, count, delta.raw, delta.mono, delta.cpu, before,
                after, outputHash);
    REQUIRE(std::fflush(stdout) == 0);
  }
}

// Trial zero warms up. Five cyclic relabelings and their reversals follow.
constexpr SV orders[]{"STUVC", "STCUV", "TUSVC", "UVTCS", "VCUST", "CSVTU",
                      "VUCTS", "CVSUT", "SCTVU", "TSUCV", "UTVSC"};

void run(Cell &cell, char arm, Case mode = regular, int count = 1,
         int trial = -1, const char *label = nullptr) {
  switch (arm) {
  case 'S': return batch<'S'>(cell, mode, count, trial, label);
  case 'T': return batch<'T'>(cell, mode, count, trial, label);
  case 'U': return batch<'U'>(cell, mode, count, trial, label);
  case 'V': return batch<'V'>(cell, mode, count, trial, label);
  case 'C': return batch<'C'>(cell, mode, count, trial, label);
  default: std::abort();
  }
}

void controls() {
  Cell empty({2, 0, 3, 5}), emptyOuter({0, 3, 2, 5});
  Cell zero({1, 1, 1, 1}, {-0.F}, {0.F});
  Cell tiny({1, 1, 1, 1}, {0x1p-74F}, {0.F});
  Cell rounded({1, 1, 1, 1}, {1.F}, {-0x1p-24F});
  Cell order({1, 3, 1, 1}, {0x1p12F, 1.F, 1.F}, Vec(3, 0.F));
  Cell contraction({1, 2, 1, 1}, {0x1p-12F, 1.F + 0x1p-23F}, Vec(2, 0.F));
  REQUIRE(tiny.expected[0] == 0x1p-148F && rounded.expected[0] == 1.F &&
          order.expected[0] == 0x1p24F && contraction.expected[0] == 1.F + 0x1p-22F);
  for (Cell *cell : {&empty, &emptyOuter, &zero, &tiny, &rounded, &order, &contraction})
    for (char arm : orders[0])
      run(*cell, arm);
}

void study(const char *name, Shape4 dims, int count, bool timed) {
  Cell c(dims);
  auto verify = [&] {
    for (char arm : orders[0]) {
      run(c, arm);
      for (Case mode : {overX, overY, shortX, shortY, badMap, shortOut, deniedOut})
        run(c, arm, mode);
    }
  };
  verify();
  if (!timed) {
    std::printf("ORACLE,%s,%016llx\n", name, checksum(c.expected.data(), c.expected.size()));
    return;
  }
  for (unsigned i = 0; i < std::size(orders); ++i)
    for (char arm : orders[i])
      run(c, arm, regular, i ? count : count / 8, i, name);
  verify();
}
} // namespace

int main(int argc, char **argv) {
  alarm(50);
  if (argc != 11 || std::strlen(argv[2]) != 32 ||
      (SV(argv[1]) != "check" && SV(argv[1]) != "measure")) {
    std::fputs("usage: compare check|measure TOKEN32 "
               "S_SYMBOL S_PATH T_SYMBOL T_PATH U_SYMBOL U_PATH V_SYMBOL V_PATH\n",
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
  owners(argv + 3);
  mappings();

  const auto startTime = timed ? start(CLOCK_PROCESS_CPUTIME_ID) : Stamp{};
  controls();
  study("small-2x3x4x17", {2, 3, 4, 17}, 32768, timed);
  study("large-2x95x8x67", {2, 95, 8, 67}, 128, timed);
  if (timed)
    controls();
  const auto delta = timed ? elapsed(startTime, CLOCK_PROCESS_CPUTIME_ID) : Stamp{};

  owners(argv + 3);
  mappings();
  std::printf("HOST,%s,%s,%d,%lld,%lld,%lld,%d,%d,PASS\n", argv[1], argv[2],
              int(getpid()), delta.raw, delta.mono, delta.cpu, before, pinned());
  REQUIRE(std::fflush(stdout) == 0 && !std::ferror(stdout));
}
