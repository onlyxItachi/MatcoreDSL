// Linux x86-64 developer comparison. Keep all six arms in one consumer;
// preparation, full-buffer validation and output are outside batch timestamps.
#include "client.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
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

// The same row positions in both studies. Only the first treatment changes.
#ifdef MDSLC_TEMPORAL_SPECIALIZE
constexpr char first = 'U';
#else
constexpr char first = 'N';
#endif
constexpr auto firstEntry = first == 'U' ? advanceU : advanceN;

void owners(char **args) {
  constexpr decltype(&advanceN) entries[]{firstEntry, advanceF, advanceL, advanceR};
  void *addresses[4]{};
  for (int index = 0; index < 4; ++index) {
    auto symbol = args[index * 2], expected = args[index * 2 + 1];
    Dl_info info{};
    auto address = addresses[index] = dlsym(RTLD_DEFAULT, symbol);
    REQUIRE(address == reinterpret_cast<void *>(entries[index]));
    REQUIRE(address && dladdr(address, &info) && info.dli_fname && info.dli_sname);
    REQUIRE(SV(info.dli_sname) == symbol && fs::canonical(info.dli_fname) == expected);
    for (int i = 0; i < index; ++i)
      REQUIRE(addresses[i] != address);
    std::printf("OWNER|%s|%s\n", symbol, expected);
  }
  REQUIRE(std::fflush(stdout) == 0);
}

void mappings(const char *runtime) {
  auto expected = fs::canonical(runtime);
  REQUIRE(dl_iterate_phdr([](dl_phdr_info *info, std::size_t, void *opaque) {
    SV file = info->dlpi_name;
    if (!file.starts_with("linux-vdso")) {
      auto path = fs::canonical(file.empty() ? SV("/proc/self/exe") : file);
      auto &expected = *static_cast<fs::path *>(opaque);
      if (path == expected)
        expected.clear();
      std::printf("MAP|%s\n", path.c_str());
    }
    return 0;
  }, &expected) == 0);
  REQUIRE(expected.empty());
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
  Shape a, b, c, d;
  Shape n() const { return a * b * c * d; }
};

struct Cell {
  Shape4 shape;
  float offset;
  Vec x, original, out, expected;

  Cell(Shape4 dims, Vec values = {}, float bias = -0.5F)
      : shape(dims), offset(bias), x(dims.n() + 4, sentinel),
        out(dims.n() + 2, sentinel) {
    if (values.empty()) {
      std::uint32_t seed = 20261217;
      values.resize(dims.n());
      for (float &v : values) {
        seed = seed * 1664525u + 1013904223u;
        v = float(int(seed >> 8) - 8388608) * 0x1p-23F;
      }
    }
    REQUIRE(values.size() == dims.n());
    // Space for shifted destinations and outer guards.
    std::copy(values.begin(), values.end(), x.begin() + 2);
    original = x;
    expected = values;
    // Independent, step-major binary64 oracle; round to f32 after each op.
    for (int step = 0; step < 4; ++step)
      for (float &v : expected) {
        float square = float(double(v) * v);
        v = float(double(square) + offset);
      }
  }
};

enum Case { regular, inPlace, ahead, behind, shortX, wrongX, shortY, wrongY, deniedY };

template<char arm>
void checkLocation(m::SourceLocation loc, bool read) {
  constexpr bool explicitMaps = arm == 'N' || arm == 'F';
  constexpr auto file = arm == 'N' ? "advanceN.mdsl" : arm == 'F' ? "advanceF.mdsl"
                        : arm == 'L' ? "advanceL.mdsl" : arm == 'U' ? "advanceU.mdsl"
                        : "advanceR.mdsl";
  REQUIRE(loc.file && fs::path(loc.file).filename() == file);
  REQUIRE(loc.line == (explicitMaps ? (read ? 5u : 14u) : (read ? 10u : 12u)));
  REQUIRE(loc.column == (read ? (explicitMaps ? 13u : 15u) : 3u));
}

// Keep each call edge independently visible at link time.
template<char arm>
[[gnu::noinline]] void batch(Cell &cell, Case mode, int count, int trial,
                             const char *label) {
  constexpr bool sdk = arm != 'C' && arm != 'D';
  constexpr Shape publish = arm == 'N' || arm == 'F' ? 10 : 3;
  const bool timed = trial >= 0;
  const bool alias = mode == inPlace || mode == ahead || mode == behind;
  const bool readFault = mode == shortX || mode == wrongX;
  const bool writeFault = mode == shortY || mode == wrongY || mode == deniedY;
  const Shape fail = readFault ? 1 : writeFault ? publish : 0;
  const auto error = mode == wrongX || mode == wrongY ? m::Error::shape_mismatch
                     : mode == deniedY ? m::Error::access_denied
                     : fail ? m::Error::insufficient_capacity : m::Error::ok;
  const auto [a, b, c, d] = cell.shape;
  const Shape n = cell.shape.n();
  REQUIRE(mode == regular || (arm != 'D' && !timed && count == 1 && n > 1 && b != c));
  std::fill(cell.out.begin(), cell.out.end(), sentinel);
  auto *src = cell.x.data() + 2;
  auto *dst = alias ? src + (mode == ahead) - (mode == behind) : cell.out.data() + 1;

  // Wrong X shape competes with short X. Either read fault competes with
  // short Y. A denied Y also has a wrong shape of equal size.
  Grid x{src, {a, b, c, d}, n - readFault};
  Grid y{dst, {a, b, c, d}, n - (readFault || mode == shortY),
         mode == deniedY ? m::Access::read_only : write};
  if (mode == wrongX)
    std::swap(x.extents[1], x.extents[2]);
  if (mode == wrongY || mode == deniedY)
    std::swap(y.extents[1], y.extents[2]);
  m::Observation observed;
  std::shared_ptr<const Snapshot> retained;
  const int before = pinned();
  resetFP();
  if (!timed && arm != 'D') {
    REQUIRE(std::fesetround(FE_UPWARD) == 0 && std::feraiseexcept(FE_DIVBYZERO) == 0);
    _mm_setcsr(_mm_getcsr() | 0x8040u); // FTZ and DAZ
    REQUIRE((_mm_getcsr() & 0x8040u) == 0x8040u &&
            std::fegetround() == FE_UPWARD && std::fetestexcept(FE_DIVBYZERO));
  }
  const auto saved = state();

  // Checked batches include status checks and result destruction on every
  // call, plus retention of the last successful observation. D is leaf only.
  const auto t = timed ? start(CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  for (int i = 0; i < count; ++i) {
    if constexpr (sdk) {
      constexpr auto entry = arm == first ? firstEntry : arm == 'F' ? advanceF
                            : arm == 'L' ? advanceL : advanceR;
      auto result = entry(x, y, a, b, c, d, cell.offset, 4);
      REQUIRE(result.ok() == !fail && result.error() == error &&
              result.failed_frontier() == fail);
      REQUIRE(result.completed_frontier() == (fail ? fail - 1 : publish + 2));
      REQUIRE(result.completed_effect_frontier() == (fail ? 0 : publish + 1));
      REQUIRE(result.publication_count() == !fail && result.observation_count() == !fail);
      if (fail)
        checkLocation<arm>(result.failure_location(), readFault);
      else if (i + 1 == count)
        observed = result.observation(0);
    } else if constexpr (arm == 'C') {
      auto result = checkedFour(x, y, a, b, c, d, cell.offset);
      REQUIRE(result.error == error && result.failed == fail &&
              result.completed == (fail ? fail - 1 : publish + 2));
      REQUIRE(result.effect == (fail ? 0 : publish + 1) && result.published == !fail &&
              bool(result.observation) == !fail);
      if (!fail && i + 1 == count)
        retained = result.observation;
    } else {
      directFour(src, dst, n, cell.offset);
    }
  }
  const auto delta = timed ? elapsed(t, CLOCK_THREAD_CPUTIME_ID) : Stamp{};
  auto restored = state();
  if constexpr (arm == 'D')
    restored.mxcsr &= ~63U; // Unchecked leaf may set arithmetic status flags.
  REQUIRE(restored == saved);
  resetFP();
  const int after = pinned();

  if (alias) {
    auto modified = cell.original;
    std::copy(cell.expected.begin(), cell.expected.end(),
              modified.begin() + (dst - cell.x.data()));
    same("overlap", cell.x.data(), modified);
  } else {
    same("input", cell.x.data(), cell.original);
  }
  REQUIRE(cell.out.front() == sentinel && cell.out.back() == sentinel);
  if (fail || alias)
    REQUIRE(std::all_of(cell.out.begin(), cell.out.end(), [](float v) { return v == sentinel; }));

  const auto outputHash = timed ? checksum(dst, n) : 0;
  if (!fail) {
    same("destination", dst, cell.expected);
    // Verify ownership after result destruction and mutation of the storage.
    std::fill_n(dst, n, sentinel);
    if constexpr (sdk) {
      REQUIRE(observed.valid() && observed.rank() == 4 &&
              observed.extent(0) == a && observed.extent(1) == b &&
              observed.extent(2) == c && observed.extent(3) == d);
      same("SDK observation", observed.data(), cell.expected);
    } else if constexpr (arm == 'C') {
      REQUIRE(retained && retained->a == a && retained->b == b && retained->c == c &&
              retained->d == d && retained->values.size() == n);
      same("C++ observation", retained->values.data(), cell.expected);
    }
  }
  if (alias)
    std::copy(cell.original.begin(), cell.original.end(), cell.x.begin());
  if (timed) {
    std::printf("%s,%d,%c,%d,%lld,%lld,%lld,%d,%d,%016llx,PASS\n", label,
                trial, arm, count, delta.raw, delta.mono, delta.cpu, before,
                after, outputHash);
    REQUIRE(std::fflush(stdout) == 0);
  }
}

// Warm up, then a Williams square and the same rows in reverse row order.
constexpr SV orders[]{"NFLRCD", "NFDLCR", "FLNRDC", "LRFCND", "RCLDFN", "CDRNLF", "DNCFRL",
                      "DNCFRL", "CDRNLF", "RCLDFN", "LRFCND", "FLNRDC", "NFDLCR"};

void run(Cell &cell, char arm, Case mode = regular, int count = 1,
         int trial = -1, const char *label = nullptr) {
  switch (arm) {
  case 'N': return batch<first>(cell, mode, count, trial, label);
  case 'F': return batch<'F'>(cell, mode, count, trial, label);
  case 'L': return batch<'L'>(cell, mode, count, trial, label);
  case 'R': return batch<'R'>(cell, mode, count, trial, label);
  case 'C': return batch<'C'>(cell, mode, count, trial, label);
  case 'D': return batch<'D'>(cell, mode, count, trial, label);
  default: std::abort();
  }
}

// The timed cells cannot detect an R hardwired to four or an L using
// its (or U's) unused caller count. Probe those source bindings outside all batches.
void countSource() {
  float seed = 2.F, output = sentinel;
  Grid x{&seed, {1, 1, 1, 1}, 1, m::Access::read_only};
  Grid y{&output, {1, 1, 1, 1}, 1, write};
  constexpr Shape bad = 1ULL << 63;
  auto fixed = advanceL(x, y, 1, 1, 1, 1, 0.F, bad);
  REQUIRE(fixed && output == 65536.F);
  if constexpr (first == 'U') {
    output = sentinel;
    auto expanded = advanceU(x, y, 1, 1, 1, 1, 0.F, bad);
    REQUIRE(expanded && output == 65536.F);
  }
  auto one = advanceR(x, y, 1, 1, 1, 1, 0.F, 1);
  REQUIRE(one && output == 4.F);
  auto invalid = advanceR(x, y, 1, 1, 1, 1, 0.F, bad);
  REQUIRE(!invalid && invalid.error() == m::Error::extent_overflow &&
          invalid.failed_frontier() == 2 && invalid.completed_frontier() == 1 &&
          !invalid.completed_effect_frontier() && !invalid.publication_count() &&
          !invalid.observation_count() && output == 4.F);
  seed = -0.F;
  auto zero = advanceR(x, y, 1, 1, 1, 1, -0.F, 0);
  REQUIRE(zero && std::bit_cast<unsigned>(output) == 0x80000000U);
}

void controls() {
  countSource();
  Cell empty({2, 0, 3, 5}), emptyOuter({0, 3, 2, 5});
  Cell zero({1, 1, 1, 1}, {-0.F}, -0.F);
  Cell tiny({1, 1, 1, 1}, {0.F}, 0x1p-149F);
  float fused = std::bit_cast<float>(0x3f64feacu);
  Cell contraction({1, 1, 1, 1}, {fused});
  for (int step = 0; step < 4; ++step)
    fused = std::fma(fused, fused, contraction.offset);
  REQUIRE(tiny.expected[0] == 0x1p-149F && std::bit_cast<unsigned>(zero.expected[0]) == 0);
  REQUIRE(std::bit_cast<unsigned>(contraction.expected[0]) == 0xbec79300u &&
          std::bit_cast<unsigned>(fused) == 0xbec79301u);
  for (Cell *cell : {&empty, &emptyOuter, &zero, &tiny, &contraction})
    for (char arm : orders[0])
      run(*cell, arm);
}

void study(const char *name, Shape4 dims, int count, bool timed) {
  Cell c(dims);
  auto verify = [&] {
    for (char arm : orders[0]) {
      run(c, arm);
      if (arm != 'D')
        for (Case mode : {inPlace, ahead, behind, shortX, wrongX, shortY, wrongY, deniedY})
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
  if (argc != 12 || std::strlen(argv[2]) != 32 ||
      (SV(argv[1]) != "check" && SV(argv[1]) != "measure")) {
    std::fputs("usage: compare check|measure TOKEN32 RUNTIME_PATH "
               "FIRST_SYMBOL FIRST_PATH F_SYMBOL F_PATH L_SYMBOL L_PATH R_SYMBOL R_PATH\n",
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
  owners(argv + 4);
  mappings(argv[3]);

  const auto startTime = timed ? start(CLOCK_PROCESS_CPUTIME_ID) : Stamp{};
  controls();
  study("small-2x3x4x17", {2, 3, 4, 17}, 32768, timed);
  study("large-2x95x8x67", {2, 95, 8, 67}, 128, timed);
  if (timed)
    controls();
  const auto delta = timed ? elapsed(startTime, CLOCK_PROCESS_CPUTIME_ID) : Stamp{};

  owners(argv + 4);
  mappings(argv[3]);
  std::printf("HOST,%s,%s,%d,%lld,%lld,%lld,%d,%d,PASS\n", argv[1], argv[2],
              int(getpid()), delta.raw, delta.mono, delta.cpu, before, pinned());
  REQUIRE(std::fflush(stdout) == 0 && !std::ferror(stdout));
}
