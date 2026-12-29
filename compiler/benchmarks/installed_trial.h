#pragma once
// Linux x86-64, included by the installed-SDK benchmark consumers only.
// Check actual ELF ownership and CPU placement outside the timed interval.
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
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>
#include <immintrin.h>

#pragma STDC FENV_ACCESS ON

namespace {
namespace fs = std::filesystem;
using Ns = long long;
using SV = std::string_view;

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

template<class Arm> void owners(char **args, const Arm (&sdkArms)[4]) {
  void *addresses[4]{};
  for (int index = 0; index < 4; ++index) {
    auto symbol = args[index * 2], expected = args[index * 2 + 1];
    Dl_info info{};
    auto address = addresses[index] = dlsym(RTLD_DEFAULT, symbol);
    REQUIRE(address == reinterpret_cast<void *>(sdkArms[index].entry));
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

void same(const char *what, const float *got, const std::vector<float> &expected) {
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
} // namespace
