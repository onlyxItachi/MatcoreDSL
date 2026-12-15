#include "api.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <string_view>

#pragma STDC FENV_ACCESS ON

namespace {
// Two channels, six pixels. These tables specify the answers without
// repeating either region's arithmetic in the hostile caller environment.
using Pixels = std::array<float, 12>;
constexpr float tiny = std::bit_cast<float>(1u);
constexpr float twice_tiny = std::bit_cast<float>(2u);
constexpr float high = std::numeric_limits<float>::max();
constexpr float inf = std::numeric_limits<float>::infinity();
constexpr float snan = std::bit_cast<float>(0x7f812345u);
constexpr float qnan = std::bit_cast<float>(0xffc76543u);
constexpr Pixels interleaved{tiny, 1, -0.F, -4, 0, 6, 2, 0.5F, -1, -tiny, high, 3};
constexpr Pixels planar{tiny, -0.F, 0, 2, -1, high, 1, -4, 6, 0.5F, -tiny, 3};
// Multiplication by four overflows high before division by two.
constexpr Pixels scores{twice_tiny, -0.F, 0, 4, -2, inf, 2, -8, 12, 1, -twice_tiny, 6};
constexpr Pixels kept{tiny, -0.F, -0.F, snan, qnan, high, 1, -4, 29, 30, 31, 3};

bool snapshot(const m::Observation &o, Shape channels, const Pixels &expected) {
  return o.valid() && o.rank() == 3 && o.extent(0) == channels &&
         o.extent(1) == 2 && o.extent(2) == 3 &&
         (!channels || (o.data() && !std::memcmp(o.data(), expected.data(), 12 * sizeof(float))));
}

bool failed(const m::Result &result, m::Error code, Shape frontier,
            std::string_view file, unsigned line) {
  const auto where = result.failure_location();
  if (result || result.error() != code || result.failed_frontier() != frontier ||
      result.completed_frontier() != frontier - 1 || !where.file || !where.column ||
      where.line != line) return false;
  const std::string_view path(where.file);
  return path.substr(path.find_last_of('/') + 1) == file;
}

enum class Trial { normal, shortPlanar, wrongFallback, shortOutput };

bool run(Trial trial, Shape channels, unsigned caller_mxcsr) {
  const auto fp_intact = [&] {
    return _mm_getcsr() == caller_mxcsr && std::fegetround() == FE_DOWNWARD &&
           std::fetestexcept(FE_ALL_EXCEPT) == FE_DIVBYZERO;
  };
  // Every publication begins one float further into the same allocation.
  std::array<float, 15> storage{};
  std::copy(interleaved.begin(), interleaved.end(), storage.begin());
  auto expected = storage;
  const auto matches = [&] {
    return !std::memcmp(storage.data(), expected.data(), storage.size() * sizeof(float));
  };
  const Shape count = channels * 6;
  const auto at = [&](Shape i) { return count ? storage.data() + i : nullptr; };
  constexpr auto rw = m::Access::read_write;
  Image input{at(0), {2, 3, channels}, count};
  Image planes{at(1), {channels, 2, 3}, count, rw};
  if (trial == Trial::shortPlanar) {
    planes.capacity_elements = count - 1;
    auto bad = orient(input, planes, 2, 3, channels);
    return fp_intact() && failed(bad, m::Error::insufficient_capacity, 4, "orient.mdsl", 8) &&
           !bad.publication_count() && !bad.observation_count() &&
           !bad.completed_effect_frontier() && matches();
  }
  auto before = step(input, planes);
  std::copy_n(planar.begin(), count, expected.begin() + 1);
  if (!fp_intact() || !snapshot(before, channels, planar) || !matches()) return false;

  Pixels threshold{0, -1, 0, snan, -2, high, 1, -9, 12, 2, -tiny, 3};
  Pixels fallback{21, 22, -0.F, snan, qnan, 26, 27, 28, 29, 30, 31, 32};
  const bool wrong = trial == Trial::wrongFallback;
  const bool short_output = trial == Trial::shortOutput;
  const Shape h = wrong ? 3 : 2, w = wrong ? 2 : 3;
  auto result = choose(planes,
                       {count ? threshold.data() : nullptr, {channels, 2, 3}, count},
                       {count ? fallback.data() : nullptr, {channels, h, w}, count},
                       {at(2), {channels, 2, 3}, count, rw},
                       {at(3), {channels, 2, 3}, short_output ? count - 1 : count, rw},
                       channels, 2, 3, h, w, 4.F, 2.F);
  if (!fp_intact()) return false;
  // A malformed arm must fail even on the empty domain. Both failures
  // follow the publication and owning observation of the calibrated score.
  std::copy_n(scores.begin(), count, expected.begin() + 2);
  if (wrong) {
    if (!failed(result, m::Error::shape_mismatch, 8, "choose.mdsl", 15)) return false;
  } else if (short_output) {
    if (!failed(result, m::Error::insufficient_capacity, 9, "choose.mdsl", 17)) return false;
  } else {
    if (!result || result.completed_frontier() != 11) return false;
    std::copy_n(kept.begin(), count, expected.begin() + 3);
  }
  const Shape effects = result ? 2 : 1;
  if (!matches() || result.publication_count() != effects ||
      result.observation_count() != effects ||
      result.completed_effect_frontier() != (result ? 10 : 7)) return false;
  storage.fill(42.F);
  return snapshot(before, channels, planar) && snapshot(result.observation(0), channels, scores) &&
         (!result || snapshot(result.observation(1), channels, kept));
}
} // namespace

int main() {
  std::fenv_t saved;
  if (std::fegetenv(&saved) || std::fesetenv(FE_DFL_ENV) ||
      std::fesetround(FE_DOWNWARD) || std::feraiseexcept(FE_DIVBYZERO)) return 1;
  // Request FTZ and, where supported by the processor, DAZ. Never set a
  // reserved MXCSR bit: FXSAVE reports the writable mask at byte 28.
  alignas(16) unsigned char state[512];
  _fxsave(state);
  unsigned mask;
  std::memcpy(&mask, state + 28, sizeof(mask));
  const auto caller_mxcsr = _mm_getcsr() | 0x8000u | (mask & 0x40u);
  _mm_setcsr(caller_mxcsr);
  const bool ok = run(Trial::normal, 2, caller_mxcsr) &&
                  run(Trial::shortPlanar, 2, caller_mxcsr) &&
                  run(Trial::wrongFallback, 2, caller_mxcsr) &&
                  run(Trial::shortOutput, 2, caller_mxcsr) &&
                  run(Trial::normal, 0, caller_mxcsr) &&
                  run(Trial::wrongFallback, 0, caller_mxcsr);
  if (std::fesetenv(&saved) || !ok) return 2;
  std::puts("PASS");
}
