#include "api.h"
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <string_view>

static bool same(float x, float y) {
  return std::bit_cast<std::uint32_t>(x) == std::bit_cast<std::uint32_t>(y);
}

// Reference only. Compile with strict FP and contraction disabled.
static float update(float x, Shape n, float rate) {
  for (Shape i = 0; i < n; ++i) {
    const float delta = x * rate;
    x = x + delta;
  }
  return x;
}

constexpr Shape too_many = Shape{1} << 63;

static bool check(Shape n1, float r1, Shape n2, float r2, Shape k = 3,
                  bool in_place = false, bool writable = true) {
  constexpr Shape outer = 2 * 3, inner = 2 * 4;
  constexpr float guard = -777.0f;
  std::array<float, outer * 3 * inner> input, saved;
  std::array<float, outer * inner> result;
  saved.fill(guard);
  result.fill(guard);
  for (int i = 0; i < int(input.size()); ++i)
    input[i] = float(i - 71) / 13.0f;
  input[0] = 0x1p24f;
  input[inner] = 1.0f;
  input[2 * inner] = -0x1p24f;
  input[1] = -0.0f;
  input[2] = 0x1.000002p0f;
  const auto original = input;
  auto &first = in_place ? input : saved;
  Signal signal{input.data(), {2, 3, k, 2, 4}, input.size()};
  Signal checkpoint{first.data(), {2, 3, k, 2, 4}, first.size(), m::Access::read_write};
  Totals totals{result.data(), {2, 3, 2, 4}, result.size(),
                writable ? m::Access::read_write : m::Access::read_only};
  auto s = exposure(signal, checkpoint, totals, 2, 3, k, 2, 4, n1, r1, n2, r2);
  auto fail = [&](int line) {
    const auto loc = s.failure_location();
    std::fprintf(stderr, "main.cpp:%d counts=%llu,%llu k=%llu: %s at %u:%u; "
                 "failed=%llu completed=%llu effect=%llu writes=%llu observations=%llu\n",
                 line, n1, n2, k, s.message(), loc.line, loc.column, s.failed_frontier(),
                 s.completed_frontier(), s.completed_effect_frontier(),
                 s.publication_count(), s.observation_count());
    return false;
  };
  const bool overflow = n2 >= too_many;
  const bool success = !overflow && writable;
  if (s.ok() != success || s.observation_count() != 1 ||
      s.publication_count() != (success ? 2 : 1)) return fail(__LINE__);
  if (success) {
    if (s.failed_frontier() != 0 || s.completed_frontier() != 8) return fail(__LINE__);
  } else {
    auto loc = s.failure_location();
    if (s.error() != (overflow ? m::Error::extent_overflow : m::Error::access_denied) ||
        s.failed_frontier() != (overflow ? 5 : 7) ||
        s.completed_frontier() != (overflow ? 4 : 6) ||
        s.completed_effect_frontier() != 4 || !loc.file ||
        !std::string_view(loc.file).ends_with("exposure.mdsl") ||
        loc.line != (overflow ? 16 : 18) || !loc.column) return fail(__LINE__);
  }
  auto snap = s.observation(0);
  if (!snap.valid() || snap.rank() != 5 || (k && !snap.data())) return fail(__LINE__);
  for (Shape axis = 0; axis < 5; ++axis)
    if (snap.extent(axis) != signal.extents[axis]) return fail(__LINE__);

  for (Shape p = 0; p < outer; ++p) {
    for (Shape lane = 0; lane < inner; ++lane) {
      float sum = 0.0f;
      for (Shape t = 0; t < k; ++t) {
        const Shape i = (p * k + t) * inner + lane;
        const float expected = update(original[i], n1, r1);
        if (!same(first[i], expected)) return fail(__LINE__);
        if (success) first[i] = guard;  // An observation owns its data.
        if (!same(snap.data()[i], expected)) return fail(__LINE__);
        if (!overflow) sum += update(expected, n2, r2);
      }
      if (!same(result[p * inner + lane], success ? sum : guard)) return fail(__LINE__);
    }
  }
  return true;
}

int main() {
  if (!check(0, 0.1f, 0, -0.3f) ||
      !check(1, -0x1.fffffep-1f, 1, 0.2f) ||
      !check(3, 0.1f, 5, -0.3f, 3, true) ||
      !check(1, 0.2f, 2, -0.1f, 0) ||
      !check(2, 0.1f, too_many, -0.3f) ||
      !check(2, 0.1f, too_many, -0.3f, 0) ||
      !check(2, 0.1f, 1, -0.3f, 3, false, false)) {
    std::puts("FAIL: exposure");
    return 1;
  }
  std::puts("PASS: exposure");
}
