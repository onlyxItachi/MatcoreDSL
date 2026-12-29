#include "power.h"

#include <array>
#include <cstdio>

namespace {
using Square = std::array<float, 9>;

// A = I + N, N^3 = 0. The binomial formula is an exact oracle for
// these small integers, independent of the compiler's product loops.
Square expected(unsigned power) {
  const float t = static_cast<float>(power);
  return {1, t, t * (t - 1) / 2, 0, 1, t, 0, 0, 1};
}

bool matches(const m::Observation &o, const Square &values) {
  if (!o.valid() || o.rank() != 2 || o.rows() != 3 || o.columns() != 3 || !o.data()) return false;
  for (unsigned i = 0; i < values.size(); ++i)
    if (o.data()[i] != values[i]) return false;
  return true;
}

bool run(unsigned first, unsigned extra) {
  auto a = expected(1);
  Matrix alias{a.data(), {3, 3}, 9, m::Access::read_write};
  m::Observation saved;
  {
    auto r = advance_power(alias, 3, first, extra, alias);
    if (!r || r.completed_frontier() != 7 || r.observation_count() != 1 ||
        r.publication_count() != 2 || a != expected(1 + first + extra)) return false;
    saved = r.observation(0);
  }
  a.fill(-1);
  return matches(saved, expected(1 + first));
}

bool reject(m::Shape extra, m::Error error, m::Shape site) {
  auto a = expected(1);
  auto r = advance_power({a.data(), {3, 3}, 9, m::Access::read_write}, 3, 2, extra,
                         {a.data(), {3, 3}, 9});
  return !r && r.error() == error && r.failed_frontier() == site &&
         r.completed_effect_frontier() == 4 && r.publication_count() == 1 &&
         r.observation_count() == 1 && a == expected(3) && matches(r.observation(0), a);
}
} // namespace

int main() {
  for (unsigned first = 0; first < 5; ++first)
    for (unsigned extra = 0; extra < 5; ++extra)
      if (!run(first, extra)) return 1;
  if (!reject(1ULL << 63, m::Error::extent_overflow, 5) ||
      !reject(2, m::Error::access_denied, 6)) return 2;
  std::puts("PASS: matrix powers");
}
