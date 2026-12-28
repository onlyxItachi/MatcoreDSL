#include "api.h"

#include <bit>
#include <cstdint>
#include <cstdio>

namespace {
bool same_bits(float a, float b) {
  return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

// Ordinary C++ with a positive divisor. Round both products before subtracting.
float reference(float s, float x, m::Shape count) {
  for (m::Shape i = 0; i < count; ++i) {
    float product = x * s;
    float loss = product * s;
    s = (s + s) - loss;
  }
  return s;
}

bool saved(const m::Observation &snapshot, float expected) {
  return snapshot.valid() && snapshot.rank() == 0 && snapshot.data() &&
         same_bits(snapshot.data()[0], expected);
}

bool check(float seed, float x, m::Shape first, m::Shape extra) {
  const float coarse = reference(seed, x, first);
  const float fine = reference(coarse, x, extra);
  float cell = -x;
  Cell writable{&cell, 1, m::Access::read_write};
  m::Observation checkpoint;
  {
    // The first publication overwrites the input. The second replaces it again.
    auto result = refine_reciprocal({&seed, 1}, {&cell, 1}, first, extra,
                                    writable, writable);
    if (!result || result.publication_count() != 2 ||
        result.observation_count() != 1 || !same_bits(cell, fine))
      return false;
    checkpoint = result.observation(0);
  }
  cell = -99.0f;
  return saved(checkpoint, coarse);
}

bool short_input_at_zero() {
  float seed = 0.5f;
  float cell = -1.5f;
  Cell writable{&cell, 1, m::Access::read_write};
  auto result = refine_reciprocal({&seed, 1}, {&cell, 0}, 0, 0, writable, writable);
  return !result && result.error() == m::Error::insufficient_capacity &&
         result.failed_frontier() == 2 && result.publication_count() == 0 &&
         result.observation_count() == 0 && cell == -1.5f;
}

// The final destination is read-only. An earlier count error must win.
bool failed_tail(m::Shape extra, m::Error expected, m::Shape frontier) {
  float seed = 0.5f;
  float cell = -1.5f;
  auto result = refine_reciprocal({&seed, 1}, {&cell, 1}, 1, extra,
                                  {&cell, 1, m::Access::read_write}, {&cell, 1});
  return !result && result.error() == expected &&
         result.failed_frontier() == frontier &&
         result.completed_effect_frontier() == 5 &&
         result.publication_count() == 1 && result.observation_count() == 1 &&
         cell == 0.625f && saved(result.observation(0), 0.625f);
}
} // namespace

int main() {
  const float payload = std::bit_cast<float>(std::uint32_t{0x7fc01234});
  if (!check(-0.0f, 1.5f, 0, 0) || !check(payload, 1.5f, 0, 0) ||
      !check(0.5f, 1.5f, 0, 2) || !check(0.5f, 1.5f, 1, 3) ||
      !check(0x1.001p0f, 1.0f, 1, 0)) {
    std::puts("FAIL: reciprocal or retained checkpoint");
    return 1;
  }
  if (!short_input_at_zero() ||
      !failed_tail(1ULL << 63, m::Error::extent_overflow, 6) ||
      !failed_tail(1, m::Error::access_denied, 7)) {
    std::puts("FAIL: failure order or surviving checkpoint");
    return 1;
  }
  std::puts("PASS: reciprocal refinement");
}
