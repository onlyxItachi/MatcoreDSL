#include "api.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

using m::Shape;
using Buffer = std::vector<float>;

static void check(bool pass, const char *what) {
  if (!pass) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    std::exit(1);
  }
}

static void equal_bits(const float *actual, const Buffer &expected, const char *what) {
  if (expected.empty()) return;
  check(actual && std::memcmp(actual, expected.data(), expected.size() * sizeof(float)) == 0,
        what);
}

template<unsigned R>
static void snapshot(const m::Observation &o, const Shape (&dims)[R], const Buffer &want) {
  check(o.valid() && o.rank() == R, "observation rank");
  for (unsigned i = 0; i < R; ++i) check(o.extent(i) == dims[i], "observation axis");
  equal_bits(o.data(), want, R == 6 ? "pair snapshot" : "pooled snapshot");
}

static void run(const char *name, Shape rooms, Shape frames, Shape mics, Shape bands,
                bool overlap = false, m::Error expected = m::Error::ok) {
  std::fprintf(stderr, "acoustic_gram: %s\n", name);
  const Shape channels = rooms * mics * bands;
  const Shape count = channels * frames;
  Buffer input(count + 2, -12345.f);
  float *x = input.data() + 1;
  for (Shape i = 0; i < count; ++i)
    x[i] = (int((i * 73 + i / 7) % 101) - 48) / 13.f;

  // Flatten a channel as (room, mic, band), leaving frame as a strided sample.
  auto sample = [&](Shape c, Shape t) -> float & {
    const Shape stride = mics * bands;
    return x[(c / stride * frames + t) * stride + c % stride];
  };
  if (rooms && frames >= 4 && mics == 4 && bands >= 5) {
    // Probe against channel 0: cancellation in time and across microphones.
    const float terms[] = {0x1p25f, 1.f, -0x1p25f, 2.f};
    for (Shape t = 0; t < frames; ++t) {
      sample(0, t) = 1.f;
      sample(1, t) = t < 4 ? terms[t] : 0.f;
      for (Shape j = 0; j < 4; ++j)
        sample(j * bands + 2, t) = t == 0 ? terms[j] : 0.f;
      // Pair (3,4) gives +0 with separate rounds, -2^-46 if fused.
      sample(3, t) = t == 0 ? 1.f : t == 1 ? 1.f + 0x1p-23f : 0.f;
      sample(4, t) = t == 0 ? -1.f : t == 1 ? 1.f - 0x1p-23f : 0.f;
    }
  }
  const Buffer original = input;
  Buffer gram(channels * channels), scores(channels * rooms * bands);
  for (Shape left = 0; left < channels; ++left)
    for (Shape right = 0; right < channels; ++right) {
      float dot = 0.f;
      for (Shape t = 0; t < frames; ++t) {
        const float product = sample(left, t) * sample(right, t);
        dot += product;
      }
      gram[left * channels + right] = dot;
      const Shape room = right / (mics * bands);
      scores[(left * rooms + room) * bands + right % bands] += dot;
    }

  const bool success = expected == m::Error::ok;
  const Shape second = overlap ? gram.size() - scores.size() / 2 : gram.size() + 3;
  Buffer arena(second + scores.size() + 2, -9876.f);
  Buffer want = arena;
  std::copy(gram.begin(), gram.end(), want.begin() + 1);
  if (success) std::copy(scores.begin(), scores.end(), want.begin() + 1 + second);

  const auto rw = m::Access::read_write;
  Samples source{x, {rooms, frames, mics, bands}, count};
  Pairs pairs{arena.data() + 1, {rooms, mics, bands, rooms, mics, bands}, gram.size(), rw};
  Pooled pooled{arena.data() + 1 + second, {rooms, mics, bands, rooms, bands},
                scores.size(), rw};
  if (expected == m::Error::insufficient_capacity) --pooled.capacity_elements;
  if (expected == m::Error::shape_mismatch) std::swap(pooled.extents[0], pooled.extents[1]);
  if (expected == m::Error::access_denied) pooled.access = m::Access::read_only;

  m::Observation first, last;
  {
    auto result = acoustic_gram(source, pairs, pooled, rooms, frames, mics, bands);
    const auto where = result.failure_location();
    if (!result)
      std::fprintf(stderr, "  %s at %s:%u:%u (site %llu)\n", result.message(),
                   where.file ? where.file : "?", where.line, where.column,
                   result.failed_frontier());
    check(result.ok() == success && result.error() == expected, "status");
    check(result.publication_count() == (success ? 2u : 1u) &&
          result.observation_count() == (success ? 2u : 1u), "effect prefix");
    if (!success) {
      check(result.failed_frontier() == 6 && result.completed_frontier() == 5,
            "late publication frontier");
      check(where.file && std::string_view(where.file).ends_with("gram.mdsl") &&
            where.line == 12 && where.column != 0, "late publication location");
    }
    first = result.observation(0);
    if (success) last = result.observation(1);
  }
  equal_bits(input.data(), original, "input and guards");
  equal_bits(arena.data(), want, "publications and guards");
  std::fill(arena.begin(), arena.end(), 42.f);
  snapshot(first, pairs.extents, gram);
  if (success) snapshot(last, pooled.extents, scores);
}

int main() {
  run("fractional", 2, 11, 3, 9);
  run("overlap, cancellation and FMA", 2, 17, 4, 8, true);
  run("zero time, nonempty outputs", 2, 0, 3, 8);
  run("empty band", 1, 13, 2, 0);
  run("short overlapping output", 2, 9, 3, 8, true, m::Error::insufficient_capacity);
  run("equal count, wrong axes", 2, 7, 3, 9, false, m::Error::shape_mismatch);
  run("read-only empty output", 1, 5, 0, 8, false, m::Error::access_denied);
  std::puts("acoustic_gram: 7 cases passed");
}
