#include "contract_stream_user.h"
#include "strict_oracle.h"
#include <algorithm>

using E = m::Error;
struct Layout {
  Shape k = 7, rows = 5, batches = 3, channels = 11;
};
enum class Probe { normal, projection, shift, filter };
enum class Fault { none, bands, from, to, inputs, outputs };

// Each output is a scalar dot, not a streamed update. Freeze the complete
// previous field at every time step, not just the current row or channel.
static float dot(Shape n, auto term) {
  float sum = 0.F;
  for (Shape k = 0; k < n; ++k) sum = plus(sum, term(k));
  return sum;
}

static F project(Layout d, const F &weights, const F &signals) {
  F result;
  for (Shape r = 0; r < d.rows; ++r)
    for (Shape b = 0; b < d.batches; ++b)
      for (Shape c = 0; c < d.channels; ++c)
        result.push_back(dot(d.k, [&](Shape k) {
          return times(weights[k * d.rows + r], signals[(b * d.k + k) * d.channels + c]);
        }));
  return result;
}

static F evolve(F x, Layout d, const F &matrix, Shape steps, bool channels) {
  if (x.empty()) return x;
  auto at = [&](Shape r, Shape b, Shape c) { return (r * d.batches + b) * d.channels + c; };
  for (Shape t = 0; t < steps; ++t) {
    const F prev = x;
    for (Shape r = 0; r < d.rows; ++r)
      for (Shape b = 0; b < d.batches; ++b)
        for (Shape c = 0; c < d.channels; ++c)
          x[at(r, b, c)] = dot(channels ? d.channels : d.rows, [&](Shape k) {
            if (channels) return times(prev[at(r, b, k)], matrix[k * d.channels + c]);
            return times(matrix[r * d.rows + k], prev[at(k, b, c)]);
          });
  }
  return x;
}

static void compare(const float *data, const F &expected) {
  need(data || expected.empty(), "missing station data");
  for (Shape i = 0; i < expected.size(); ++i)
    need(std::bit_cast<unsigned>(data[i]) == std::bit_cast<unsigned>(expected[i]),
         "wrong projection, recurrence, observation or guard bits");
}

static void run(Layout d, Shape shifts, Shape passes, unsigned failure = 0, E error = E::ok,
                Fault fault = Fault::none, Probe probe = Probe::normal) {
  const auto [k, r, b, c] = d;
  const Shape size = r * b * c;
  F weights(k * r), signals(b * k * c), ring(r * r), response(c * c);
  if (probe == Probe::normal) {
    for (Shape i = 0; i < weights.size(); ++i) weights[i] = (int(i % 13) - 5) / 9.F;
    for (Shape i = 0; i < signals.size(); ++i) signals[i] = (int(i % 37) - 20) / 17.F;
    for (Shape i = 0; i < response.size(); ++i) response[i] = (int(i % 19) - 11) / 23.F;
    for (Shape i = 0; i < r; ++i) {
      ring[i * r + i] = .75F;
      ring[((i + 1) % r) * r + i] += .25F;
    }
  } else {
    // Place the same cancellation, no-FMA and subnormal dots at each
    // of the three sites in turn. The other operations are identities.
    need(k == r && r == c && c >= 3 && b == 1, "bad probe shape");
    const bool right = probe == Probe::filter;
    if (probe != Probe::projection)
      for (Shape i = 0; i < k; ++i) weights[i * r + i] = 1.F;
    F &map = right ? response : probe == Probe::shift ? ring : weights;
    map[0] = map[1] = map[c] = 1.F;
    map[probe == Probe::shift ? 2 : 2 * c] = 1.F;
    map[c + 1] = 0x1.000002p0F;
    // 2^25 - 2^25 + 1;  -1 + (1 + 2^-23)(1 - 2^-23);  denorm_min.
    signals[0] = 0x1p25F;
    signals[right ? 1 : c] = -0x1p25F;
    signals[right ? 2 : 2 * c] = 1.F;
    signals[right ? c : 1] = -1.F;
    signals[c + 1] = 0x1.fffffcp-1F;
    signals[right ? 2 * c : 2] = std::numeric_limits<float>::denorm_min();
  }

  // The checkpoint overwrites the frozen ring and, when large enough,
  // the first coefficient of a LATE response. Output starts one float later.
  const Shape base = 1 + std::max(size, r * r) - (size > r * r && c);
  F cells(base + c * c + 2, -73.F);
  std::copy(ring.begin(), ring.end(), cells.begin() + 1);
  std::copy(response.begin(), response.end(), cells.begin() + base);
  F expected = cells;
  const F originalWeights = weights, originalSignals = signals;
  const Shape bands = k - (fault == Fault::bands);
  const Shape from = r - (fault == Fault::from), to = r - (fault == Fault::to);
  const Shape inputs = c - (fault == Fault::inputs), outputs = c - (fault == Fault::outputs);
  Matrix basis{weights.data(), {k, r}, weights.size()};
  Bank samples{signals.data(), {b, bands, c}, signals.size()};
  Matrix transfer{cells.data() + 1, {to, from}, ring.size()};
  Matrix calibration{cells.data() + base, {inputs, outputs}, response.size()};
  Bank checkpoint{cells.data() + 1, {r, b, c}, size, m::Access::read_write};
  Bank output{cells.data() + 2, {r, b, c}, size, m::Access::read_write};
  if (failure == 2) samples.capacity_elements = 0;
  if (failure == 5) checkpoint.access = m::Access::read_only;
  if (failure == 8) calibration.capacity_elements = 0;
  if (failure) output.access = m::Access::read_only; // Also compete with earlier failures.

  const unsigned kept = !failure ? 2 : failure > 6 ? 1 : 0;
  m::Observation held[2];
  {
    auto result = checked([&] {
      return pipeline(basis, samples, transfer, checkpoint, calibration, output,
                      k, r, b, bands, c, from, to, inputs, outputs, shifts, passes);
    });
    if (failure) {
      // One checked event per producer line, beginning at line 20.
      failed(result, failure, error, kept ? 6 : 0, kept, 19 + failure);
    } else {
      done(result, 12, 2);
      need(result.completed_effect_frontier() == 11, "wrong final station effect");
    }
    for (unsigned i = 0; i < kept; ++i) held[i] = result.observation(i);
  }

  F field, filtered;
  if (kept) {
    field = project(d, originalWeights, originalSignals);
    std::copy(field.begin(), field.end(), expected.begin() + 1);
    if (!k)
      for (float v : field) need(same(v, 0.F), "non-positive-zero seed");
  }
  if (kept == 2) {
    const F shifted = evolve(field, d, ring, shifts, false);
    const auto start = expected.begin() + base;
    filtered = evolve(shifted, d, F(start, start + c * c), passes, true);
    std::copy(filtered.begin(), filtered.end(), expected.begin() + 2);
    if (probe != Probe::normal)
      need(filtered[0] == 1.F && same(filtered[c + 1], 0.F) &&
           filtered[probe == Probe::filter ? 2 * c : 2] == std::numeric_limits<float>::denorm_min(),
           "invalid strict dot probes");
  }
  compare(weights.data(), originalWeights);
  compare(signals.data(), originalSignals);
  compare(cells.data(), expected);
  std::fill(cells.begin(), cells.end(), 37.F);
  for (unsigned i = 0; i < kept; ++i) {
    const auto &o = held[i];
    need(o.valid() && o.rank() == 3 && o.extent(0) == r &&
         o.extent(1) == b && o.extent(2) == c, "wrong observed station geometry");
    compare(o.data(), i ? filtered : field);
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference needs RNE");
  need(plus(plus(1.F, -0x1p25F), 0x1p25F) == 0.F &&
       std::fma(0x1.000002p0F, 0x1.fffffcp-1F, -1.F) == -0x1p-46F, "invalid controls");
  for (Probe p : {Probe::projection, Probe::shift, Probe::filter})
    run({9, 9, 1, 9}, p == Probe::shift, p == Probe::filter, 0, E::ok, Fault::none, p);
  for (Shape n : {0, 1, 2, 3, 6}) {
    run({}, n, n);
    run({13, 7, 2, 17}, n, 6 - n);
    run({1, 1, 3, 1}, n, n);
  }
  for (Shape c : {3, 4, 5, 8, 9, 32, 33, 35}) run({9, 3, 2, c}, 2, 3);
  run({.k = 0}, 0, 0);
  run({.k = 0}, 3, 2);
  constexpr Shape high = 1ULL << 63;
  run({.rows = 0}, high - 1, high - 1);
  run({.batches = 0}, high - 1, high - 1);
  run({.channels = 0}, high - 1, high - 1);
  run({}, high, high, 2, E::insufficient_capacity);
  run({}, 2, high, 8, E::insufficient_capacity);
  for (Layout d : {Layout{}, Layout{.batches = 0}}) {
    run(d, high, high, 3, E::shape_mismatch, Fault::bands);
    run(d, high, high, 5, E::access_denied);
    run(d, high, high, 7, E::extent_overflow);
    run(d, 2, high, 9, E::extent_overflow);
    run(d, 2, 3, 10, E::access_denied);
    // Invalid axes outrank an invalid count even with no elements or trips.
    for (Shape count : {Shape{0}, Shape{1}, high}) {
      for (auto fault : {Fault::from, Fault::to})
        run(d, count, high, 7, E::shape_mismatch, fault);
      for (auto fault : {Fault::inputs, Fault::outputs})
        run(d, 3, count, 9, E::shape_mismatch, fault);
    }
  }
  std::puts("contract stream oracle passed");
}
