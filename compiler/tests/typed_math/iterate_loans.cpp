// The harness supplies the same declaration and independent strict_oracle.h
// for the executable and the separately linked ordinary C++ consumer.
#include <algorithm>

static F reference(F input, Shape count, float rate) {
  for (float &state : input) {
    for (Shape i = 0; i < count; ++i) {
      volatile float next = state - times(state, rate);
      state = next;
    }
  }
  return input;
}

static void compare(const float *actual, const F &expected) {
  need(actual || expected.empty(), "missing iteration data");
  for (Shape i = 0; i < expected.size(); ++i)
    need(std::bit_cast<unsigned>(actual[i]) == std::bit_cast<unsigned>(expected[i]),
         "wrong seed version, rounded state or zero-trip bits");
}

static void run(Shape width, Shape n, Shape k, Shape h, unsigned fault = 0,
                float rate = 0.125F) {
  // [guard, Seed..., extra, guard]. Frame replaces Prior exactly and
  // changes all but the first element of Late. History then replaces Late.
  const Shape size = 2 * width;
  F cells(size + 3, -97.F);
  for (Shape i = 1; i <= size + 1; ++i) cells[i] = float(int(7 * i) - 13) / 3.F;
  if (width) {
    cells[1] = 0x1.000002p0F;
    cells[2] = -0.F;
    cells[3] = std::numeric_limits<float>::denorm_min();
  }
  if (width >= 3 && !n && !k && !h) {
    cells[4] = std::bit_cast<float>(0x7fa12345U);
    cells[5] = std::bit_cast<float>(0xffc32109U);
  }
  F expected = cells;
  Grid seed{size ? cells.data()+1 : nullptr, {1, 2, width}, size};
  Grid prior{size ? cells.data()+2 : nullptr, {1, 2, width}, size};
  auto frame = prior, late = seed, history = seed, current = prior, replay = seed;
  frame.access = history.access = current.access = replay.access = m::Access::read_write;

  constexpr Shape high = 1ULL << 63;
  if (fault == 1) seed.capacity_elements = 0;
  if (fault == 2) prior.data = nullptr;
  if (fault == 3) n = high;
  if (fault == 4) frame.access = m::Access::read_only;
  if (fault == 6) {
    std::swap(late.extents[0], late.extents[1]);
    late.capacity_elements = 0; // requested shape precedes capacity
  }
  if (fault == 7) k = high;
  if (fault && fault <= 8) h = ~0ULL; // must not preempt earlier faults
  if (fault == 9) std::swap(history.extents[0], history.extents[1]);
  if (fault == 11) current.capacity_elements = 0;
  if (fault) replay.access = m::Access::read_only;

  const unsigned kept = !fault ? 4 : fault <= 4 ? 0 : fault <= 9 ? 1 : fault == 11 ? 2 : 3;
  constexpr unsigned effects[] = {0, 5, 10, 12, 14};
  m::Observation held[4];
  {
    auto result = checked([&] {
      return pipeline(seed, prior, frame, late, history, current, replay, rate, width, n, k, h);
    });
    if (fault) {
      using E = m::Error;
      const auto error = fault == 1 || fault == 11 ? E::insufficient_capacity :
                         fault == 2 ? E::invalid_view :
                         fault == 4 || fault == 13 ? E::access_denied :
                         fault == 6 || fault == 9 ? E::shape_mismatch : E::extent_overflow;
      failed(result, fault, error, effects[kept], kept, seedLine + fault - 1);
    } else {
      done(result, 15, 4);
      need(result.completed_effect_frontier() == effects[4], "wrong final effect");
    }
    for (unsigned i = 0; i < kept; ++i) held[i] = result.observation(i);
  }

  F snapshots[4];
  auto publish = [&](unsigned index, unsigned offset, const F &values) {
    snapshots[index] = values;
    std::copy(values.begin(), values.end(), expected.begin() + offset);
  };
  if (kept) {
    const F old(expected.begin()+2, expected.begin()+2+size);
    publish(0, 2, reference(F(expected.begin()+1, expected.begin()+1+size), n, rate));
    const F fresh(expected.begin()+1, expected.begin()+1+size);
    if (kept >= 2) publish(1, 1, reference(old, h, rate));
    if (kept >= 3) publish(2, 2, reference(fresh, k, rate));
    if (kept == 4) publish(3, 1, snapshots[0]);
  }
  compare(cells.data(), expected);
  std::fill(cells.begin(), cells.end(), 77.F);
  for (unsigned i = 0; i < kept; ++i) {
    const auto &o = held[i];
    need(o.valid() && o.rank() == 3 && o.extent(0) == 1 && o.extent(1) == 2 &&
         o.extent(2) == width, "wrong retained iteration shape");
    compare(o.data(), snapshots[i]);
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference RNE");
  run(5, 0, 0, 0);
  run(1, 0, 3, 1);
  run(5, 2, 0, 4);
  run(7, 3, 11, 2);
  run(3, 1, 1, 1, 0, 0x1.fffffep-1F); // first update distinguishes fused mul-sub
  constexpr Shape maximum = (1ULL << 63) - 1;
  run(0, maximum, maximum, maximum);
  for (unsigned fault : {1, 2, 3, 4, 6, 7, 8, 9, 11, 13}) run(5, 0, 0, 0, fault);
  for (unsigned fault : {3, 4, 6, 7, 8, 9, 11, 13}) run(5, 2, 3, 4, fault);
  for (unsigned fault : {0, 3, 4, 6, 7, 8, 9, 13}) run(0, 0, 0, 0, fault);
  std::puts("iteration seed epochs passed");
}
