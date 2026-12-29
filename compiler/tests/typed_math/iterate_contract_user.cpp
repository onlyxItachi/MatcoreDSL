#include "iterate_contract_user.h"
#include "strict_oracle.h"
#include <algorithm>
#include <array>

using E = m::Error;
struct Layout {
  Shape h = 3, groups = 4, w = 5;
  Shape yr = 3, yc = 3, xr = 5, xc = 5;
  Shape rh = 3, rw = 5, ar = 3, ac = 3;
};
struct Counts {
  Shape dy, dx, bx, by, trial;
};

// Distinct row-stochastic chains. One biased ring, one dense mixer.
constexpr std::array<float, 25> horizontal{
    .75F, .25F, 0, 0, 0,
    0, .75F, .25F, 0, 0,
    0, 0, .75F, .25F, 0,
    0, 0, 0, .75F, .25F,
    .25F, 0, 0, 0, .75F};
constexpr std::array<float, 9> vertical{
    .5F, .125F, .375F,
    .5F, 0x1.000002p-2F, 0x1.fffffcp-3F,
    .5F, .25F, .25F};

enum class Axis { row, column };
enum class Direction { forward, backward };

// Time-major oracle. Freeze *every* cell before computing the next grid.
static F evolve(F state, Layout d, Shape count, Axis axis, Direction direction) {
  if (state.empty()) return state;
  const bool rows = axis == Axis::row;
  const float *p = rows ? vertical.data() : horizontal.data();
  const Shape n = rows ? d.h : d.w;
  auto index = [&](Shape i, Shape g, Shape j) { return (i * d.groups + g) * d.w + j; };
  for (Shape t = 0; t < count; ++t) {
    const F previous = state;
    for (Shape i = 0; i < d.h; ++i)
      for (Shape g = 0; g < d.groups; ++g)
        for (Shape j = 0; j < d.w; ++j) {
          const Shape out = rows ? i : j;
          float sum = 0.F;
          for (Shape k = 0; k < n; ++k) {
            const float x = previous[rows ? index(k, g, j) : index(i, g, k)];
            const float weight = direction == Direction::forward ? p[k * n + out] : p[out * n + k];
            sum = plus(sum, rows ? times(weight, x) : times(x, weight));
          }
          state[index(i, g, j)] = sum;
        }
  }
  return state;
}

enum class Input { pulse, rounding, bits };
static F initial(Layout d, Input input) {
  F seed(d.h * d.groups * d.w);
  if (seed.empty()) return seed;
  for (Shape g = 0; g < d.groups; ++g)
    seed[((g % d.h) * d.groups + g) * d.w + g % d.w] = 1.F;
  if (input == Input::rounding) {
    const Shape stride = d.groups * d.w;
    seed[0] = -8.F;
    seed[stride] = 0x1.fffffcp+1F;
    seed[1] = 0x1p26F;
    seed[stride + 1] = -0x1p26F;
    seed[2 * stride + 1] = 2.F;
    seed[2] = 2.F * std::numeric_limits<float>::denorm_min();
  }
  if (input == Input::bits) {
    seed[0] = -0.F;
    seed[1] = std::bit_cast<float>(0x7fa12345U);
  }
  return seed;
}

static void controls() {
  // Unit mass at column 0 spreads right. A unit reward there propagates
  // left. Updating in place in either order corrupts one of these paths.
  const F pulse = initial({}, Input::pulse);
  const F mass = evolve(pulse, {}, 2, Axis::column, Direction::forward);
  const F reward = evolve(pulse, {}, 2, Axis::column, Direction::backward);
  need(F(mass.begin(), mass.begin() + 5) == F{.5625F, .375F, .0625F, 0, 0} &&
       F(reward.begin(), reward.begin() + 5) == F{.5625F, 0, 0, .0625F, .375F},
       "ring orientation or previous-state control");

  const F x = initial({}, Input::rounding);
  const F y = evolve(x, {}, 1, Axis::row, Direction::forward);
  // Products -1, (1+2^-23)(1-2^-23), 0 give +0 only with separate rounding.
  need(y[20] == 0.F && std::fma(vertical[4], x[20], -1.F) == -0x1p-46F,
       "multiply-add control");
  // Products 2^25, -2^25, 1 sum to 1 in order and 0 backwards.
  need(y[1] == 1.F && plus(plus(1.F, -0x1p25F), 0x1p25F) == 0.F &&
       y[2] == std::numeric_limits<float>::denorm_min(), "order or underflow control");
}

static void compare(const float *data, const F &expected) {
  need(data || expected.empty(), "missing grid");
  for (Shape i = 0; i < expected.size(); ++i)
    need(std::bit_cast<unsigned>(data[i]) == std::bit_cast<unsigned>(expected[i]),
         "transport, rounding, snapshot or guard mismatch");
}

static void run(Counts n, Layout d = {}, unsigned fault = 0, E error = E::ok,
                Input input = Input::pulse, bool shift = false) {
  F seed = initial(d, input);
  const F original = seed;
  // Reuse both transition buffers for the forecast, then read that forecast
  // as a reward (optionally shifted by one). Write scores over it at +1.
  F cells(2 + std::max(vertical.size() + horizontal.size(), seed.size() + 1), -73.F);
  std::copy(vertical.begin(), vertical.end(), cells.begin() + 1);
  std::copy(horizontal.begin(), horizontal.end(), cells.begin() + 1 + vertical.size());
  F expected = cells;
  const auto rw = m::Access::read_write;
  Grid mass{seed.data(), {d.h, d.groups, d.w}, seed.size()};
  Matrix y{cells.data() + 1, {d.yr, d.yc}, d.yr * d.yc};
  Matrix x{cells.data() + 1 + vertical.size(), {d.xr, d.xc}, d.xr * d.xc};
  Grid forecast{cells.data() + 1, {d.h, d.groups, d.w}, seed.size(), rw};
  Grid reward{cells.data() + 1 + shift, {d.rh, d.groups, d.rw}, d.rh * d.groups * d.rw};
  Grid score{cells.data() + 2, {d.h, d.groups, d.w}, seed.size(), rw};
  Matrix other{cells.data() + 1, {d.ar, d.ac}, d.ar * d.ac};
  if (fault == 3) x.capacity_elements = 0;
  if (fault == 6) forecast.access = m::Access::read_only;
  if (fault == 8) reward.capacity_elements = 0;
  if (fault && fault <= 11) score.access = m::Access::read_only;
  if (fault == 13) other.capacity_elements = 0;

  const unsigned kept = !fault || fault > 12 ? 2 : fault > 7 ? 1 : 0;
  m::Observation held[2];
  {
    auto result = checked([&] {
      return pipeline(mass, y, x, forecast, reward, score, other,
                      d.h, d.groups, d.w, d.yr, d.yc, d.xr, d.xc, d.rh, d.rw, d.ar, d.ac,
                      n.dy, n.dx, n.bx, n.by, n.trial);
    });
    if (fault) {
      // One checked site per producer line, starting at line 25.
      failed(result, fault, error, kept == 2 ? 12 : kept ? 7 : 0, kept, 24 + fault);
    } else {
      done(result, 15, 2);
      need(result.completed_effect_frontier() == 12, "trial became an effect");
    }
    for (unsigned i = 0; i < kept; ++i) held[i] = result.observation(i);
  }

  F projected, values;
  if (kept) {
    F rows = evolve(original, d, n.dy, Axis::row, Direction::forward);
    projected = evolve(rows, d, n.dx, Axis::column, Direction::forward);
    std::copy(projected.begin(), projected.end(), expected.begin() + 1);
    if (kept == 2) {
      const auto start = expected.begin() + 1 + shift;
      const F terminal(start, start + seed.size());
      F columns = evolve(terminal, d, n.bx, Axis::column, Direction::backward);
      values = evolve(columns, d, n.by, Axis::row, Direction::backward);
      std::copy(values.begin(), values.end(), expected.begin() + 2);
    }
  }
  compare(seed.data(), original);
  compare(cells.data(), expected);
  std::fill(cells.begin(), cells.end(), 42.F);
  for (unsigned i = 0; i < kept; ++i) {
    const auto &o = held[i];
    need(o.valid() && o.rank() == 3 && o.extent(0) == d.h &&
         o.extent(1) == d.groups && o.extent(2) == d.w, "wrong observed grid shape");
    compare(o.data(), i ? values : projected);
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference needs RNE");
  controls();
  run({}, {}, 0, E::ok, Input::bits);
  run({1, 0, 0, 0, 0}, {}, 0, E::ok, Input::rounding);
  run({0, 2, 0, 0, 0});
  run({0, 0, 2, 0, 0});
  run({1, 1, 1, 1, 1});
  run({2, 2, 2, 2, 2});
  run({3, 2, 5, 4, 1}, {}, 0, E::ok, Input::pulse, true);

  constexpr Shape high = 1ULL << 63;
  constexpr Shape limit = high - 1;
  constexpr Counts many{limit, limit, limit, limit, limit};
  run(many, {.groups = 0});
  run(many, {.h = 0, .yr = 0, .yc = 0, .rh = 0, .ar = 0, .ac = 0});
  run(many, {.w = 0, .xr = 0, .xc = 0, .rw = 0});

  for (Shape g : {4, 0}) {
    // Valid reads but a wrong contracted or surviving axis. Shape wins
    // over count, even with no work, and even at the dead trial.
    for (Shape c : {Shape{0}, Shape{1}, high}) {
      constexpr auto mismatch = E::shape_mismatch;
      run({c, high, high, high, high}, {.groups = g, .yr = 2}, 4, mismatch);
      run({c, high, high, high, high}, {.groups = g, .yc = 2}, 4, mismatch);
      run({1, c, high, high, high}, {.groups = g, .xr = 4}, 5, mismatch);
      run({1, c, high, high, high}, {.groups = g, .xc = 4}, 5, mismatch);
      run({1, 2, c, high, high}, {.groups = g, .rw = 4}, 9, mismatch);
      run({1, 2, 3, c, high}, {.groups = g, .rh = 2}, 10, mismatch);
      run({1, 2, 3, 4, c}, {.groups = g, .ar = 2}, 14, mismatch);
      run({1, 2, 3, 4, c}, {.groups = g, .ac = 2}, 14, mismatch);
    }
    const Layout d{.groups = g};
    run({high, high, high, high, high}, d, 4, E::extent_overflow);
    run({1, high, high, high, high}, d, 5, E::extent_overflow);
    run({1, 2, high, high, high}, d, 9, E::extent_overflow);
    run({1, 2, 3, high, high}, d, 10, E::extent_overflow);
    run({1, 2, 3, 4, high}, d, 14, E::extent_overflow);
    run({1, 2, high, high, high}, d, 6, E::access_denied);
    run({1, 2, 3, 4, high}, d, 11, E::access_denied);
  }
  for (unsigned fault : {3, 8, 13}) run({}, {}, fault, E::insufficient_capacity);
  std::puts("iteration grid transport passed");
}
