#include "ledger.h"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string_view>
#include <vector>

#pragma STDC FENV_ACCESS ON
using std::size_t;
using Floats = std::vector<float>;
Floats drag_reference(const float *, const float *, size_t, size_t, size_t, size_t, float);
float balance_reference(float, float);

namespace {
const char *test = "setup";

void require(bool ok, const char *what) {
  if (!ok) {
    std::cerr << test << ": " << what << '\n';
    std::exit(1);
  }
}

void compare(const char *what, const float *actual, const Floats &expected) {
  require(actual || expected.empty(), "null data for nonempty result");
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto a = std::bit_cast<std::uint32_t>(actual[i]);
    const auto e = std::bit_cast<std::uint32_t>(expected[i]);
    if (a == e || (std::isnan(actual[i]) && std::isnan(expected[i]))) continue;
    std::cerr << test << ": " << what << '[' << i << "] got 0x" << std::hex
              << a << ", expected 0x" << e << '\n';
    std::exit(1);
  }
}

struct Batch {
  size_t trials, stations, ticks, rotors;
  float gain;
  Floats speed, belt;
};

Batch sample(size_t trials, size_t stations, size_t ticks, size_t rotors) {
  Batch b{trials, stations, ticks, rotors, 0.137f,
          Floats(trials * stations * ticks * rotors), Floats(stations * ticks)};
  for (size_t i = 0; i < b.speed.size(); ++i)
    b.speed[i] = (int((i * 17 + 3) % 37) - 18) * 0.31f;
  for (size_t i = 0; i < b.belt.size(); ++i)
    b.belt[i] = (int((i * 7 + 2) % 23) - 11) * 0.57f;
  return b;
}

void snapshot(const m::Observation &obs, const Batch &b, const Floats &expected) {
  require(obs.valid() && obs.rank() == 3 && obs.extent(0) == b.trials &&
              obs.extent(1) == b.stations && obs.extent(2) == b.rotors,
          "incorrect ledger observation shape");
  compare("observation", obs.data(), expected);
}

enum class Fault { none, bad_belt, bad_reserve, short_balance };

// Each publication in this example is immediately followed by an observation.
struct Trace {
  m::Error error;
  m::Shape failed, completed, last_effect, pairs;
};

Trace expected_trace(Fault fault) {
  switch (fault) {
  case Fault::none:          return {m::Error::ok,                     0, 14, 13, 2};
  case Fault::bad_belt:      return {m::Error::shape_mismatch,         3,  2,  0, 0};
  case Fault::bad_reserve:   return {m::Error::shape_mismatch,        10,  9,  9, 1};
  case Fault::short_balance: return {m::Error::insufficient_capacity, 12, 11,  9, 1};
  }
  std::abort();
}

void check_trace(const m::Result &result, const Trace &want) {
  const auto loc = result.failure_location();
  const std::string_view file = loc.file ? loc.file : "?";
  std::cout << test << ": " << result.message() << " failed=" << result.failed_frontier()
            << " completed=" << result.completed_frontier()
            << " last_effect=" << result.completed_effect_frontier()
            << " pubs=" << result.publication_count() << " obs=" << result.observation_count();
  if (!result) std::cout << " at " << file << ':' << loc.line << ':' << loc.column;
  std::cout << '\n';

  require(result.ok() == (want.failed == 0) && result.error() == want.error, "wrong status");
  require(result.failed_frontier() == want.failed && result.completed_frontier() == want.completed,
          "wrong operation frontier");
  require(result.completed_effect_frontier() == want.last_effect, "wrong last effect");
  require(result.publication_count() == want.pairs && result.observation_count() == want.pairs,
          "wrong effect counts");
  require(!result.observation(want.pairs).valid(), "unexpected extra observation");
  if (want.failed) {
    // The unedited rotor.mdsl has one checked call per line starting at line 8.
    require((file == "rotor.mdsl" || file.ends_with("/rotor.mdsl")) &&
                loc.line == 7 + want.failed && loc.column > 0, "wrong failure location");
  } else {
    require(!loc.file && !loc.line && !loc.column, "failure location on success");
  }
}

void run(const char *name, Batch b, bool overlap = false,
         Fault fault = Fault::none, const Floats &known_work = {}) {
  test = name;
  const auto [trials, stations, ticks, rotors, gain, speed_before, belt_before] = b;
  const size_t count = trials * stations * rotors;
  const size_t w = 1, r = overlap ? w + 1 : w + count + 1;
  const size_t z = overlap ? w + 2 : r + count + 1;
  Floats arena(z + count + 1, -12345.0f);
  for (size_t i = 0; i < count; ++i) arena[r + i] = 8.5f + float(i);
  if (count) arena[r] = -0.0f;
  auto expected = arena;
  Floats draw, net;
  const auto trace = expected_trace(fault);
  if (trace.pairs >= 1) {
    draw = drag_reference(b.speed.data(), b.belt.data(), trials, stations,
                          ticks, rotors, gain);
    if (!known_work.empty()) {
      require(known_work.size() == draw.size(), "bad discriminator shape");
      compare("hand-checked reference", draw.data(), known_work);
    }
    std::copy(draw.begin(), draw.end(), expected.begin() + w);
    if (trace.pairs == 2) {
      // Snapshot the entire late read before a possibly overlapping publication.
      for (size_t i = 0; i < count; ++i)
        net.push_back(balance_reference(expected[r + i], draw[i]));
      std::copy(net.begin(), net.end(), expected.begin() + z);
    }
  }

  // The broadcast mismatch case has empty input, so both descriptors are valid.
  const size_t bs = stations + (fault == Fault::bad_belt);
  require(ticks == 0 || bs == stations, "invalid belt fixture");
  float dummy = 0.0f;
  Speeds v{b.speed.empty() ? &dummy : b.speed.data(),
           {trials, stations, ticks, rotors}, b.speed.size()};
  Belt u{b.belt.empty() ? &dummy : b.belt.data(), {bs, ticks}, b.belt.size()};
  Ledger work{arena.data() + w, {trials, stations, rotors}, count, m::Access::read_write};
  Ledger reserve{arena.data() + r, {trials, stations, rotors}, count};
  Ledger balance{arena.data() + z, {trials, stations, rotors}, count, m::Access::read_write};
  if (fault == Fault::bad_reserve) {
    require(trials != stations, "reserve mismatch must be observable");
    std::swap(reserve.extents[0], reserve.extents[1]);
  }
  if (fault != Fault::none) {
    require(count > 0, "late destination must be nonempty");
    --balance.capacity_elements; // competing failure on the two earlier faults
  }

  m::Observation work_copy, balance_copy;
  {
    require(std::fesetround(FE_DOWNWARD) == 0 && std::feclearexcept(FE_ALL_EXCEPT) == 0 &&
                std::feraiseexcept(FE_DIVBYZERO) == 0, "set caller FP state");
    const int flags = std::fetestexcept(FE_ALL_EXCEPT);
    auto result = rotor_ledger(v, u, work, reserve, balance, trials, stations, ticks,
                               rotors, bs, ticks, gain);
    require(std::fegetround() == FE_DOWNWARD && std::fetestexcept(FE_ALL_EXCEPT) == flags,
            "caller FP rounding or exception status changed");
    require(std::fesetenv(FE_DFL_ENV) == 0, "restore reference FP state");
    check_trace(result, trace);
    work_copy = result.observation(0);
    balance_copy = result.observation(1);
  }
  compare("speed", b.speed.data(), speed_before);
  compare("belt", b.belt.data(), belt_before);
  compare("arena", arena.data(), expected);
  std::fill(arena.begin(), arena.end(), -77.0f);
  // Result is gone and the caller storage is overwritten. Only the handles own the snapshots.
  require(work_copy.valid() == (trace.pairs >= 1) && balance_copy.valid() == (trace.pairs == 2),
          "wrong surviving observations");
  if (work_copy.valid()) snapshot(work_copy, b, draw);
  if (balance_copy.valid()) snapshot(balance_copy, b, net);
}
} // namespace

int main() {
  require(std::fesetenv(FE_DFL_ENV) == 0, "initialize reference FP state");
  run("rectangular", sample(2, 3, 5, 7));
  run("overlap", sample(3, 2, 11, 5), true);
  run("empty-ticks", sample(2, 3, 0, 4), false, Fault::none, Floats(24, 0.0f));
  run("empty-rotors", sample(2, 3, 5, 0));
  run("bad-empty-grid", sample(2, 3, 0, 4), false, Fault::bad_belt);
  run("bad-reserve", sample(2, 3, 5, 7), true, Fault::bad_reserve);
  run("short-balance", sample(2, 3, 5, 7), true, Fault::short_balance);
  run("fold-order", {1, 1, 3, 1, 1.0f, {2, 1, 2}, {-8388606, 0, 8388610}},
      false, Fault::none, {0.0f});
  run("no-fma", {1, 1, 2, 1, 0x1.000002p0f, {1, 1}, {0x1.fffffep0f, 0x1p-23f}},
      false, Fault::none, {0.0f});
  const auto inf = std::numeric_limits<float>::infinity();
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  run("special", {1, 1, 1, 5, 1.0f, {-0.0f, 0x1p-74f, -0x1p-74f, inf, nan}, {0}},
      false, Fault::none, {0.0f, 0x1p-148f, 0x1p-148f, inf, nan});
  std::cout << "rotor ledger: PASS (10 cases)\n";
}
