#include "sensor.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
using Buffer = std::vector<float>;
struct Dimensions {
  Shape devices, shots, rows, cols, bands, taps;
};
struct Expected {
  Buffer profile;
  float total = 0.0f;
};

// Visit one output coordinate at a time. Round at every named float;
// flatten only the final fold. All fixtures use small bounded extents.
Expected reference(Dimensions dims, const Buffer &x, const Buffer &y,
                   const Buffer &offset) {
  auto [D, S, R, C, B, T] = dims;
  Expected result;
  for (Shape d = 0; d < D; ++d)
    for (Shape r = 0; r < R; ++r)
      for (Shape c = 0; c < C; ++c)
        for (Shape b = 0; b < B; ++b)
          for (Shape t = 0; t < T; ++t) {
            float energy = 0.0f;
            for (Shape s = 0; s < S; ++s) {
              auto i = ((((d * S + s) * R + r) * C + c) * B + b) * T + t;
              float pair = x[i] + y[i];
              float delta = pair - offset[r * C + c];
              float square = delta * delta;
              energy = energy + square;
            }
            result.profile.push_back(energy);
          }
  for (float energy : result.profile)
    result.total = result.total + energy;
  return result;
}

enum class Case {
  regular, overlap, shifted, ties, cancellation, separate_square,
  wrong_grid, wrong_rows, wrong_cols, short_profile, denied_total,
  both_outputs_bad, grid_and_outputs_bad
};

struct Trace {
  m::Error error;
  Shape failed, completed, effect, publications, observations;
  unsigned line, column;
};

void check_trace(std::string_view name, const m::Result &result, Trace want) {
  const auto loc = result.failure_location();
  const std::string_view file = loc.file ? loc.file : "";
  const bool source = want.failed ? file == "sensor.mdsl" || file.ends_with("/sensor.mdsl")
                                  : file.empty();
  if (source && loc.line == want.line && loc.column == want.column &&
      result.ok() == !want.failed && result.error() == want.error &&
      result.failed_frontier() == want.failed &&
      result.completed_frontier() == want.completed &&
      result.completed_effect_frontier() == want.effect &&
      result.publication_count() == want.publications &&
      result.observation_count() == want.observations)
    return;
  std::cerr << name << ": " << result.message() << " at " << file << ':'
            << loc.line << ':' << loc.column << "; failed/completed/effect "
            << result.failed_frontier() << '/' << result.completed_frontier()
            << '/' << result.completed_effect_frontier() << ", publishes/observes "
            << result.publication_count() << '/' << result.observation_count()
            << "\nexpected " << want.failed << '/' << want.completed << '/'
            << want.effect << ", " << want.publications << '/' << want.observations
            << '\n';
  std::exit(1);
}

void run(std::string_view name, Dimensions dims, Case test = Case::regular) {
  auto check = [name](bool ok, std::string_view what) {
    if (!ok) {
      std::cerr << name << ": " << what << '\n';
      std::exit(1);
    }
  };
  auto same = [](float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
  };
  auto [D, S, R, C, B, T] = dims;
  const Shape count = D * R * C * B * T;
  const bool all_bad = test == Case::grid_and_outputs_bad;
  const bool both_bad = test == Case::both_outputs_bad || all_bad;
  const bool short_profile = test == Case::short_profile || both_bad;
  const bool denied = test == Case::denied_total || both_bad;
  const Shape H = test == Case::wrong_grid ? C : R + (test == Case::wrong_rows || all_bad);
  const Shape W = test == Case::wrong_grid ? R : C + (test == Case::wrong_cols);
  const bool bad_grid = H != R || W != C;
  const Trace want =
      bad_grid ? Trace{m::Error::shape_mismatch, 5, 4, 0, 0, 0, 12, 15} :
      short_profile ? Trace{m::Error::insufficient_capacity, 9, 8, 0, 0, 0, 16, 3} :
      denied ? Trace{m::Error::access_denied, 12, 11, 10, 1, 1, 19, 3} :
               Trace{m::Error::ok, 0, 13, 12, 2, 1, 0, 0};
  const bool published = want.publications != 0;
  constexpr float sentinel = -123.5f;
  Expected expected;
  m::Observation saved;
  {
    // Even the mismatched calibration has valid backing and a valid read.
    Buffer x(count * S), y(count * S), offset(H * W), out(count + 2, sentinel);
    for (Shape i = 0; i < x.size(); ++i) {
      x[i] = (int((i * 73 + 11) % 1091) - 531) / 37.0f;
      y[i] = (int((i * 19 + 27) % 397) - 149) / 23.0f;
    }
    for (Shape i = 0; i < offset.size(); ++i)
      offset[i] = (int(i * i + 7 * i) - 33) / 13.0f;
    if (test == Case::ties) {
      // Three shots by three taps. Both ordered folds lose two unit terms.
      x = {4096, 1, 1, 1, 0, 0, 1, 0, 0};
      y.assign(9, 0);
      offset[0] = 0;
    } else if (test == Case::cancellation) {
      x[0] = offset[0] = 0x1p24f;
      y[0] = 1.0f;
    } else if (test == Case::separate_square) {
      // Fusing the second square into the sum would give 0x1.001002p1f.
      x[0] = 1.0f;
      x[1] = 0x1.001002p0f;
      y[0] = y[1] = offset[0] = 0.0f;
    }
    if (!bad_grid)
      expected = reference(dims, x, y, offset);
    if (test == Case::ties)
      check(expected.profile[0] == 0x1p24f && expected.total == 0x1p24f, "tie oracle");
    if (test == Case::cancellation)
      check(same(expected.total, 0.0f), "cancellation oracle");
    if (test == Case::separate_square)
      check(expected.total == 0x1.001004p1f, "separate square oracle");

    const bool alias = test == Case::overlap || test == Case::shifted;
    const Shape start = test == Case::overlap ? 0 : 1;
    auto host_x = x, host_y = y, host_offset = offset, host_out = out;
    float *dst = (alias ? host_x : host_out).data() + start;
    std::array<float, 3> total{sentinel, sentinel, sentinel};
    Capture left{host_x.data(), {D, S, R, C, B, T}, x.size()};
    Capture right{host_y.data(), {D, S, R, C, B, T}, y.size()};
    Offset calibration{host_offset.data(), {H, W}, offset.size()};
    Energy profile{dst, {D, R, C, B, T}, count - short_profile, m::Access::read_write};
    Total aggregate{&total[1], 1, denied ? m::Access::read_only : m::Access::read_write};
    auto result = sensor_energy(left, right, calibration, profile, aggregate,
                                D, S, R, C, B, T, H, W);
    check_trace(name, result, want);
    check(same(total[1], want.failed ? sentinel : expected.total), "scalar destination");
    check(same(total[0], sentinel) && same(total[2], sentinel), "scalar guards");

    // Replay the permitted write, then compare every backing element.
    if (published)
      std::copy(expected.profile.begin(), expected.profile.end(),
                (alias ? x : out).begin() + start);
    check(std::equal(host_x.begin(), host_x.end(), x.begin(), same), "left capture");
    check(std::equal(host_y.begin(), host_y.end(), y.begin(), same), "right capture");
    check(std::equal(host_offset.begin(), host_offset.end(), offset.begin(), same), "offset");
    check(std::equal(host_out.begin(), host_out.end(), out.begin(), same), "profile and guards");
    if (published) {
      saved = result.observation(0);
      if (count)
        std::fill_n(dst, count, sentinel);
    }
  }
  // No caller storage, descriptors or Result remain alive here.
  if (published) {
    check(saved.valid() && saved.rank() == 5, "snapshot rank");
    std::array<Shape, 5> axes{D, R, C, B, T};
    for (Shape i = 0; i < axes.size(); ++i)
      check(saved.extent(i) == axes[i], "snapshot axis");
    auto data = saved.data();
    check(!count || data, "missing snapshot");
    for (Shape i = 0; i < count; ++i)
      check(same(data[i], expected.profile[i]), "snapshot value");
  }
  std::cout << "ok: " << name << '\n';
}
} // namespace

int main() {
  constexpr Dimensions full{2, 7, 3, 5, 4, 6};
  run("distinct axes", full);
  run("profile overlaps x", {3, 4, 5, 2, 1, 3}, Case::overlap);
  // Writing the first output immediately would clobber the next tap's input.
  run("profile overlaps x+1", {3, 4, 5, 2, 1, 3}, Case::shifted);
  run("ordered sums", {1, 3, 1, 1, 1, 3}, Case::ties);
  run("round before subtraction", {1, 1, 1, 1, 1, 1}, Case::cancellation);
  run("round square before summing", {1, 2, 1, 1, 1, 1}, Case::separate_square);
  run("empty fold", {2, 0, 3, 5, 4, 6});
  run("empty profile", {2, 7, 3, 5, 0, 6});
  run("transposed offset", full, Case::wrong_grid);
  run("transposed offset, no shots", {2, 0, 3, 5, 4, 6}, Case::wrong_grid);
  run("extra offset row", full, Case::wrong_rows);
  run("extra offset column", full, Case::wrong_cols);
  run("short profile", full, Case::short_profile);
  run("read-only total", full, Case::denied_total);
  run("short profile before read-only total", full, Case::both_outputs_bad);
  run("extra offset row before both output faults", full, Case::grid_and_outputs_bad);
}
