#include "iterate_field_user.h"
#include "strict_oracle.h"
#include <algorithm>

using E = m::Error;
struct Axes {
  Shape h, w, c;
  Shape size() const { return h * w * c; }
};
struct Counts {
  Shape extra, stacks, singles, trial;
};

// Independent time-major reference: hold the entire opacity plane fixed.
static void applyLayers(F &pixels, const F &opacity, Shape count) {
  need(pixels.size() == opacity.size(), "bad reference shape");
  if (pixels.empty()) return;
  for (Shape layer = 0; layer < count; ++layer)
    for (Shape i = 0; i < pixels.size(); ++i) {
      volatile float delta = opacity[i] - times(pixels[i], opacity[i]);
      pixels[i] = plus(pixels[i], delta);
    }
}

static void compare(const float *data, const F &expected) {
  need(data || expected.empty(), "missing field");
  for (Shape i = 0; i < expected.size(); ++i)
    need(std::bit_cast<unsigned>(data[i]) == std::bit_cast<unsigned>(expected[i]),
         "wrong field, rounded pixel, zero-trip bits or guard");
}

constexpr float discriminator = 0x1.001002p-1F;
static void run(Axes a, Axes b, Axes p, Counts n, unsigned fault = 0, E error = E::ok) {
  // Shift the stack right one float across opacity. Both background and
  // output start at opacity, so the final write also replaces most of stack.
  Shape length = std::max({a.size(), b.size(), p.size()});
  F cells(length + 3, -73.F);
  for (Shape i = 1; i <= length + 1; ++i) cells[i] = float(i) / float(length + 2);
  if (length >= 4) {
    cells[1] = discriminator;
    cells[2] = std::numeric_limits<float>::denorm_min();
    cells[3] = -0.F;
    if (!n.extra && !n.stacks && !n.singles && !n.trial)
      cells[4] = std::bit_cast<float>(0x7fa12345U);
  }
  F expected = cells;
  auto view = [&](Axes d, unsigned offset) {
    return Image{d.size() ? cells.data() + offset : nullptr, {d.h, d.w, d.c}, d.size()};
  };
  auto opacity = view(a, 1), checkpoint = view(a, 2), background = view(b, 1);
  auto output = view(a, 1), probe = view(p, 1);
  checkpoint.access = output.access = m::Access::read_write;
  if (fault == 1) opacity.capacity_elements = 0;
  if (fault == 3) checkpoint.access = m::Access::read_only;
  if (fault == 5) background.capacity_elements = 0;
  if (fault && fault <= 8) output.access = m::Access::read_only;
  if (fault == 10) probe.capacity_elements = 0;

  const unsigned kept = !fault || fault > 9 ? 2 : fault > 4 ? 1 : 0;
  const unsigned effects[] = {0, 4, 9};
  m::Observation held[2];
  {
    auto result = checked([&] {
      return pipeline(opacity, checkpoint, background, output, probe, a.h, a.w, a.c,
                      b.h, b.w, b.c, p.h, p.w, p.c, n.extra, n.stacks, n.singles, n.trial);
    });
    if (fault) {
      // The eleven checked sites occupy contiguous producer lines 18–28.
      failed(result, fault, error, effects[kept], kept, 17 + fault);
    } else {
      done(result, 12, 2);
      need(result.completed_effect_frontier() == 9, "trial became an effect");
    }
    for (unsigned i = 0; i < kept; ++i) held[i] = result.observation(i);
  }

  F stack, image;
  if (kept) {
    const F alpha(expected.begin() + 1, expected.begin() + 1 + a.size());
    stack = alpha;
    applyLayers(stack, alpha, n.extra);
    std::copy(stack.begin(), stack.end(), expected.begin() + 2);
    if (kept == 2) {
      image.assign(expected.begin() + 1, expected.begin() + 1 + b.size());
      applyLayers(image, stack, n.stacks);
      applyLayers(image, alpha, n.singles);
      std::copy(image.begin(), image.end(), expected.begin() + 1);
    }
  }
  compare(cells.data(), expected);
  std::fill(cells.begin(), cells.end(), 42.F);
  for (unsigned i = 0; i < kept; ++i) {
    const auto &o = held[i];
    need(o.valid() && o.rank() == 3 && o.extent(0) == a.h &&
         o.extent(1) == a.w && o.extent(2) == a.c, "wrong field observation");
    compare(o.data(), i ? image : stack);
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference needs RNE");
  const float x = discriminator;
  F pixel{x};
  applyLayers(pixel, {x}, 1);
  need(pixel[0] != plus(x, std::fma(-x, x, x)), "invalid fused increment control");

  constexpr Shape high = 1ULL << 63;
  constexpr Axes rgb{2, 5, 3}, transposed{5, 2, 3}, empty{2, 0, 3}, other{2, 0, 4};
  run(rgb, rgb, rgb, {0, 0, 0, 0});
  run(rgb, rgb, rgb, {1, 0, 0, 1});
  run(rgb, rgb, rgb, {0, 2, 1, 0});
  run(rgb, rgb, rgb, {3, 5, 2, 1});
  run(empty, empty, empty, {high - 1, high - 1, high - 1, high - 1});

  // Valid individual reads; neither equal counts nor zero work excuses
  // different axes. Shape wins even against an invalid count at that site.
  for (Shape count : {Shape{0}, Shape{1}, high}) {
    run(rgb, transposed, rgb, {2, count, high, high}, 6, E::shape_mismatch);
    run(rgb, rgb, transposed, {2, 1, 3, count}, 11, E::shape_mismatch);
    run(empty, other, empty, {1, count, high, high}, 6, E::shape_mismatch);
    run(empty, empty, other, {1, 2, 3, count}, 11, E::shape_mismatch);
    run(rgb, empty, rgb, {1, count, high, high}, 6, E::shape_mismatch);
    run(rgb, rgb, empty, {1, 2, 3, count}, 11, E::shape_mismatch);
  }
  for (Axes d : {rgb, empty}) {
    run(d, d, d, {high, high, high, high}, 2, E::extent_overflow);
    run(d, d, d, {2, high, high, high}, 6, E::extent_overflow);
    run(d, d, d, {2, 3, high, high}, 7, E::extent_overflow);
    run(d, d, d, {2, 3, 4, high}, 11, E::extent_overflow);
    run(d, d, d, {1, high, high, high}, 3, E::access_denied);
    run(d, d, d, {1, 2, 3, high}, 8, E::access_denied);
  }
  for (unsigned fault : {1, 5, 10})
    run(rgb, rgb, rgb, {0, 0, 0, 0}, fault, E::insufficient_capacity);
  std::puts("iteration field compositing passed");
}
