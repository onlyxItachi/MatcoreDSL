// Test-only link against the issued tensor.ll. Session normally supplies
// matching counts, so a missing literal guard is invisible to region callers.
#include "../../lib/runtime/StrictTensorSpec.h"
#include <array>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>

using U64 = std::uint64_t;
using Extra = matcore::mdslc::runtime::closed_host_v1::TensorExtraV2;
extern "C" std::uint32_t __matcore_strict_tensor_v2(
    U64 site, U64 spec, const float *x, const float *y, float *out,
    const U64 *x_dims, const U64 *y_dims, float c, const Extra *extra) noexcept;

namespace {
struct Call {
  U64 site, spec;
  const float *x, *y;
  float *out;
  const U64 *xd, *yd;
  const Extra *extra;
};

float reference(float s, float c, U64 n) {
  for (U64 i = 0; i < n; ++i) {
    volatile float product = s * c;
    volatile float next = product + c;
    s = next;
  }
  return s;
}

void exercise(bool dense, U64 literal) {
  // Read at 1, then eight scalar and eight rank-three literal sites.
  const U64 site = (dense ? 9 : 1) + literal;
  constexpr U64 high = U64{1} << 63;
  constexpr std::array<U64, 3> shape{2, 1, 3};
  constexpr std::array<float, 8> seed{91, -0x1.000002p0F, 0, 3, -4, 0.125F, 17, 92};
  constexpr float c = 0x1.fffffep-1F; // first element distinguishes FMA at step one
  auto dims = shape;
  auto input = seed;
  auto *x = input.data() + 1;
  const Extra extra{{x,x},nullptr};
  std::array<float, 8> output;
  U64 count = literal;
  const Call valid{site, dense ? 797u : 28u, x, nullptr, output.data() + 1,
                   dense ? dims.data() : &count, dense ? &count : nullptr, nullptr};

  auto probe = [&](const char *name, Call call, bool accept = false) {
    const U64 before = count;
    output.fill(-97.F);
    auto expected = output;
    if (accept)
      for (unsigned i = 1; i <= (dense ? 6u : 1u); ++i)
        expected[i] = reference(seed[i], c, literal);
    const auto status = __matcore_strict_tensor_v2(
        call.site, call.spec, call.x, call.y, call.out, call.xd, call.yd, c, call.extra);
    auto bits = [](float v) { return std::bit_cast<std::uint32_t>(v); };
    bool ok = status == (accept ? 1u : 0u) && count == before && dims == shape &&
              extra.inputs[0] == x && extra.inputs[1] == x;
    for (unsigned i = 0; i < output.size(); ++i)
      ok = ok && bits(input[i]) == bits(seed[i]) && bits(output[i]) == bits(expected[i]);
    if (!ok) {
      std::fprintf(stderr, "%s: site=%" PRIu64 " count=%" PRIu64 " status=%" PRIu32 "\n",
                   name, site, before, status);
      std::exit(1);
    }
  };

  probe("exact count", valid, true);
  for (count = 0; count <= 9; ++count)
    if (count != literal) probe("wrong count", valid);
  count = high | literal;
  probe("truncated count", valid);
  count = literal;

  // Change one slot at a time, keeping the correct count everywhere else.
  auto reject = [&](const char *name, auto change) {
    auto bad = valid;
    change(bad);
    probe(name, bad);
  };
  reject("read site", [](Call &q) { q.site = 1; });
  reject("unknown site", [](Call &q) { q.site |= high; });
  reject("reserved spec bit", [](Call &q) { q.spec |= high; });
  reject("wrong tag", [&](Call &q) { q.spec = dense ? 28 : 797; });
  reject("missing seed", [](Call &q) { q.x = nullptr; });
  reject("missing output", [](Call &q) { q.out = nullptr; });
  reject("unexpected rhs", [&](Call &q) { q.y = x; });
  reject("unexpected extra operands", [&](Call &q) { q.extra = &extra; });
  if (dense) {
    reject("missing count", [](Call &q) { q.yd = nullptr; });
    reject("missing shape", [](Call &q) { q.xd = nullptr; });
    reject("in-place tensor", [&](Call &q) { q.out = x; });
  } else {
    reject("missing count", [](Call &q) { q.xd = nullptr; });
    reject("unexpected scalar y_dims", [&](Call &q) { q.yd = &count; });
  }
}
} // namespace

int main() {
  for (U64 n = 1; n <= 8; ++n) {
    exercise(false, n);
    exercise(true, n);
  }
  std::puts("iterate dispatch passed");
}
