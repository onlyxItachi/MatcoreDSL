// Test-only link to the issued channel bank. Session, not this private
// dispatcher, owns shape/extent validation and the empty/zero bypass.
#include "../../lib/runtime/StrictTensorSpec.h"
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using U = std::uint64_t;
using Extra = matcore::mdslc::runtime::closed_host_v1::TensorExtraV2;
extern "C" std::uint32_t __matcore_strict_tensor_v2(
    U, U, const float *, const float *, float *, const U *, const U *, float, const Extra *) noexcept;

namespace {
struct Call {
  U site, spec;
  const float *x, *matrix;
  float *out;
  const U *shape, *count;
  const Extra *extra;
};

// A = [0 1 0; 0 0 2; -1 0 1]. All intermediates are exact small integers.
using Row = std::array<float, 3>;
Row advanceRow(Row x, U axis) {
  const auto [a, b, c] = x;
  return axis ? Row{b, 2 * c, c - a} : Row{0.F - c, a, 2 * b + c};
}

template<std::size_t N>
bool same(const std::array<float, N> &a, const std::array<float, N> &b) {
  return !std::memcmp(a.data(), b.data(), N * sizeof(float));
}

void exercise(U axis, bool shared, bool singleton = false) {
  constexpr U high = U{1} << 63;
  const U spec = 31 | (5U << 8) | (2U << 16) | (1U << 24) | (axis << 32);
  const U site = axis ? 7 : 3;
  const std::array<U, 5> shape = singleton ? std::array<U, 5>{1, 1, 1, 1, 3}
                               : shared ? std::array<U, 5>{1, 3, 1, 1, 3}
                                       : std::array<U, 5>{2, 1, 3, 1, 3};
  const U rows = singleton ? 1 : shared ? 3 : 6;
  // Keep full output capacity even for the rejected out == matrix call.
  constexpr std::array<float, 18> a{0, 1, 0, 0, 0, 2, -1, 0, 1};
  constexpr std::array<float, 18> x{1, 2, 3, -5, 6, 7, 8, 9, -10,
                                    11, 12, 13, 14, -15, 16, 17, 18, 19};
  auto seed = x;
  auto matrix = a;
  auto dims = shape;
  U count = 2;
  std::array<float, 18 + 2> out;
  std::array<float, 3 + 2> spare; // one guard at each end, exactly one row between
  Extra scratch{{nullptr, nullptr}, spare.data() + 1};
  const Call valid{site, spec, shared ? matrix.data() : seed.data(), matrix.data(),
                   out.data() + 1, dims.data(), &count, &scratch};

  auto probe = [&](const char *label, Call q, bool accept = false, float guard = 901.F) {
    out.fill(guard);
    spare.fill(-guard);
    auto expected = out;
    auto penultimate = spare;
    const U before = count;
    const Extra original = q.extra ? *q.extra : Extra{};
    if (accept) {
      const float *input = shared ? a.data() : x.data();
      for (U i = 0; i < rows; ++i) {
        Row state{input[3 * i], input[3 * i + 1], input[3 * i + 2]};
        for (U t = 1; t <= count; ++t) {
          if (i + 1 == rows && t == count && count > 1)
            for (U j = 0; j < 3; ++j) penultimate[j + 1] = state[j];
          state = advanceRow(state, axis);
        }
        for (U j = 0; j < 3; ++j) expected[1 + 3 * i + j] = state[j];
      }
    }
    const auto status = __matcore_strict_tensor_v2(
        q.site, q.spec, q.x, q.matrix, q.out, q.shape, q.count, 0.F, q.extra);
    const bool intact = !q.extra || (q.extra->inputs[0] == original.inputs[0] &&
        q.extra->inputs[1] == original.inputs[1] && q.extra->scratch == original.scratch);
    if (status != (accept ? 1u : 0u) || !intact || dims != shape || count != before ||
        !same(seed, x) || !same(matrix, a) || !same(out, expected) || !same(spare, penultimate)) {
      std::fprintf(stderr, "slice dispatch: %s site=%" PRIu64 " steps=%" PRIu64
                   " shared=%d status=%" PRIu32 "\n", label, site, before, shared, status);
      std::exit(1);
    }
  };

  for (count = 1; count <= 8; ++count) {
    auto q = valid;
    if (count == 1) q.extra = nullptr;
    probe("destination parity", q, true);
    probe("different initial contents", q, true, -739.F);
    q.extra = count == 1 ? &scratch : nullptr;
    probe("wrong scratch presence", q);
  }
  for (U n : {U{0}, high, high + 3}) {
    count = n;
    probe("invalid count", valid);
  }
  count = 3;
  auto refuse = [&](const char *why, auto edit) {
    auto q = valid;
    edit(q);
    probe(why, q);
  };
  refuse("stale whole-state tag", [](Call &q) { q.spec ^= 1; });
  refuse("state rank", [](Call &q) { q.spec ^= U{1} << 8; });
  refuse("matrix rank", [](Call &q) { q.spec ^= U{1} << 16; });
  refuse("left edge", [](Call &q) { q.spec ^= U{1} << 24; });
  refuse("other orientation", [](Call &q) { q.spec ^= U{1} << 32; });
  refuse("reserved bit", [](Call &q) { q.spec |= high; });
  refuse("other iterate site", [](Call &q) { q.site ^= 4; });
  refuse("read site", [](Call &q) { q.site = 1; });
  refuse("unknown site", [](Call &q) { q.site |= high; });
  refuse("missing shape", [](Call &q) { q.shape = nullptr; });
  refuse("missing count", [](Call &q) { q.count = nullptr; });
  refuse("missing seed", [](Call &q) { q.x = nullptr; });
  refuse("missing matrix", [](Call &q) { q.matrix = nullptr; });
  refuse("missing result", [](Call &q) { q.out = nullptr; });
  if (!shared) refuse("overwrite seed", [&](Call &q) { q.out = seed.data(); });
  refuse("overwrite matrix", [&](Call &q) { q.out = matrix.data(); });
  for (float *p : std::array<float *, 4>{nullptr, shared ? matrix.data() : seed.data(),
                                       matrix.data(), valid.out}) {
    Extra bad{{nullptr, nullptr}, p};
    refuse("bad spare", [&](Call &q) { q.extra = &bad; });
  }
  for (unsigned i : {0, 1}) {
    auto bad = scratch;
    bad.inputs[i] = seed.data();
    refuse("unexpected input", [&](Call &q) { q.extra = &bad; });
  }
}
} // namespace

int main() {
  for (U axis : {0, 1}) {
    exercise(axis, false);
    exercise(axis, true);
    exercise(axis, false, true);
  }
  std::puts("slice dispatch passed");
}
