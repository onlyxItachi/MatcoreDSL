#include "panel.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {
enum class Case { separate, overlap, cancellation, deny_scalar, deny_both };

struct Trace {
  Shape failed, completed, effect, publications, observations;
  unsigned line;
};

void check_trace(const char *name, const m::Result &result, Case mode) {
  const Trace want = mode == Case::deny_both   ? Trace{10, 9, 0, 0, 0, 16}
                     : mode == Case::deny_scalar ? Trace{13, 12, 11, 1, 1, 19}
                                                 : Trace{0, 14, 13, 2, 1, 0};
  const auto loc = result.failure_location();
  const std::string_view file = loc.file ? loc.file : "";
  const bool site = want.failed
      ? (file == "panel.mdsl" || file.ends_with("/panel.mdsl")) &&
            loc.line == want.line && loc.column == 3
      : file.empty() && !loc.line && !loc.column;
  if (site && result.ok() == !want.failed &&
      result.error() == (want.failed ? m::Error::access_denied : m::Error::ok) &&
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
            << "\nexpected " << (want.failed ? "access_denied at panel.mdsl:" : "success");
  if (want.failed) std::cerr << want.line << ":3";
  std::cerr << "; " << want.failed << '/' << want.completed << '/' << want.effect
            << ", " << want.publications << '/' << want.observations << '\n';
  std::exit(1);
}

void trial(const char *name, Shape a, Shape b, Shape r, Shape c, Shape d,
           Case mode = Case::separate) {
  const Shape n = a*b*r*c*d, nw = b*r*c, ne = a*b*c*d;
  constexpr float guard = -4444.0f;
  std::vector<float> x(std::max(n, ne)+2, guard), y(n+1, guard), w(nw+1, guard);
  std::vector<float> dst(ne+2, guard), ref(ne);
  float scale = 0.37f;
  for (Shape i = 0; i < n; ++i) {
    x[i] = (int(i % 23) - 11) / 7.0f;
    y[i] = (int(i % 31) - 15) / 13.0f;
  }
  for (Shape i = 0; i < nw; ++i)
    w[i] = (int(i % 17) - 6) / 19.0f;
  if (mode == Case::cancellation) {
    // Both the last receiver fold and the full sum see 2^24, 1, -2^24.
    std::fill_n(x.begin(), n, 1.0f);
    std::fill_n(y.begin(), n, 0.0f);
    w = {0x1p24f, 1, -0x1p24f, 0x1p24f, 0, 0, 0, 1, 0, 0, 0, -0x1p24f};
    scale = 1.0f;
  }

  // Independent output-major loop. Fold each receiver sequence in order.
  float total_ref = 0;
  for (Shape ab = 0; ab < a*b; ++ab) {
    for (Shape cd = 0; cd < c*d; ++cd) {
      float acc = 0;
      for (Shape k = 0; k < r; ++k) {
        const Shape i = (ab*r + k)*c*d + cd;
        const Shape j = ((ab % b)*r + k)*c + cd/d;
        const float diff = x[i] - y[i];
        const float term = ((diff * diff) * w[j]) * scale;
        acc += term;
      }
      ref[ab*c*d + cd] = acc;
      total_ref += acc;
    }
  }

  const bool alias = mode == Case::overlap;
  const bool early = mode == Case::deny_both;
  const bool denied = early || mode == Case::deny_scalar;
  constexpr auto rw = m::Access::read_write, ro = m::Access::read_only;
  const auto bits = [name](const char *field, const float *got, const float *want,
                           Shape count) {
    for (Shape i = 0; i < count; ++i) {
      const auto actual = std::bit_cast<std::uint32_t>(got[i]);
      const auto expected = std::bit_cast<std::uint32_t>(want[i]);
      if (actual != expected) {
        std::cerr << name << ": " << field << '[' << i << "] bits 0x" << std::hex
                  << actual << ", expected 0x" << expected << '\n';
        std::exit(1);
      }
    }
  };

  m::Observation snapshot;
  {
    // Keep the complete backing arrays, including guards, for comparison.
    auto host_x = x, host_y = y, host_w = w, host_dst = dst;
    float total = guard;
    float *out = (alias ? host_x : host_dst).data() + 1;
    float *scalar = alias ? out : &total;
    auto result = panel_energy({host_x.data(), {a,b,r,c,d}, n},
                               {host_y.data(), {a,b,r,c,d}, n},
                               {host_w.data(), {b,r,c}, nw}, scale,
                               {out, {a,b,c,d}, ne, early ? ro : rw},
                               {scalar, 1, denied ? ro : rw}, a, b, r, c, d);
    check_trace(name, result, mode);
    if (!early) snapshot = result.observation(0);

    // Replay only the successful publications, in order. In the overlap
    // case the scalar replaces energy[0] inside x, not in the observation.
    float *expected = (alias ? x : dst).data() + 1;
    if (!early) std::copy(ref.begin(), ref.end(), expected);
    if (alias) expected[0] = total_ref;
    const float wanted = alias || denied ? guard : total_ref;
    bits("total", &total, &wanted, 1);
    bits("x", host_x.data(), x.data(), x.size());
    bits("y", host_y.data(), y.data(), y.size());
    bits("weights", host_w.data(), w.data(), w.size());
    bits("destination", host_dst.data(), dst.data(), dst.size());
    if (!early) std::fill_n(out, ne, guard);
  }

  // The Result and every buffer passed to the region are now gone.
  if (early) return;
  if (!snapshot.valid() || snapshot.rank() != 4 || snapshot.extent(0) != a ||
      snapshot.extent(1) != b || snapshot.extent(2) != c ||
      snapshot.extent(3) != d || (ne && !snapshot.data())) {
    std::cerr << name << ": missing or malformed rank-four observation\n";
    std::exit(1);
  }
  bits("observation", snapshot.data(), ref.data(), ne);
}
} // namespace

int main() {
  trial("separate", 2, 3, 5, 4, 7);
  trial("shifted overlap", 2, 3, 5, 4, 7, Case::overlap);
  trial("scalar denied", 2, 3, 5, 4, 7, Case::deny_scalar);
  trial("cancellation", 1, 1, 3, 4, 1, Case::cancellation);
  trial("zero receivers", 2, 3, 0, 4, 7);
  trial("empty energy", 2, 3, 5, 4, 0);
  trial("empty, both denied", 2, 3, 5, 4, 0, Case::deny_both);
  trial("empty, scalar denied", 2, 3, 5, 4, 0, Case::deny_scalar);
  std::cout << "panel: eight cases passed\n";
}
