"""One source graph for all dense ranks, including a dead step with an unused field."""
from pathlib import Path
from string import Template

import reuse
import scalar

b1 = scalar.b1

SOURCE = Template("""#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Shape;
static float adjust(float previous, float divisor) noexcept {
  return m::div(previous, divisor, m::Numerics::strict_f32);
}
static float square(float previous, float ignored) noexcept {
  return m::mul(previous, previous, m::Numerics::strict_f32);
}
MATCORE_REGION m::Result pipeline(Shape n, Shape width, Shape other, Shape last,
                                  m::tensor_view<float,1> extra,
                                  $parameters) noexcept {
  $body
  auto field = m::read(extra, other);
  auto unused = m::iterate(last, y1, square, field);
  return m::complete();
}
""")

ORACLE = Template("""
static void exercise(Shape n, Shape width, Shape other, Shape last) {
  constexpr auto rw = m::Access::read_write;
  constexpr auto ro = m::Access::read_only;
  F x[9], c[9], expected[9];
  for (unsigned r=1; r<=8; ++r) {
    const Shape size = width << (r-1);
    x[r].assign(size+2, -88.F);
    for (Shape i=0; i<size; ++i) {
      x[r][1+i] = !n && i==1 ? std::bit_cast<float>(0x7fc12345U) : (i ? 1.F : -0.F);
      c[r].push_back(i == 2 ? 0.F : 0.1F * float((i % 13)+r));
    }
    expected[r] = x[r];
    if (!size) continue;
    // Round each division, including a positive value divided by zero.
    for (Shape t=0; t<n; ++t)
      for (Shape i=0; i<size; ++i) {
        volatile float v = expected[r][i+1] / c[r][i];
        expected[r][i+1] = v;
      }
  }
  F scratch(other, 0.F);
  auto result = checked([&] {
    return pipeline(n, width, other, last, {scratch.data(), {other}, other, ro},
                    $arguments);
  });
  if (width != other || last >> 63)
    failed(result, 42, width != other ? m::Error::shape_mismatch : m::Error::extent_overflow,
           40, 8, $line);
  else
    done(result, 43, 8);
  for (unsigned r=1; r<=8; ++r) {
    const auto &o = result.observation(r-1);
    need(o.valid() && o.rank()==r && (o.data() || !width), "rank");
    for (unsigned a=0; a<r; ++a)
      need(o.extent(a)==(a+1==r ? width : 2), "axis");
    for (Shape i=0; i<expected[r].size(); ++i) {
      const auto word = std::bit_cast<unsigned>(expected[r][i]);
      need(std::bit_cast<unsigned>(x[r][i]) == word, "publication or guard");
      if (i && i+1 < expected[r].size())
        need(std::bit_cast<unsigned>(o.data()[i-1]) == word, "fixed field or observation");
    }
  }
}
int main() {
  need(!std::fesetenv(FE_DFL_ENV), "oracle FP");
  constexpr Shape high = 1ULL << 63;
  for (Shape count : {0, 1, 2, 5}) exercise(count, 5, 5, 2);
  exercise(high-1, 0, 0, high-1);
  exercise(2, 5, 1, 0);
  exercise(2, 0, 1, high);
  exercise(1, 3, 3, high);
  std::puts("field ranks passed");
}
""")


def exercise(driver, root, sdk, sanitized, artifacts):
    root = root / "field-ranks"
    root.mkdir()
    parameters, arguments, body, sites = [], [], [], {}
    for rank in range(1, 9):
        dims = ", ".join(["2"] * (rank-1) + ["width"])
        for label, mode in (("x", "rw"), ("c", "ro")):
            parameters.append(f"m::tensor_view<float,{rank}> {label}{rank}")
            ptr = f"{label}[{rank}].data()" + ("+1" if label == "x" else "")
            arguments.append(f"{{{ptr}, {{{dims}}}, width<<{rank-1}, {mode}}}")
        sites[len(body)+3] = f"{29 + rank*256 + rank*65536}_div1_2"
        body.extend([f"auto a{rank} = m::read(x{rank}, {dims});",
                     f"auto b{rank} = m::read(c{rank}, {dims});",
                     f"auto y{rank} = m::iterate(n, a{rank}, adjust, b{rank});",
                     f"m::publish(y{rank}, x{rank});", f"m::observe(x{rank});"])
    sites[42] = "65821_mul1_1"
    producer = SOURCE.substitute(parameters=",\n                                  ".join(parameters),
                                 body="\n  ".join(body))
    line = next(i for i, s in enumerate(producer.splitlines(), 1) if "auto unused =" in s)
    caller = ORACLE.substitute(arguments=",\n                    ".join(arguments), line=line)
    src = reuse.comparison_source(root, "field_axes.mdsl")
    src.write_text(producer + (scalar.HERE / "strict_oracle.h").read_text() + caller)
    out = root / "fields"
    b1.cmd([driver, src, *scalar.FLAGS, "-o", out])
    b1.require(b1.cmd([out]) == "field ranks passed\n", "rank oracle")
    artifacts(out, sdk, sites, sanitized)
    if not sdk:
        hybrid = root / "refused-hybrid"
        b1.cmd([driver, src, "--region", "pipeline", "-o", hybrid],
               refuse="iterate requires --pipeline mlir-native --candidate generated-strict; use --optimization none")
        b1.require(not hybrid.exists() and not Path(str(hybrid) + ".mdslc-private").exists(),
                   "hybrid field request published an artifact")
        for flag in (["--borrow-inputs"], ["--retire-temporaries"],
                     ["--optimization", "unroll-iterate"], ["--optimization", "vectorize-iterate"]):
            forbidden = root / ("refused-" + flag[-1].lstrip("-"))
            b1.cmd([driver, src, *scalar.FLAGS, *flag, "-o", forbidden],
                   refuse="iterate with a tensor invariant requires")
            b1.require(not forbidden.exists() and not Path(str(forbidden) + ".mdslc-private").exists(),
                       "unsupported field schedule published an artifact")
