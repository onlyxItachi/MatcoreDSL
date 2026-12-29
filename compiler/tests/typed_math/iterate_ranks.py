"""The same independent rank sweep under default and explicit spatial schedules."""
from string import Template

import reuse
import scalar


SOURCE = Template("""#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Shape;

static float increase(float s, float w) noexcept {
  return m::add(s, w, m::Numerics::strict_f32);
}
static float decrease(float s, float w) noexcept {
  return m::sub(s, w, m::Numerics::strict_f32);
}
static float affine(float s, float c) noexcept {
  auto scaled = m::mul(s, c, m::Numerics::strict_f32);
  return m::add(scaled, c, m::Numerics::strict_f32);
}
static float settle(float s, float c) noexcept {
  auto correction = m::div(c, s, m::Numerics::strict_f32);
  return m::sub(s, correction, m::Numerics::strict_f32);
}
static float square(float s, float unused) noexcept {
  return m::mul(s, s, m::Numerics::strict_f32);
}

MATCORE_REGION m::Result pipeline(Shape width, Shape n, Shape last, float weight,
                                  float scale, float bias, float target,
                                  m::Storage matrix, m::Storage output, m::Storage scratch,
                                  $parameters) noexcept {
  $body
  auto gain = m::iterate(1, scale, increase, bias);
  auto shifted = m::iterate(1, seed2, affine, gain);
  m::publish(shifted, matrix);
  m::observe(matrix);
  auto corrected = m::iterate(last, seed2, settle, target);
  m::publish(corrected, output);
  m::observe(output);
  auto squared = m::iterate(n, seed2, square, target);
  m::publish(squared, scratch);
  m::observe(scratch);
  return m::complete();
}
""")

ORACLE = Template("""
constexpr float scale = 0.5F, bias = 0x1.fffffcp-2F, target = 5.F;
static Shape elements(unsigned rank, Shape width) { return width << (rank - 1); }
static unsigned bits(float x) { return std::bit_cast<unsigned>(x); }
static float quotient(float a, float b) { volatile float x = a / b; return x; }
static float difference(float a, float b) { volatile float x = a - b; return x; }

static float seed(unsigned rank, Shape i, Shape width, Shape n) {
  if (!i) return -0.F;
  if (!n && i == 1) return std::bit_cast<float>(0xffc12345U);
  if (!n && width > 4 && i == width-1) return std::bit_cast<float>(0x7fc12346U);
  if (rank == 2) {
    // Exercise the same discriminators inside a group and at the end of an odd row.
    if (i == 1 || (width > 4 && i == width-1)) return -0x1.000002p0F;
    if (i == 2 || (width > 4 && i == 2*width-1)) return 3.F;
    if (i == 3) return std::numeric_limits<float>::denorm_min();
  }
  return float(1000 * rank + i);
}

static void exercise(Shape width, Shape n, Shape last, bool deny = false, bool denySeed = false) {
  constexpr float weight = 0.1F;
  constexpr auto rw = m::Access::read_write;
  F cells[9];
  for (unsigned r = 1; r <= 8; ++r) {
    cells[r].assign(elements(r, width) + 2, -97.F);
    for (Shape i = 0; i < elements(r, width); ++i) cells[r][i+1] = seed(r, i, width, n);
  }
  m::Storage matrix{cells[2].data()+1, 2, width, 2*width, rw};
  auto output = matrix;
  F extra(2*width+2, -65.F);
  m::Storage scratch{extra.data()+1, 2, width, 2*width, rw};
  if (deny) output.access = m::Access::read_only;
  const bool overflow = last >= (1ULL << 63);
  m::Observation held[12];
  {
    need(!std::feclearexcept(FE_ALL_EXCEPT), "reset reference exceptions");
    auto result = checked([&] {
      return pipeline(width, n, last, weight, scale, bias, target, matrix, output, scratch,
                      $arguments);
    });
    if (denySeed) {
      failed(result, 3, m::Error::access_denied, 0, 0, $seed_publish_line);
      // The successful recurrence must not write its caller seed, even transiently
      // as scratch. Failed publication exposes both a four-wide group and its tail.
      need(cells[1].front() == -97.F && cells[1].back() == -97.F, "damaged seed guard");
      for (Shape i = 0; i < width; ++i)
        need(bits(cells[1][i+1]) == bits(seed(1, i, width, n)), "mutated borrowed seed");
      return;
    }
    if (overflow) {
      failed(result, 40, m::Error::extent_overflow, 39, 10, $iterate_line);
    } else if (deny) {
      failed(result, 41, m::Error::access_denied, 39, 10, $publish_line);
    } else {
      done(result, 46, 12);
      need(result.completed_effect_frontier() == 45, "wrong last effect");
    }
    for (Shape i = 0; i < result.observation_count(); ++i) held[i] = result.observation(i);
  }
  auto observation = [&](unsigned index, unsigned rank) {
    const auto &o = held[index];
    need(o.valid() && o.rank() == rank && (!width || o.data()), "wrong rank or missing observation");
    for (unsigned axis = 0; axis < rank; ++axis)
      need(o.extent(axis) == (axis+1 == rank ? width : 2), "wrong axis");
    return o.data();
  };
  unsigned site = 0;
  for (unsigned r : {1, 2, 2, 3, 4, 5, 6, 7, 8}) {
    const float *snapshot = observation(site, r);
    need(cells[r].front() == -97.F && cells[r].back() == -97.F, "damaged guard");
    for (Shape i = 0; i < elements(r, width); ++i) {
      float expected = seed(r, i, width, n);
      for (Shape k = 0; k < n; ++k) expected = plus(expected, site == 2 ? -weight : weight);
      need(bits(snapshot[i]) == bits(expected), "wrong step or seed");
      if (r != 2) need(bits(cells[r][i+1]) == bits(expected), "wrong publication");
    }
    ++site;
  }
  // Four matrix stages publish over the same cells. The last still reads the old seed.
  const auto *shifted = observation(9, 2);
  const auto *corrected = overflow || deny ? nullptr : observation(10, 2);
  const auto *squared = overflow || deny ? nullptr : observation(11, 2);
  need(extra.front() == -65.F && extra.back() == -65.F, "damaged square guard");
  const float gain = plus(scale, bias);
  for (Shape i = 0; i < 2*width; ++i) {
    const float x = seed(2, i, width, n);
    float expected = plus(times(x, gain), gain);
    need(same(shifted[i], expected), "wrong scalar sibling, multiply or add");
    if (corrected) {
      expected = x;
      for (Shape k = 0; k < last; ++k)
        expected = difference(expected, quotient(target, expected));
      need(last ? same(corrected[i], expected) : bits(corrected[i]) == bits(x),
           "wrong division, subtraction or zero-trip bits");
    }
    need(corrected && !last ? bits(cells[2][i+1]) == bits(x) : same(cells[2][i+1], expected),
         "wrong surviving matrix publication");
    if (squared) {
      float acc = x;
      for (Shape k = 0; k < n; ++k) acc = times(acc, acc);
      need(bits(squared[i]) == bits(acc) && bits(extra[i+1]) == bits(acc), "wrong square");
    } else need(extra[i+1] == -65.F, "square published after failure");
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference FP state");
  const float x = seed(2, 1, 5, 1), y = seed(2, 2, 5, 1), c = plus(scale, bias);
  need(plus(times(x, c), c) == -0x1p-24F && std::fma(x, c, c) != -0x1p-24F, "FMA control");
  need(bits(difference(y, quotient(target, y))) == 0x3faaaaabU &&
       bits(difference(y, times(target, quotient(1.F, y)))) == 0x3faaaaaaU, "division control");
  for (Shape width : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    exercise(width, 0, 0);
    exercise(width, 1, 1);
    exercise(width, 5, 3);
  }
  constexpr Shape high = 1ULL << 63;
  exercise(0, high-1, high-1);
  exercise(0, 0, high, true);
  exercise(9, 2, high, true);
  exercise(9, 2, 1, true);
  exercise(5, 2, 0, false, true);
  std::puts("iterate ranks passed");
}
""")


def rank_sweep(driver, root, sdk, sanitized, artifacts):
    parameters, arguments, body, expected = [], [], [], {}
    for rank in range(1, 9):
        view = f"grid{rank}"
        dims = ", ".join(["2"] * (rank - 1) + ["width"])
        parameters.append(f"m::tensor_view<float,{rank}> {view}")
        access = "denySeed ? m::Access::read_only : rw" if rank == 1 else "rw"
        arguments.append(f"{{cells[{rank}].data()+1, {{{dims}}}, elements({rank}, width), {access}}}")
        src = "matrix" if rank == 2 else view
        body.append(f"auto seed{rank} = m::read({src}, {dims});")
        # All rank-two descriptors cover the same cells. Reuse the original
        # immutable seed across the first publication with a different body.
        steps = [("increase", "add", view)]
        if rank == 2:
            steps.append(("decrease", "sub", "matrix"))
        for step, op, dst in steps:
            expected[len(body) + 1] = f"{rank * 256 + 29}_{op}1_2"
            value = f"{step}{rank}"
            body.extend([f"auto {value} = m::iterate(n, seed{rank}, {step}, weight);",
                         f"m::publish({value}, {dst});", f"m::observe({dst});"])

    expected.update({36: "28_add1_2", 37: "541_mul1_2_add3_2", 40: "541_div2_1_sub1_3",
                     43: "541_mul1_1"})
    producer = SOURCE.substitute(parameters=",\n                                  ".join(parameters),
                                 body="\n  ".join(body))
    iterate, publish, seed_publish = [next(i for i, line in enumerate(producer.splitlines(), 1) if anchor in line)
                        for anchor in ("auto corrected =", "m::publish(corrected,", "m::publish(increase1,")]
    caller = ORACLE.substitute(arguments=",\n                      ".join(arguments),
                               iterate_line=iterate, publish_line=publish, seed_publish_line=seed_publish)
    root = root / "rank-sweep"
    root.mkdir()
    source = reuse.comparison_source(root, "iterate_ranks.mdsl")
    source.write_text(producer + (scalar.HERE / "strict_oracle.h").read_text() + caller)
    exe, spatial = root / "iterate_ranks", root / "iterate_ranks_vectorized"
    b1 = scalar.b1
    for output, flags in ((exe, []), (spatial, ["--optimization", "vectorize-iterate"])):
        b1.cmd([driver, source, *scalar.FLAGS, *flags, "-o", output])
        b1.require(b1.cmd([output]) == "iterate ranks passed\n", f"{output.name} did not complete")
    artifacts(exe, sdk, expected, sanitized)
    return exe, spatial, expected
