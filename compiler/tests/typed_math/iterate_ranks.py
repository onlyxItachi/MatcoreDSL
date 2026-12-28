"""One linked region checks dense recurrence at every admitted rank."""
from string import Template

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

MATCORE_REGION m::Result pipeline(Shape n, float weight, m::Storage matrix,
                                  $parameters) noexcept {
  $body
  return m::complete();
}

$oracle

static unsigned elements(unsigned rank) { return 3U << (rank - 1); }

static float seed(unsigned rank, unsigned i, Shape n) {
  if (!i) return -0.F;
  if (!n && i == 1) return std::bit_cast<float>(0xffc12345U);
  return float(1000 * rank + i);
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "reference FP state");
  constexpr float weight = 0.1F;
  constexpr auto rw = m::Access::read_write;
  for (Shape n : {0, 1, 5}) {
    F cells[9];
    for (unsigned r = 1; r <= 8; ++r) {
      cells[r].assign(elements(r) + 2, -97.F);
      for (unsigned i = 0; i < elements(r); ++i) cells[r][i+1] = seed(r, i, n);
    }
    auto result = checked([&] {
      return pipeline(n, weight, {cells[2].data()+1, 2, 3, 6, rw},
                      $arguments);
    });
    done(result, 36, 9);
    need(result.completed_effect_frontier() == 35, "wrong last effect");
    unsigned site = 0;
    for (unsigned r : {1, 2, 2, 3, 4, 5, 6, 7, 8}) {
      auto o = result.observation(site);
      need(o.valid() && o.rank() == r && o.data(), "wrong rank or missing observation");
      for (unsigned axis = 0; axis < r; ++axis)
        need(o.extent(axis) == (axis+1 == r ? 3 : 2), "wrong axis");
      need(cells[r].front() == -97.F && cells[r].back() == -97.F, "damaged guard");
      for (unsigned i = 0; i < elements(r); ++i) {
        float expected = seed(r, i, n);
        for (Shape k = 0; k < n; ++k) expected = plus(expected, site == 2 ? -weight : weight);
        auto bits = std::bit_cast<unsigned>(expected);
        need(std::bit_cast<unsigned>(o.data()[i]) == bits, "wrong step or seed");
        // The first matrix publication survives only in its owning observation.
        if (site != 1) need(std::bit_cast<unsigned>(cells[r][i+1]) == bits, "wrong publication");
      }
      ++site;
    }
  }
  std::puts("iterate ranks passed");
}
""")


def rank_sweep(driver, root, sdk, sanitized, artifacts):
    parameters, arguments, body, expected = [], [], [], {}
    for rank in range(1, 9):
        view = f"grid{rank}"
        dims = ", ".join(["2"] * (rank - 1) + ["3"])
        parameters.append(f"m::tensor_view<float,{rank}> {view}")
        arguments.append(f"{{cells[{rank}].data()+1, {{{dims}}}, elements({rank}), rw}}")
        src = "matrix" if rank == 2 else view
        body.append(f"auto seed{rank} = m::read({src}, {dims});")
        # Both rank-two descriptors cover the same cells. Reuse the original
        # immutable seed across the first publication with a different body.
        steps = [("increase", "add", view)]
        if rank == 2:
            steps.append(("decrease", "sub", "matrix"))
        for step, op, dst in steps:
            expected[len(body) + 1] = f"{rank * 256 + 29}_{op}1_2"
            value = f"{step}{rank}"
            body.extend([f"auto {value} = m::iterate(n, seed{rank}, {step}, weight);",
                         f"m::publish({value}, {dst});", f"m::observe({dst});"])

    source, exe = root / "iterate_ranks.mdsl", root / "iterate_ranks"
    source.write_text(SOURCE.substitute(parameters=",\n                                  ".join(parameters),
                                        arguments=",\n                      ".join(arguments),
                                        body="\n  ".join(body),
                                        oracle=(scalar.HERE / "strict_oracle.h").read_text()))
    b1 = scalar.b1
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "iterate ranks passed\n", "rank sweep did not complete")
    artifacts(exe, sdk, expected, sanitized)
