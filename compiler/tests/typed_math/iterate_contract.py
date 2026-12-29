"""Cross-coordinate temporal states: compare source and inspect the issued and linked bodies."""
import os
from pathlib import Path
import re
from string import Template

import carry_reductions as carry
import iterate_contract_user
import reuse
import scalar

b1 = scalar.b1
check = b1.require


def contract(rank, right, matrix_axis, *, sliced=False):
    return str((31 if sliced else 30) | (rank << 8) | (2 << 16) | (right << 24) | (matrix_axis << 32))


def flow(fn, bundle, recipe, symbol, *modules, carrying):
    rank = (int(recipe) >> 8) & 255
    structured = (bundle / "tensor.ll.structured.mlir").read_text()
    high = re.search("func.func @" + symbol + r"\(.*?\n  \}", structured, re.S)
    check(high and high[0].count("scf.for") == 1 and high[0].count("iter_args") == 1 and
          high[0].count("linalg.fill") == high[0].count("linalg.generic") == 1 and
          high[0].count('"parallel"') == rank and high[0].count('"reduction"') == 1 and
          high[0].index("scf.for") < high[0].index("linalg.fill") < high[0].index("linalg.generic"),
          "whole state lost its enclosing loop or per-trip initialization: " + recipe)
    check(fn and fn[0].count("scf.for") == (rank+2 if carrying else 2*rank+2) and
          fn[0].count("iter_args") == (2 if carrying else 1) and
          "to %arg4 " in fn[0].partition("iter_args")[0] and
          not re.search(r"alloc|call|fastmath|memref\.copy", fn[0]),
          "unexpected transition realization: " + recipe)
    if carrying:
        # Require the actual phi, seed, linked arithmetic and single store.
        carry.arithmetic(bundle, carry.GENERAL, symbol, True, True)
    for module in modules:
        body = re.search(r"^define internal void @" + symbol + r"\(.*?\n\}", module, re.M | re.S)
        check(body and module.count("call void @" + symbol + "(") == 1,
              "missing or disconnected whole-state kernel")
        ops = re.findall(r"(%[\w.-]+) = f(\w+) float (%[\w.-]+), (%[\w.-]+)", body[0])
        check([op[1] for op in ops] == ["mul", "add"] and ops[1][3] == ops[0][0] and
              (carrying or f"store float {ops[1][0]}," in body[0]) and
              not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf|call)\b", body[0]),
              "step is not an ordered product followed by accumulation: " + recipe)


def slice_order(fn, recipe):
    """Check the trajectory and which descriptor bounds each rotated access."""
    rank = (int(recipe) >> 8) & 255
    prefix, _, recurrence = fn.partition(" to %arg4 ")
    rows = re.findall(r"scf\.for (%\w+) =", prefix)
    roles = re.match(r"step %c1_i64 iter_args\((%\w+) = %arg0, (%\w+) = (%\w+), "
                     r"(%\w+) = (%\w+)\)", recurrence)
    loops = re.findall(r"scf\.for (%\w+) =", recurrence)
    check(len(rows) == rank and roles and len(loops) == 2,
          "expected prefix loops, then time, output column, reduction")
    prev, dst, initial, spare, alternate = roles.groups()
    low = re.search(r"(%\w+) = arith\.andi %arg4, %c1_i64 :", prefix)
    odd = low and re.search(r"(%\w+) = arith\.cmpi ne, " + low[1] + ", %c0_i64 :", prefix)
    check(odd and f"{initial} = arith.select {odd[1]}, %arg2, %arg3 :" in prefix and
          f"{alternate} = arith.select {odd[1]}, %arg3, %arg2 :" in prefix,
          "wrong initial state rotation")
    for axis, iv in enumerate(rows[:-1]):
        bound = re.search(r"(%\w+) = memref\.dim %arg0, " + f"%c{axis} :", prefix)
        check(bound and f"scf.for {iv} = %c0 to {bound[1]} step %c1 " in prefix,
              "prefix bound does not come from the corresponding seed extent")
    check(f"scf.yield {dst}, {spare}, {dst} :" in recurrence, "wrong slice rotation")
    for role, last in ((prev, loops[1]), (dst, loops[0])):
        indices = []
        for axis, iv in enumerate(rows[:-1]):
            size = re.search(r"(%\w+) = memref\.dim " + role + f", %c{axis} :", recurrence)
            small = size and re.search(r"(%\w+) = arith\.cmpi eq, " + size[1] + ", %c1 :", recurrence)
            idx = small and re.search(r"(%\w+) = arith\.select " + small[1] + ", %c0, " + iv + " :", recurrence)
            check(idx, "wrong prefix selection for " + role)
            indices.append(idx[1])
        check(role + "[" + ", ".join([*indices, last]) + "]" in recurrence,
              "wrong row address for " + role)


def transport(driver, root, sdk, sanitized, artifacts):
    source = iterate_contract_user.inputs(root, sdk)
    output = iterate_contract_user.exercise(driver, root, sdk, sanitized, source=source)
    sites = {4: contract(3, 0, 0), 5: contract(3, 1, 0), 9: contract(3, 1, 1),
             10: contract(3, 0, 1), 14: contract(3, 0, 0)}
    artifacts(output, sdk, sites, sanitized, library=bool(sdk))
    active = iterate_contract_user.exercise(driver, root, sdk, sanitized, source=source,
                                            policy=carry.OPT[1])
    artifacts(active, sdk, sites, sanitized, library=bool(sdk), carried_from=output)
    if not sdk:
        # Probe the issued dispatcher directly; this test link has no
        # authority to replace the separately exercised region route.
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-fno-fast-math", "-ffp-contract=off"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        for program in (output, active):
            llvm = Path(str(program) + ".mdslc-private") / "tensor.ll"
            app = root / ("dispatch_" + program.name)
            b1.cmd([*clang, scalar.HERE / "iterate_contract_dispatch.cpp", llvm, "-o", app])
            check(b1.cmd([app]) == "contract dispatch passed\n", "private dispatcher")


# One authenticated program exercises all ranks and both sides of the carried
# edge. Observation and publication have their own event at every rank.
GRAPH = Template("""#include <matcore/region.h>
namespace m = matcore::mdsl;
using m::Shape;
$steps
MATCORE_REGION m::Result pipeline(Shape n, Shape width, m::tensor_view<float, 2> matrix,
                                  $parameters) noexcept {
  auto map = m::read(matrix, width, width);
  $body
  return m::complete();
}
""")

RANKS = Template("""
#include <new>
// Identify the largest live tensor payload, not allocations in smaller
// states or session metadata. No private ABI or callbacks in this test.
constexpr bool sliced = $sliced;
constexpr bool streamed = $streamed;
constexpr unsigned first = sliced ? 2 : 1;
constexpr unsigned observations = 9-first;
static bool onLeft(unsigned r) { return !sliced && !(streamed && r==1) && r%2; }
static unsigned attempts, shortRows, inject;
static bool watch;
void *operator new(__SIZE_TYPE__ bytes) {
  // K=17 singles out a row (68 bytes) from every state, descriptor,
  // matrix and observation. K=3 singles out the full rank-eight payload.
  if (watch && bytes == 17*sizeof(float) && ++shortRows == inject)
    throw std::bad_alloc();
  if (watch && bytes == 3*128*sizeof(float) && ++attempts == inject)
    throw std::bad_alloc();
  if (auto *p = std::malloc(bytes ? bytes : 1)) return p;
  throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, __SIZE_TYPE__) noexcept { std::free(p); }

static void run(Shape n, Shape width, unsigned fault=0) {
  constexpr auto rw = m::Access::read_write;
  F a{0.2F,0.7F,-0.32F, -0.55F,0.1F,0.25F, 0.F,0.0625F,-0.5F};
  if (width==1) a[0] = 1.F;
  if (width==17) {
    a.resize(17*17);
    for (Shape i=0; i<a.size(); ++i) a[i] = float(int(i%13)-6)*0x1p-5F;
  }
  F x[9], expected[9];
  for (unsigned r=first; r<=8; ++r) {
    const Shape lanes = 1U<<(r-1), size = lanes*width;
    x[r].assign(size+2,-80.25F);
    for (Shape i=0; i<size; ++i)
      x[r][i+1] = !i ? -0.F : !n && i==1 ? std::bit_cast<float>(0x7fc12345U) :
                   0.17F * float(int(i%11)-4);
    expected[r] = x[r];
    if (!width || (fault && r==8)) continue;
    // Alternate orientations in the control, use only right edges for slices. Read an entire
    // unmodified previous step even where the output overlaps the input.
    auto at = [&](Shape g,Shape k) {
      return 1+(onLeft(r) ? k*lanes+g : g*width+k);
    };
    for (Shape t=0; t<n; ++t) {
      const F before = expected[r];
      for (Shape g=0; g<lanes; ++g) {
        for (Shape i=0; i<width; ++i) {
          float sum = 0.F;
          for (Shape k=0; k<width; ++k)
            sum = plus(sum, onLeft(r) ? times(a[i*width+k], before[at(g,k)]) :
                                  times(before[at(g,k)], a[sliced && r==8 ? i*width+k : k*width+i]));
          expected[r][at(g,i)] = sum;
        }
      }
    }
  }
  shortRows = attempts = 0;
  inject = fault;
  watch = true;
  auto result = checked([&] {
    return pipeline(n, width, {a.data(), {width,width}, a.size(), m::Access::read_only},
                    $arguments);
  });
  watch = false;
  if (fault) {
    const unsigned at = 4*observations-1;
    failed(result, at, m::Error::allocation_failure, at-2, observations-1, $line);
    need((width==17 ? shortRows : attempts) == fault, "retried allocation");
  } else {
    done(result, 4*observations+2, observations);
    need(attempts == (width==3 ? 2U+(n!=0)+(!sliced && n>1) : 0U), "full state payloads");
    need(shortRows == (sliced && width==17 && n>1 ? observations : 0U), "row scratch payloads");
  }
  for (unsigned r=first; r<=8; ++r) {
    auto o = result.observation(r-first);
    need(o.valid() == (r!=8 || !fault), "observation prefix");
    if (o.valid()) {
      need(o.rank() == r && (o.data() || !width), "observation");
      constexpr unsigned prefix[]{1,2,1,4,2,2,4};
      for (unsigned j=0; j<r; ++j)
        need(o.extent(j)==(j==(onLeft(r) ? 0 : r-1) ? width :
                           sliced && r==8 ? prefix[j] : 2), "axis order");
    }
    for (Shape i=0; i<expected[r].size(); ++i) {
      unsigned word = std::bit_cast<unsigned>(expected[r][i]);
      need(std::bit_cast<unsigned>(x[r][i])==word, "publication or guards");
      if (o.valid() && i && i+1<expected[r].size())
        need(std::bit_cast<unsigned>(o.data()[i-1])==word, "wrong transition");
    }
  }
}

int main() {
  need(!std::fesetenv(FE_DFL_ENV), "oracle FP");
  for (Shape n : {0,1,2,3,7,64}) run(n,3);
  // A length-one negative-zero product must still be added to +0.
  for (Shape n : {0,1,2}) run(n,1);
  run((1ULL<<63)-1,0);
  run(1,3,2);
  run(2,3,2);
  if (sliced) {
    for (Shape n : {0,1,2,3,9}) run(n,17);
    run(3,17,observations);  // fail the last short allocation after six completed publications
  } else run(3,3,3);
  std::puts("coupled ranks passed");
}
""")


def compose(driver, root, sdk, sanitized, artifacts):
    root = root / "coupled-compose"
    root.mkdir()
    src = reuse.comparison_source(root, "iterate_coupled.mdsl")
    src.write_text((scalar.HERE / src.name).read_text())
    out = root / "mixed_contract"
    b1.cmd([driver, src, *scalar.FLAGS, "-o", out])
    check(b1.cmd([out]) == "coupled composition passed\n", "same state and invariant")
    artifacts(out, sdk, {2: contract(2, 0, 1), 5: "131613_sub1_2"}, sanitized)
    # A scalar step in the same region blocks this explicit request, even
    # when preceded by an eligible coupled step.
    if not sdk:
        refused = root / "no-partial-carry"
        b1.cmd([driver, src, *scalar.FLAGS, *carry.OPT, "-o", refused],
               refuse="iterate currently requires")
        check(not refused.exists() and not Path(str(refused) + ".mdslc-private").exists(),
              "issued carry with a pointwise sibling")

    # With two ordinary contract siblings, b=A^(n+1); c=b*(b*A).
    # Bind all three reductions, including both sites of the shared recipe.
    text = src.read_text()
    start = text.index("static float compensate")
    end = text.index("MATCORE_REGION")
    text = text[:start] + text[end:]
    text = text.replace("m::iterate(1, b, compensate, a)", "m::contract<1, 0>(b, a, m::Numerics::strict_f32)")
    text = text.replace("{0.F,float(n),0.F,0.F}", "{1.F,2.F*float(n)+3.F,0.F,1.F}")
    text = text[:text.index("  // A=I+N")] + text[text.index("  for (Shape n=0;"):]
    pair_root = root / "two-folds"
    pair_root.mkdir()
    source = reuse.comparison_source(pair_root, "composition.mdsl")
    source.write_text(text)
    before = root / "plain"
    after = root / "carried"
    for target, flags in ((before, []), (after, carry.OPT)):
        b1.cmd([driver, source, *scalar.FLAGS, *flags, "-o", target])
        check(b1.cmd([target]) == "coupled composition passed\n", "coupled and ordinary contracts")
        artifacts(target, sdk, {2: contract(2, 0, 1)}, sanitized,
                  carried_from=before if flags else None, extra_folds=(5, 7))
    bundle = Path(str(after) + ".mdslc-private")
    carry.arithmetic(bundle, carry.GENERAL, "__mdsl_tensor_body_" + str(0x0102020a), True, True)


def sweep(driver, root, sdk, sanitized, artifacts, *, sliced=False, streamed=False):
    root = root / "coupled-ranks"
    root.mkdir()
    steps, parameters, arguments, body, sites = [], [], [], [], {}
    for rank in range(2 if sliced else 1, 9):
        right = sliced or (streamed and rank == 1) or rank % 2 == 0
        # Keep 128 rows for allocation probes but make the highest rank
        # check distinct and singleton bounds plus a transposed matrix.
        transpose = sliced and rank == 8
        dims = list("1214224") + ["width"] if transpose else ["2"] * rank
        dims[-1 if right else 0] = "width"
        axes = ", ".join(dims)
        state = "m::Value" if rank == 2 else f"m::tensor_value<float,{rank}>"
        operands = "state, a" if right else "a, state"
        steps.append(f"static {state} relay{rank}({state} state, m::Value a) noexcept {{\n"
                     f"  return m::contract<{rank-1 if right else 1}, {int(transpose)}>"
                     f"({operands}, m::Numerics::strict_f32);\n}}")
        parameters.append(f"m::tensor_view<float,{rank}> x{rank}")
        arguments.append(f"{{x[{rank}].data()+1, {{{axes}}}, width<<{rank-1}, rw}}")
        sites[len(body)+3] = contract(rank, int(right), int(transpose or not right), sliced=sliced)
        body.extend([f"auto v{rank} = m::read(x{rank}, {axes});",
                     f"auto y{rank} = m::iterate(n, v{rank}, relay{rank}, map);",
                     f"m::publish(y{rank}, x{rank});", f"m::observe(x{rank});"])
    producer = GRAPH.substitute(steps="\n".join(steps),
                                parameters=",\n                                  ".join(parameters),
                                body="\n  ".join(body))
    line = next(i for i, s in enumerate(producer.splitlines(), 1) if "auto y8 =" in s)
    caller = RANKS.substitute(arguments=",\n                    ".join(arguments), line=line,
                              sliced=str(sliced).lower(), streamed=str(streamed).lower())
    src = reuse.comparison_source(root, "coupled.mdsl")
    src.write_text(producer + (scalar.HERE / "strict_oracle.h").read_text() + caller)
    out = root / "coupled"
    if streamed:
        b1.cmd([driver, src, *scalar.FLAGS, "--optimization", "stream-columns", "-o", out])
        check(b1.cmd([out]) == "coupled ranks passed\n", "streamed coupled contracts")
        artifacts(out, sdk, sites, sanitized, streamed=True)
        return
    if sliced:
        b1.cmd([driver, src, *scalar.FLAGS, "--optimization", "slice-iterate", "-o", out])
        check(b1.cmd([out]) == "coupled ranks passed\n", "sliced coupled contracts")
        artifacts(out, sdk, sites, sanitized, sliced=True)
        return
    b1.cmd([driver, src, *scalar.FLAGS, "-o", out])
    check(b1.cmd([out]) == "coupled ranks passed\n", "coupled contracts")
    artifacts(out, sdk, sites, sanitized)
    active = root / "coupled-carried"
    b1.cmd([driver, src, *scalar.FLAGS, *carry.OPT, "-o", active])
    check(b1.cmd([active]) == "coupled ranks passed\n", "carried coupled contracts")
    artifacts(active, sdk, sites, sanitized, carried_from=out)
    if not sdk:
        for flag in (["--borrow-inputs"], ["--retire-temporaries"],
                     ["--optimization", "unroll-iterate"], ["--optimization", "vectorize-iterate"]):
            forbidden = root / ("refused-" + flag[-1].lstrip("-"))
            b1.cmd([driver, src, *scalar.FLAGS, *flag, "-o", forbidden],
                   refuse="iterate with a tensor invariant requires")
            check(not forbidden.exists() and not Path(str(forbidden) + ".mdslc-private").exists(),
                  "unqualified coupled schedule issued an artifact")
