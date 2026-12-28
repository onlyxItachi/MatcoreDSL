#!/usr/bin/env python3
"""Input-order traversal must change only eligible fused folds, not their strict results."""
from pathlib import Path
import re

from carry_reductions import body
import map_chain
import map_pair
import map_sum
import retirement
import reuse
import scalar
import scalar_chain

b1, check = scalar.b1, scalar.b1.require
FLAG = "--mapped-sum-input-order"
SCHEDULE = "mapped-sum-input-order-v1"


def inspect(output, record, folds, *, enabled=True, rank=3):
    bundle = Path(str(output) + ".mdslc-private")
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0].splitlines()
    leaf = b1.fields(bundle / "tensor.ll.manifest")
    check(record["issuer_manifest_sha256"] == b1.sha(bundle / "math.leaves.manifest") and
          (bundle / "tensor.ll.manifest").read_text() in (bundle / "math.leaves.manifest").read_text() and
          leaf["scheduled_sha256"] == b1.sha(bundle / "tensor.ll.scheduled.mlir") and
          leaf["semantic_sha256"] == b1.sha(bundle / "tensor.ll.sites.txt"), "stale tensor stages")
    params = "none;" + (SCHEDULE if enabled else "baseline-only")
    terminals = ",".join(map(str, sorted(folds)))
    check("pattern_parameters=" + params in prefix and
          leaf.get("schedule") == (SCHEDULE if enabled else None) and
          ("mapped_input_frontiers=" + terminals in prefix if enabled else "mapped_input_frontiers" not in record),
          "wrong or unbound traversal request")
    sites = (bundle / "tensor.ll.sites.txt").read_text()
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    bodies = {int(site): body(loops, "__mdsl_tensor_body_" + spec)
              for site, spec in re.findall(r"frontier=(\d+) signature=(\w+)", sites)}

    # Recover the IVs from the arithmetic nest following the separate
    # initialization of the destination (one fewer dimension).
    for site, (axis, rhs_axes) in folds.items():
        fn = bodies[site]
        ivs = re.findall(r"scf\.for (%\w+) =", fn)
        check(len(ivs) == 2*rank-1, f"missing fill or fold at {site}")
        x = ivs[-rank:]
        if not enabled:  # Baseline: the reduction IV is innermost.
            x.insert(axis, x.pop())
        y = [x[i] for i in rhs_axes]
        out = x[:axis] + x[axis+1:]
        loads = re.findall(r"memref\.load %arg(\d+)\[([^\]]*)\]", fn)
        stores = re.findall(r"memref\.store %\w+, %arg2\[([^\]]*)\]", fn)
        check(loads == [("0", ", ".join(x)), ("1", ", ".join(y)), ("2", ", ".join(out))]
              and stores == [", ".join(ivs[:rank-1]), ", ".join(out)], f"wrong loop coordinates at {site}: {fn}")
    return bodies


def ordinary(driver, root, sdk):
    # Keep outputs outside the sealed source directory in both arms.
    inputs = root / "inputs"
    inputs.mkdir()
    source = map_sum.oracle_source(inputs)
    spec = map_sum.mapped
    expected = {5: spec(3, 3, 1), 9: spec(3, 4, 0), 12: spec(3, 2, 2), 15: spec(3, 1), 18: spec(3, 2)}
    folds = {5: (1, range(3)), 9: (0, range(3))}

    def issue(name, *extra):
        exe = root / name
        b1.cmd([driver, source, *map_sum.FLAGS, *extra, "-o", exe])
        check(b1.cmd([exe]) == "map sums passed\n", name + " axis and full-sum oracle")
        record = map_sum.inspect(exe, expected, sdk)
        stages = {record[f"stage_{i}_name"]: record[f"stage_{i}_sha256"]
                  for i in range(int(record["stage_count"]))}
        return record, stages, inspect(exe, record, folds, enabled=bool(extra))

    old, before, baseline = issue("baseline")
    new, after, active = issue("input", FLAG)
    for key in ("source_context_sha256", "relink_kit_sha256", "region_structured_sha256",
                "region_control_llvm_sha256", "fused_map_frontiers"):
        check(old[key] == new[key], "source or control changed: " + key)
    for key in ("binding_sha256", "region_derivation_sha256", "llvm_sha256"):
        check(old[key] != new[key], "traversal not distinguished: " + key)
    delta = {name for name in before if before[name] != after.get(name)}
    check(before.keys() == after.keys() and delta == {
        "tensor.ll.scheduled.mlir", "tensor.ll", "tensor.ll.manifest", "math.ll", "math.leaves.manifest"
    }, f"unexpected stage changes: {delta}")
    check({f for f in expected if baseline[f] != active[f]} == folds.keys(),
          "unexpected scheduled changes: final-axis and full sums must remain unchanged")
    return source


def chains(driver, root, sdk):
    def issue(name, markers, *extra):
        dest = root / name
        dest.mkdir()
        text = (scalar.HERE / (name + ".mdsl")).read_text()
        _, exe, output = map_chain.build(driver, dest, sdk, text, [*map_chain.FLAGS, FLAG, *extra],
                                         name + ".cpp", markers)
        return output, b1.cmd([exe])

    markers = (("rowLine", "auto row="), ("colLine", "auto col="),
               ("gainLine", "auto scale="), ("publishLine", "m::publish(total,"))
    output, result = issue("project_chain", markers)
    check(result == "projected chains passed\n", "projected fold oracle")
    record = map_chain.inspect(
        output, 3, {9: "32B", 15: "32B", 20: "42", 25: "2S"}, 27,
        {9: (0, 1), 15: (0, 1), 20: (0, 2), 25: (0, 2)},
        projections={9: (2, 0), 15: (2, 1), 20: (1, 1), 25: (1, 2)},
        reads=3, library=bool(sdk), retired="10:9,15:2,16:15,21:20,25:1,25:3" if sdk else "")
    # Same axis and ranks, but only Y at f9 includes the reduction dimension.
    inspect(output, record, {9: (0, (0, 1)), 15: (0, (1, 2))})

    markers = (("changeLine", "auto change ="), ("nominalLine", "auto nominal ="),
               ("energyLine", "m::publish(energy,"))
    # The installed producer in map_chain.build already requests retirement.
    extra = [] if sdk else ["--retire-temporaries"]
    output, result = issue("scalar_chain", markers, *extra)
    check(result == "scalar chains passed\n", "scalar snapshot fold oracle")
    record = scalar_chain.inspect(output, "fuse-map-chain", bool(sdk))
    inspect(output, record, {20: (1, range(3))})

    markers = (("sampleLine", "auto s ="), ("projectLine", "auto first ="),
               ("finalLine", "m::publish(out,"))
    output, result = issue("mixed_run", markers)
    check(result == "mixed runs passed\n", "projected scalar snapshot oracle")
    record = reuse.checked_binding(output)
    check(record["optimization"] == "fuse-map-chain" and record["projected_broadcast_frontiers"] == "6,13"
          and record["fused_map_frontiers"] == "7,8,9,14,19,20", "wrong mixed guard set")
    bundle = Path(str(output) + ".mdslc-private")
    retirement.control_edges(output, record, 23, "11:10,16:15,18:2,21:1,21:18,22:21" if sdk else "",
                             shared=bool(sdk))
    map_pair.check_link(output, record, bundle, True, bool(sdk))
    scalar_chain.check_scalar_guard(output, record, bundle, True, bool(sdk))
    inspect(output, record, {10: (1, (1, 2))})


def shared_recipe(driver, root):
    # Both terminal sites must be bound even when they share a body.
    # Publishing the first answer must not change the second fold's x.
    dest = root / "dedup"
    dest.mkdir()
    src = reuse.comparison_source(dest, "twice.mdsl")
    src.write_text("""#include <matcore/region.h>
namespace m=matcore::mdsl;
using M=m::tensor_view<float,2>;
using V=m::tensor_view<float,1>;
MATCORE_REGION m::Result pipeline(M X,M Y,V A,V B,m::Shape k) noexcept {
  auto x=m::read(X,k,2);
  auto y=m::read(Y,k,2);
  auto p=m::mul(x,x,m::Numerics::strict_f32);
  auto a=m::sum_axis<0>(p,m::Numerics::strict_f32);
  m::publish(a,A);
  auto q=m::mul(y,x,m::Numerics::strict_f32);
  auto b=m::sum_axis<0>(q,m::Numerics::strict_f32);
  m::publish(b,B);
  return m::complete();
}
int main() {
  for (m::Shape k=0;k<=3;k+=3) {
    float x[]={1,2,-2,3,4,-1}, y[]={2,-4,3,5,2,1}, b[]={-1,-1};
    const auto rw=m::Access::read_write;
    auto result=pipeline({x,{k,2},6},{y,{k,2},6},{x+1,{2},2,rw},{b,{2},2,rw},k);
    if (!result || x[1]!=(k?21.F:0.F) || x[2]!=(k?14.F:0.F) ||
        b[0]!=(k?4.F:0.F) || b[1]!=(k?6.F:0.F)) return 1;
  }
}
""")
    exe = dest / "twice"
    b1.cmd([driver, src, *map_sum.FLAGS, FLAG, "-o", exe])
    b1.cmd([exe])
    record = reuse.checked_binding(exe)
    bodies = inspect(exe, record, {4: (0, range(2)), 7: (0, range(2))}, rank=2)
    check(bodies[4] == bodies[7] and record["fused_map_frontiers"] == "3,6",
          "lost the common body or one of its source checks")


def refusals(driver, root, source):
    out = root / "librefused.so"

    def deny(args, why=FLAG + " requires"):
        b1.cmd([driver, *args, FLAG, "-o", out], refuse=why)
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(), "published refusal")

    deny([source, *map_sum.FLAGS, FLAG], "duplicate " + FLAG)
    deny(["--program"], "unknown or unsupported program argument: " + FLAG)
    for extra in (["-c"], ["--native-shims", "optimized"], ["--gemm-output-tiles", "3,5"],
                  ["--gemm-output-tiles-peel-n", "3,5"], ["--candidate", "generated-strict"]):
        deny([source, *map_sum.FLAGS, *extra])
    deny([source, *scalar.FLAGS])
    deny([source, *scalar.FLAGS, "--optimization", "carry-reductions"])
    deny([source, *scalar.FLAGS, "--optimization", "reuse-last-use"])
    deny([source, *scalar.FLAGS[:-2], *map_sum.OPT])
    deny([source, "--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict", *map_sum.OPT])
    deny([source, *scalar.FLAGS[:-1], "generated-strict-avx2", *map_sum.OPT])
    # Already legal fusions: only maps, or a final-axis and a full sum.
    for fixture, flags in (("map_pair.mdsl", map_chain.FLAGS), ("map_chain.mdsl", map_sum.FLAGS)):
        deny([scalar.HERE / fixture, *flags, "--shared-region"],
             FLAG + " requires a fused sum over a non-final axis")


def main():
    driver, root, sdk = scalar.producer("mapped-input")
    check(FLAG in b1.cmd([driver, "--help"]), "missing mapped order option")
    source = ordinary(driver, root, sdk)
    chains(driver, root, sdk)
    # Only the middle-axis fold can change in this mixed rank-eight
    # region. Require the complete output oracle and exact bound site.
    high = root / "rank-eight"
    high.mkdir()
    _, output, record = map_chain.rank_eight(driver, high, sdk, [*map_chain.FLAGS, FLAG])
    inspect(output, record, {34: (4, range(8))}, rank=8)
    shared_recipe(driver, root)
    refusals(driver, root, source)
    print("Mapped sum input-order tests passed")


if __name__ == "__main__":
    main()
