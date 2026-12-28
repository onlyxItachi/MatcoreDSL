#!/usr/bin/env python3
"""Compare weighted estimates, elementwise round-trip loss and physical tensor lifetimes."""
import os
from pathlib import Path

import map_pair
import map_sum
import retirement
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
# Independently numbered arithmetic sites, including each terminal fold.
RUNS = (range(5, 8), range(10, 13), range(18, 22), range(24, 32))
RETIRED = "8:7,13:12,16:15,22:21,31:1,31:2"


def inspect(output, policy, library):
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    fused = policy == "fuse-map-chain"
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0].splitlines()
    guards = ",".join(str(f) for run in RUNS for f in run[:-1]) if fused else None
    check(record["optimization"] == policy and "optimization=" + policy in prefix and
          record.get("fused_map_frontiers") == guards and
          (not fused or "fused_map_frontiers=" + guards in prefix), "wrong map policy or guards")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key+"_name"], record[key+"_sha256"]
        check(name not in stages and key+"_name="+name in prefix and key+"_sha256="+digest in prefix
              and b1.sha(bundle / name) == digest, "unbound stage " + name)
        stages[name] = digest
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    check(record["llvm_sha256"] == stages["math.ll"] and "tensor.ll.manifest" in stages and
          ("tensor.ll.fused.mlir" in stages) == ("fused_sha256" in manifest) == fused,
          "wrong tensor handoff")
    for field, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                          ("fused", ".fused.mlir"), ("scheduled", ".scheduled.mlir"), ("llvm", "")):
        if fused or field != "fused":
            check(stages["tensor.ll" + suffix] == manifest[field + "_sha256"], "stale " + field)
    sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    expected = [run[-1] for run in RUNS] if fused else [f for run in RUNS for f in run]
    check(sorted(row.split()[0] for row in sites) == sorted(f"frontier={f}" for f in expected),
          f"missing arithmetic site or materialized guard: {sites}")
    if fused:
        sig = {7: f"{map_pair.signature(3, 4, 2)}_pre1_args32",
               12: f"{map_pair.signature(3, 4, 2)}_pre1_args43",
               21: f"{map_sum.mapped(3, 2, 1)}_pre34_args10",
               31: f"{map_sum.mapped(3, 2)}_pre342334_args223410"}
        check(sorted(sites) == sorted(f"frontier={f} signature={v}" for f, v in sig.items()),
              f"wrong ordered operand recipe: {sites}")
        for suffix in ("fused", "scheduled"):
            stage = (bundle / f"tensor.ll.{suffix}.mlir").read_text()
            check(not any(token in stage for token in ("tensor<", "memref.alloc", "memref.copy")),
                  "unexpected intermediate storage in " + suffix)
    retirement.control_edges(output, record, 33, RETIRED if fused else "", shared=library)
    map_pair.check_link(output, record, bundle, fused, library)
    return record


def repeated_root(driver, root):
    # The two initial operands are the very same SSA value. Later references
    # canonicalize to X; do not duplicate the retirement or commute X/P.
    src, exe = root / "self.mdsl", root / "self"
    src.write_text(scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X, V Out) noexcept {
  auto x=m::read(X,3);
  auto p=m::mul(x,x,m::Numerics::strict_f32);
  auto q=m::sub(x,p,m::Numerics::strict_f32);
  auto r=m::div(x,q,m::Numerics::strict_f32);
  m::publish(r,Out);
  return m::complete();
}
int main() {
  float x[]={2,-3,0.5f};
  auto r=pipeline({x,{3},3},{x,{3},3,m::Access::read_write});
  return !r || r.completed_frontier()!=6 || x[0]!=-1 || x[1]!=0.25f || x[2]!=2;
}
""")
    b1.cmd([driver, src, *scalar.FLAGS, "--optimization", "fuse-map-chain",
            "--retire-temporaries", "-o", exe])
    b1.cmd([exe])
    rec = reuse.checked_binding(exe)
    # The one source dies at 4; the terminal is still needed by the
    # last publication, so scope exit owns its destruction.
    retirement.control_edges(exe, rec, 5, "4:1")
    spec = f"{map_pair.signature(1, 3, 4)}_pre2_args33"
    sites = Path(str(exe) + ".mdslc-private") / "tensor.ll.sites.txt"
    check(sites.read_text().splitlines() == [f"frontier=4 signature={spec}"], "root tie break")


def main():
    driver, root, sdk = scalar.producer("root-maps")
    source = reuse.comparison_source(root, "root_maps.mdsl")
    text = (scalar.HERE / source.name).read_text()
    if sdk:
        declarations, region = text.split("MATCORE_REGION ")
        (source.parent / "roots.h").write_text(declarations)
        text = '#include "roots.h"\nMATCORE_REGION ' + region
    caller = ""
    for key, token in (("mapLine", "auto total ="), ("lossLine", "m::publish(sum,")):
        line = next(i for i, row in enumerate(text.splitlines(), 1) if token in row)
        caller += f"constexpr unsigned {key} = {line};\n"
    caller += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "root_maps.cpp").read_text()
    source.write_text(text if sdk else text + caller)
    if sdk:
        cpp = source.parent / "caller.cpp"
        cpp.write_text('#include "roots.h"\n' + caller)
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20",
                 "-O2", "-fno-fast-math", "-ffp-contract=off", "-I", sdk / "include"]
        if b1.producer_sanitized(b1.cmd([driver, "--version"])):
            clang.append("-fsanitize=address,undefined")
        obj = root / "caller.o"
        b1.cmd([*clang, "-c", cpp, "-o", obj])

    records = []
    for policy in ("none", "fuse-map-chain"):
        dest = root / policy
        dest.mkdir()
        exe = dest / "app"
        output = dest / "libroots.so" if sdk else exe
        flags = [*scalar.FLAGS, "--optimization", policy]
        if sdk:
            flags.append("--shared-region")
        if policy != "none":
            flags.append("--retire-temporaries")
        b1.cmd([driver, source, *flags, "-o", output])
        if sdk:
            b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", dest, "-o", exe])
            shared.check_owners(exe, sdk, [output])
        check(b1.cmd([exe]) == "root maps passed\n", policy + " root map oracle")
        records.append(inspect(output, policy, bool(sdk)))
    fresh, fused = records
    check(fresh["source_context_sha256"] == fused["source_context_sha256"] and
          fresh["binding_sha256"] != fused["binding_sha256"], "source drift or policy collision")
    if not sdk:
        repeated_root(driver, root)
    print("Strict root map tests passed")


if __name__ == "__main__":
    main()
