#!/usr/bin/env python3
"""Source-bound map/sum fusion, strict oracles, stage bytes and callable ELF edges."""
import os
from pathlib import Path
import re

import scalar
import reuse

b1 = scalar.b1
OPT = ["--optimization", "fuse-map-sum"]
FLAGS = [*scalar.FLAGS, *OPT]


def mapped(rank, op, axis=None):
    return (20 if axis is None else 21) | rank << 8 | rank << 16 | (axis or 0) << 24 | op << 32


def inspect(output, expected, sdk, *, shared=False):
    check = b1.require
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    check(record["optimization"] == "fuse-map-sum" and
          record["fused_map_frontiers"] == ",".join(str(i-1) for i in sorted(expected)) and
          "reuse_lhs_frontiers" not in record and "projected_broadcast_frontiers" not in record,
          "unrequested storage relation")
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    check("\nfused_map_frontiers=" + record["fused_map_frontiers"] + "\n" in prefix,
          "unbound guard sites")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key + "_name"], record[key + "_sha256"]
        check(name not in stages and b1.sha(bundle / name) == digest and
              f"\n{key}_name={name}\n{key}_sha256={digest}" in prefix, "unbound stage " + name)
        stages[name] = digest
    check({"tensor.ll", "tensor.ll.manifest", "tensor.ll.sites.txt", "tensor.ll.structured.mlir",
           "tensor.ll.fused.mlir", "tensor.ll.scheduled.mlir", "region.executable.mlir",
           "region.control.ll", "math.ll"} <= set(stages), "missing fused stage")
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    for stage, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                          ("fused", ".fused.mlir"), ("scheduled", ".scheduled.mlir"), ("llvm", "")):
        check(stages["tensor.ll" + suffix] == manifest[stage + "_sha256"], "stale " + stage)
    check(record["llvm_sha256"] == stages["math.ll"] and
          record["object_sha256"] == b1.sha(bundle / "math.o"), "stale linked math or object")
    before = (bundle / "tensor.ll.structured.mlir").read_text()
    after = (bundle / "tensor.ll.fused.mlir").read_text()
    pairs = len(set(expected.values()))
    check(before.count("linalg.generic") == pairs * 2 and "tensor<" in before and
          after.count("linalg.generic") == pairs and after.count("linalg.fill") == pairs and
          not any(tok in after for tok in ("tensor<", "memref.alloc", "memref.copy")),
          "not a direct folded destination")
    sites = {}
    control = (bundle / "region.executable.mlir").read_text()
    ir = (bundle / "tensor.ll").read_text()
    linked_ir = (bundle / "math.ll").read_text()
    for line in (bundle / "tensor.ll.sites.txt").read_text().splitlines():
        m = re.fullmatch(r"frontier=(\d+) signature=(\d+)", line)
        check(m and int(m[1]) not in sites, "non-fresh or duplicate sum signature")
        sites[int(m[1])] = int(m[2])
        check("call @__mdsl_native_checked_tensor_" + m[2] + "(" in control and
              "call void @__mdsl_tensor_body_" + m[2] + "(" in ir, "missing folded body " + m[2])
    check(expected == sites and control.count("call @__mdsl_native_check_map_v1(") == len(expected),
          f"incorrect producer retirement or math sites: {sites}")
    for spec in set(sites.values()):
        check(control.count(f"call @__mdsl_native_checked_tensor_{spec}(") == list(sites.values()).count(spec)
              and linked_ir.count(f"call void @__mdsl_tensor_body_{spec}(") == 1,
              f"issued recipe must have one body per distinct signature: {spec}")
    check(not re.search(r"\bf(?:muladd|ma)\b|\b(?:fast|reassoc|afn|contract|nnan|nsz|ninf|arcp)\b", ir),
          "unexpected numerical permission")
    host = b1.calls(b1.objdump(output))
    if shared:
        receipt = b1.fields(bundle / "shared-region.manifest")
        check(receipt["library_sha256"] == b1.sha(output) and
              receipt["source_candidate_sha256"] == record["dso_sha256"] and
              record["candidate_soname"] not in b1.needed(output), "stale or uncontained library")
        entries = [receipt["entry"]]
    else:
        entries = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
    imports = b1.reachable(host, entries)
    guards = [s.removesuffix("@plt") for s in imports if "SessionAbiV28checkMapE" in s]
    adapters = [s.removesuffix("@plt") for s in imports if "SessionAbiV212strictTensorE" in s]
    library = output if shared else bundle / record["candidate_soname"]
    check((shared or record["candidate_soname"] in b1.needed(output)) and
          b1.STOCK not in b1.needed(output), "wrong linked realization")
    obj = b1.objdump(library)
    linked = b1.calls(obj)
    leaf = "__matcore_strict_tensor_v2"
    check(guards and adapters and all(name in linked for name in guards + adapters) and
          leaf not in b1.reachable(linked, guards) and leaf in b1.reachable(linked, adapters),
          "guard or arithmetic dispatch not connected to the issued artifact")
    # Other linked leaves are unrelated to this transformation.
    selected = b1.reachable(linked, [leaf]) | {leaf}
    if record["address_sanitizer"] != "off":
        check({"__asan_report_load4", "__asan_report_store4"} <= {s.removesuffix("@plt") for s in selected},
              "uninstrumented mapped arithmetic")
    if sdk and not shared:
        loaded = b1.cmd(["ldd", output])
        for dep, directory in ((library.name, bundle), ("libmatcore_runtime.so.0", sdk)):
            found = re.search(r"^\s*" + re.escape(dep) + r" => (.+?) \(0x", loaded, re.M)
            check(found and Path(found[1]).resolve(strict=True).is_relative_to(directory), "wrong " + dep)
    owner = ""
    for line in obj.splitlines():
        match = re.fullmatch(r"[0-9a-f]+ <(.*)>:", line)
        if match:
            owner = match[1]
        elif owner in selected:
            check(not re.search(r"\bv?fn?m(?:add|sub)", line), "unexpected FMA: " + line)
    return record


def shared(driver, root, sdk, *, extra=()):
    # Two uses of one recipe, including a repeated argument. The first
    # publication may overwrite both inputs before the second pair runs.
    header = root / "products.h"
    header.write_text("""#pragma once
#include <matcore/region.h>
namespace m=matcore::mdsl;
using High=m::tensor_view<float,8>;
using S=m::tensor_view<float,0>;
m::Result pipeline(High,High,S,S,m::Shape) noexcept;
""")
    producer = root / "products.mdsl"
    producer.write_text("""#include "products.h"
MATCORE_REGION m::Result pipeline(High X,High Y,S U,S V,m::Shape k) noexcept {
  auto x=m::read(X,1,2,1,1,1,1,1,k);
  auto y=m::read(Y,1,2,1,1,1,1,1,k);
  auto sq=m::mul(x,x,m::Numerics::strict_f32);
  auto norm=m::sum(sq,m::Numerics::strict_f32);
  m::publish(norm,U);
  m::observe(U);
  auto pair=m::mul(y,x,m::Numerics::strict_f32);
  auto score=m::sum(pair,m::Numerics::strict_f32);
  m::publish(score,V);
  return m::complete();
}
""")
    lib = root / "libproducts.so"
    b1.cmd([driver, producer, *FLAGS, *extra, "--shared-region", "-o", lib])
    inspect(lib, {4: mapped(8, 2), 8: mapped(8, 2)}, sdk, shared=True)
    host = root / "products.cpp"
    host.write_text("""#include "products.h"
#include <initializer_list>
int main() {
  for (m::Shape k : {0,3}) for (m::Shape capacity : {0,1}) {
    float x[] = {1,2,3,4,5,6,7};
    High a{x,{1,2,1,1,1,1,1,k},2*k}, b{x+1,{1,2,1,1,1,1,1,k},2*k};
    const auto rw=m::Access::read_write;
    auto r=pipeline(a,b,{x+1,1,rw},{x+1,capacity,rw},k);
    if (x[0]!=1 || x[2]!=3 || x[6]!=7 || r.observation_count()!=1 ||
        r.observation(0).rank()!=0 || r.observation(0).data()[0]!=(k?91.F:0.F)) return 1;
    if (capacity) {
      if (!r || r.publication_count()!=2 || x[1]!=(k?112.F:0.F)) return 2;
    } else if (r || r.failed_frontier()!=9 || r.completed_frontier()!=8 ||
               r.completed_effect_frontier()!=6 || r.error()!=m::Error::insufficient_capacity ||
               r.publication_count()!=1 || x[1]!=(k?91.F:0.F)) return 3;
  }
}
""")
    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ.get("MDSLC_TEST_CXX", "/usr/bin/clang++-21"), "--no-default-config",
             "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", include]
    if b1.producer_sanitized(b1.cmd([driver, "--version"])):
        clang.append("-fsanitize=address,undefined")
    exe = root / "products"
    b1.cmd([*clang, host, lib, "-Xlinker", "-rpath", "-Xlinker", root, "-o", exe])
    loaded = b1.cmd(["ldd", exe])
    owner = re.search(r"libproducts\.so => (.+?) \(0x", loaded)
    b1.require(owner and Path(owner[1]).samefile(lib), "wrong shared producer")
    if sdk:
        runtime = re.search(r"libmatcore_runtime\.so\.0 => (.+?) \(0x", loaded)
        b1.require(runtime and Path(runtime[1]).resolve(strict=True).is_relative_to(sdk), "wrong SDK runtime")
    b1.cmd([exe])
    return lib


def oracle_source(root):
    text = (scalar.HERE / "map_sum.mdsl").read_text()
    for name, token in (("mapLine", "m::sub("), ("sumLine", "m::sum_axis<1>("),
                        ("dotLine", "m::publish(p, Dot)")):
        line = next(i for i, t in enumerate(text.splitlines(), 1) if token in t)
        text += f"constexpr unsigned {name} = {line};\n"
    source = root / "mapped.mdsl"
    source.write_text(text + (scalar.HERE / "strict_oracle.h").read_text() +
                      (scalar.HERE / "map_sum_oracle.h").read_text())
    return source


def main():
    driver, root, sdk = scalar.producer("map-sum")
    source = oracle_source(root)
    for policy, flags in (("reference", scalar.FLAGS), ("fused", FLAGS)):
        exe = root / policy
        b1.cmd([driver, source, *flags, "-o", exe])
        b1.require(b1.cmd([exe]) == "map sums passed\n", policy + " map-sum oracle")
    record = inspect(root / "fused", {5: mapped(3, 3, 1), 9: mapped(3, 4, 0),
                                      12: mapped(3, 2, 2), 15: mapped(3, 1), 18: mapped(3, 2)}, sdk)
    b1.require(record["binding_sha256"] != reuse.checked_binding(root / "reference")["binding_sha256"],
               "unfused and fused bindings identical")

    # An explicitly requested pair upgrades only this issued graph from
    # the older fixed-rank kit. A literal extent and a runtime parameter
    # can match. Even on empty inputs we must check the contracted extent.
    matrix = """#include <matcore/region.h>
namespace m=matcore::mdsl;
using M=m::tensor_view<float,2>;
using S=m::tensor_view<float,0>;
MATCORE_REGION m::Result pipeline(M X,M Y,S Out,m::Shape n,m::Shape k) noexcept {
  auto x=m::read(X,n,3);
  auto y=m::read(Y,n,k);
  auto p=m::mul(x,y,m::Numerics::strict_f32);
  auto q=m::sum(p,m::Numerics::strict_f32);
  m::publish(q,Out);
  return m::complete();
}
"""
    source = root / "matrix.mdsl"
    source.write_text(matrix + """
#include <initializer_list>
int main() {
  using m::Shape;
  for (Shape n=0;n<=2;n+=2) for (Shape k=3;k<=4;++k) {
    float x[]={1,2,3,4,5,6}, y[]={2,4,6,8,10,12,14,16};
    auto result=pipeline({x,{n,3},6},{y,{n,k},8},{x+1,1,m::Access::read_write},n,k);
    if (k==3) {
      if (!result || x[1]!=(n?182.F:0.F)) return 1;
    } else if (result || result.failed_frontier()!=3 || result.completed_frontier()!=2 ||
               result.error()!=m::Error::shape_mismatch || x[1]!=2.F) return 2;
  }
}
""")
    for label, flags in (("original", scalar.FLAGS), ("paired", FLAGS)):
        exe = root / label
        b1.cmd([driver, source, *flags, "-o", exe])
        b1.cmd([exe])
    inspect(root / "paired", {4: mapped(2, 2)}, sdk)
    shared(driver, root, sdk)
    # An actual previously admitted program must also work after the pass.
    path = scalar.HERE.parents[1] / "examples/experimental/attention_residuals.mdsl"
    exe = root / "attention"
    b1.cmd([driver, path, *FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "packed attention residuals passed\n", "packed result")
    b1.require(reuse.checked_binding(exe)["fused_map_frontiers"] == "4,22",
               "incorrect source-derived packed aggregation pairs")

    for label, old, new in (
        ("late", "  return", "  auto later=m::sum(p,m::Numerics::strict_f32);\n"
                             "  auto last=m::sum(p,m::Numerics::strict_f32);\n  return"),
        ("shape", "  return", "  auto later=m::reshape_like(x,p,m::Numerics::strict_f32);\n  return"),
        ("mask", "  return", "  auto later=m::select_cmp<m::Predicate::equal>(x,y,x,p,m::Numerics::strict_f32);\n  return"),
        ("effect", "  auto q=", "  m::observe(Y);\n  auto q="),
        ("max", "m::sum(", "m::max("),
        ("other", "m::sum(p", "m::sum(x"),
    ):
        rejected = root / (label + ".mdsl")
        case = matrix.replace(old, new)
        rejected.write_text(case)
        exe = root / label
        reason = "requires an adjacent sole-use"
        if label == "late":
            # Two uses survive the first sum. Report the first, not the last.
            line, col = next((i, s.index("m::sum") + 1) for i, s in enumerate(case.splitlines(), 1)
                             if "auto later=" in s)
            site = f"map at frontier 3 is still needed at frontier 6 at {rejected}:{line}:{col}"
            reason += ".*" + re.escape(site) + r"(?!\d)"
        b1.cmd([driver, rejected, *FLAGS, "-o", exe], refuse=reason)
        b1.require(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(),
                   "refused graph published output")
    for args in (["--region", "pipeline", *OPT], [*FLAGS, "-c"],
                 [*FLAGS, "--gemm-output-tiles", "4,5"], [*FLAGS, "--native-shims", "optimized"]):
        b1.cmd([driver, source, *args, "-o", root / "unsupported"], refuse="fuse-map-sum requires")
    print("Source-bound strict map/sum pairs passed")


if __name__ == "__main__":
    main()
