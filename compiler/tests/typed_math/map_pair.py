#!/usr/bin/env python3
"""Independent map-pair semantics, realized control, arithmetic and SDK ownership."""
import os
from pathlib import Path
import re

import retirement
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
OPT = ["--optimization", "fuse-map-pair"]
FLAGS = [*scalar.FLAGS, *OPT]
ADD, MUL, SUB, DIV = range(1, 5)
FRESH = {5: SUB, 6: MUL, 7: ADD, 10: DIV, 11: ADD, 13: ADD, 14: SUB,
         16: MUL, 17: DIV, 19: SUB, 20: ADD}
PAIRS = {5: (SUB, MUL), 10: (DIV, ADD), 13: (ADD, SUB), 16: (MUL, DIV), 19: (SUB, ADD)}
RETIRED = "7:6,8:7,14:11,15:14,18:17,20:1,20:2,21:20"


def signature(rank, first, second=None):
    ranks = rank << 8 | rank << 16
    return ranks | first if second is None else ranks | 22 | second << 24 | first << 32


def check_fusion(bundle, rank, pairs, recipes):
    before = (bundle / "tensor.ll.structured.mlir").read_text()
    after = (bundle / "tensor.ll.fused.mlir").read_text()
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    check(before.count("linalg.generic") == len(recipes) + len(set(pairs.values())) and
          "tensor<" in before and after.count("linalg.generic") == len(recipes) and
          not any(k in after for k in ("tensor<", "memref.alloc", "memref.copy", "linalg.fill")),
          "not a direct single destination per recipe")
    names = {ADD: "addf", MUL: "mulf", SUB: "subf", DIV: "divf"}
    for p, q in set(pairs.values()):
        sym = "__mdsl_tensor_body_" + str(signature(rank, p, q))
        body = re.search(r"func.func @" + sym + r"\(.*?\n  \}", loops, re.S)
        check(body and body[0].count("scf.for ") == rank and body[0].count("memref.store ") == 1,
              "wrong loop nest for " + sym)
        # Follow SSA rather than just counting opcodes. A second producer
        # evaluation or a read of the destination instead of z must fail.
        ops = re.findall(r"(%\w+) = arith\.(\w+f) (%\w+), (%\w+) : f32", body[0])
        loads = dict(re.findall(r"(%\w+) = memref.load (%\w+)\[", body[0]))
        check(len(ops) == 2 and ops[0][1] == names[p] and
              [loads.get(a) for a in ops[0][2:]] == ["%arg0", "%arg1"] and
              ops[1][1:] == (names[q], ops[0][0], ops[0][0]) and
              f"memref.store {ops[1][0]}, %arg2[" in body[0], "wrong strict SSA for " + sym)


def check_link(output, record, bundle, fused, library):
    host = b1.calls(b1.objdump(output))
    candidate = record["candidate_soname"]
    if library:
        receipt = b1.fields(bundle / "shared-region.manifest")
        check(receipt["library_sha256"] == b1.sha(output) and
              receipt["source_candidate_sha256"] == record["dso_sha256"], "wrong library receipt")
        entries = [receipt["entry"]]
        owner = host
    else:
        entries = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
        owner = b1.calls(b1.objdump(bundle / candidate))
    check(len(entries) == 1 and b1.STOCK not in b1.needed(output), "missing entry or stock dependency")
    called = b1.reachable(host, entries)
    guards = [n.removesuffix("@plt") for n in called if "SessionAbiV28checkMapE" in n]
    maps = [n.removesuffix("@plt") for n in called if "SessionAbiV212strictTensorE" in n]
    leaf = "__matcore_strict_tensor_v2"
    check(bool(guards) == fused and maps and all(n in owner for n in guards + maps) and
          not any("SessionAbiV213consumeTensorE" in n for n in called) and
          leaf not in b1.reachable(owner, guards) and leaf in b1.reachable(owner, maps),
          "wrong map guard or arithmetic dispatch")
    if record["address_sanitizer"] != "off":
        reached = {n.removesuffix("@plt") for n in b1.reachable(owner, [leaf])}
        check({"__asan_report_load4", "__asan_report_store4"} <= reached, "uninstrumented arithmetic")


def inspect(output, rank, fresh, pairs, count, *, library=False, retired=""):
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    policy = "fuse-map-pair" if pairs else "none"
    guards = ",".join(map(str, sorted(pairs)))
    check(record["optimization"] == policy and f"optimization={policy}" in prefix.splitlines() and
          record.get("fused_map_frontiers", "") == guards and
          (not guards or f"fused_map_frontiers={guards}" in prefix.splitlines()) and
          not {"reuse_lhs_frontiers", "projected_broadcast_frontiers"} & record.keys(),
          "unbound or incorrect storage policy")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key+"_name"], record[key+"_sha256"]
        check(name not in stages and b1.sha(bundle / name) == digest and
              f"\n{key}_name={name}\n{key}_sha256={digest}" in prefix, "unbound " + name)
        stages[name] = digest
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    check("tensor.ll.manifest" in stages and record["llvm_sha256"] == stages["math.ll"] and
          ("tensor.ll.fused.mlir" in stages) == ("fused_sha256" in manifest) == bool(pairs),
          "wrong fused stage or stale linked math")
    for key, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                        ("scheduled", ".scheduled.mlir"), ("llvm", ""), ("fused", ".fused.mlir")):
        if key != "fused" or pairs:
            check(stages["tensor.ll" + suffix] == manifest[key + "_sha256"], "stale " + key)

    # Independently enumerate every arithmetic site. A guard cannot have
    # a tensor recipe; no site may consume one of its inputs as the result.
    expected = {f: signature(rank, op) for f, op in fresh.items() if f not in pairs}
    for f, ops in pairs.items():
        expected[f+1] = signature(rank, *ops)
    sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(sorted(sites) == sorted(f"frontier={f} signature={s}" for f, s in expected.items()),
          f"wrong issued tensor sites: {sites}")
    control = (bundle / "region.executable.mlir").read_text()
    actual = re.findall(r"call @__mdsl_native_(check_map_v1|checked_tensor_\w+)\(", control)
    check(actual == ["check_map_v1" if f in pairs else f"checked_tensor_{expected[f]}"
                     for f in sorted(fresh)], "guards or consumers out of order")
    ir = (bundle / "tensor.ll").read_text()
    linked = (bundle / "math.ll").read_text()
    recipes = set(expected.values())
    for spec in recipes:
        token = f"call void @__mdsl_tensor_body_{spec}("
        check(ir.count(token) == linked.count(token) == 1, "wrong recipe count: " + token)
    check(not re.search(r"\bf(?:muladd|ma)\b|\b(?:fast|reassoc|afn|contract|nnan|nsz|ninf|arcp)\b", ir),
          "unexpected numerical permission")
    if pairs:
        check_fusion(bundle, rank, pairs, recipes)
    retirement.control_edges(output, record, count, retired, shared=library)
    check_link(output, record, bundle, bool(pairs), library)
    return record


def rank_one(driver, root):
    # Only add and multiply: the explicit request must select the general
    # kit even though this source can normally use a fixed vector kit.
    source = scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,V Out,float scale,m::Shape n) noexcept {
  auto x=m::read(X,n);
  auto y=m::read(Y,n);
  auto p=m::add(x,y,m::Numerics::strict_f32);
  auto q=m::mul(p,p,m::Numerics::strict_f32);
  m::publish(q,Out);
  return m::complete();
}
int main() {
  float x[]={-3,4,1}, y[]={2,1,5};
  auto result=pipeline({x,{3},3},{y,{3},3},{x,{3},3,m::Access::read_write},3.F,3);
  return !result || x[0]!=1 || x[1]!=25 || x[2]!=36;
}
"""
    path, exe = root / "vector.mdsl", root / "vector"
    path.write_text(source)
    b1.cmd([driver, path, *FLAGS, "-o", exe])
    b1.cmd([exe])
    inspect(exe, 1, {3: ADD, 4: MUL}, {3: (ADD, MUL)}, 5)

    def deny(path, args, reason="fuse-map-pair requires"):
        bad = root / "refused"
        b1.cmd([driver, path, *args, "-o", bad], refuse=reason)
        check(not bad.exists() and not Path(str(bad) + ".mdslc-private").exists(), "published refusal")

    for label, old, new in (
        ("left", "mul(p,p", "mul(p,x"),
        ("right", "mul(p,p", "mul(x,p"),
        ("scalar", "add(x,y", "add(x,scale"),
        ("effect", "  auto q=", "  m::observe(X);\n  auto q="),
        ("extent", "  return m::", "  auto d=m::extent(p,0);\n  auto late=m::read(Y,d);\n  return m::"),
        ("mask", "  return m::", "  auto z=m::select_cmp<m::Predicate::less>(x,y,q,p,m::Numerics::strict_f32);\n  return m::"),
        ("escape", "  return m::", "  m::publish(p,Out);\n  return m::"),
    ):
        bad = root / (label + ".mdsl")
        check(source.count(old) == 1, "ambiguous source mutation")
        bad.write_text(source.replace(old, new))
        deny(bad, FLAGS)
    for args in (["--region", "pipeline", *OPT], [*FLAGS, "-c"], [*FLAGS, "--native-shims", "optimized"],
                 [*scalar.FLAGS[:-1], "generated-strict-avx2", *OPT], [*FLAGS, "--gemm-output-tiles", "2,3"]):
        deny(path, args, "fuse-map-pair requires --pipeline")
    deny(path, [*FLAGS, "--optimization", "fuse-map-sum"], "duplicate --optimization")


def repeated_chain(driver, root):
    source, exe = root / "pair-chain.mdsl", root / "pair-chain"
    source.write_text("""#include <matcore/region.h>
namespace m = matcore::mdsl;
using M = m::tensor_view<float,2>;
using S = m::tensor_view<float,0>;
MATCORE_REGION m::Result pipeline(M X, M Y, M Early, S Out, m::Shape k) noexcept {
  auto x = m::read(X,2,3);
  auto y = m::read(Y,2,k);
  m::publish(x,Early);
  auto p = m::sub(x,y,m::Numerics::strict_f32);
  auto q = m::mul(p,p,m::Numerics::strict_f32);
  auto r = m::sub(q,y,m::Numerics::strict_f32);
  auto s = m::mul(r,r,m::Numerics::strict_f32);
  auto rows = m::sum_axis<1>(s,m::Numerics::strict_f32);
  auto total = m::sum(rows,m::Numerics::strict_f32);
  m::publish(total,Out);
  return m::complete();
}
int main() {
  float x[] = {64,1,1,3,0,5}, y[] = {0,0,0,1,2,3}, total = -1;
  const auto rw = m::Access::read_write;
  auto result = pipeline({x,{2,3},6}, {y,{2,3},6}, {y,{2,3},6,rw}, {&total,1,rw}, 3);
  // Both pairs need the original Y. The second reads Q, not X.
  // S = [2^24,1,1; 9,4,1]. Both unit additions round back to 2^24.
  for (unsigned i = 0; i < 6; ++i) if (y[i] != x[i]) return 1;
  return !result || result.completed_frontier()!=11 || result.publication_count()!=2 ||
         total != 16777230.F;
}
""")
    b1.cmd([driver, source, *FLAGS, "--retire-temporaries", "-o", exe])
    b1.cmd([exe])
    record = reuse.checked_binding(exe)
    check(record["optimization"] == "fuse-map-pair" and record["fused_map_frontiers"] == "4,6",
          "wrong back-to-back map producers")
    # At 6, Q's source use ends. Its realized use and Y's end at 7.
    retirement.control_edges(exe, record, 10, "5:1,7:2,7:5,8:7,9:8")
    bundle = Path(str(exe) + ".mdslc-private")
    pair = signature(2, SUB, MUL)
    sites = {5: pair, 7: pair, 8: 6 | 2 << 8 | 1 << 24, 9: 5 | 1 << 8}
    check(sorted((bundle / "tensor.ll.sites.txt").read_text().splitlines()) ==
          sorted(f"frontier={f} signature={s}" for f, s in sites.items()), "wrong mixed-rank recipes")
    control = (bundle / "region.executable.mlir").read_text()
    linked = (bundle / "math.ll").read_text()
    check(control.count(f"call @__mdsl_native_checked_tensor_{pair}(") == 2 and
          record["llvm_sha256"] == b1.sha(bundle / "math.ll") and
          linked.count(f"call void @__mdsl_tensor_body_{pair}(") == 1,
          "expected two source sites sharing one fused body")
    check_link(exe, record, bundle, True, False)


def main():
    driver, root, sdk = scalar.producer("map-pair")
    source = root / "pairs.mdsl"
    text = (scalar.HERE / "map_pair.mdsl").read_text()
    if sdk:
        declarations, region = text.split("MATCORE_REGION ")
        (root / "pairs.h").write_text(declarations)
        text = '#include "pairs.h"\nMATCORE_REGION ' + region
    oracle = ""
    for key, token in (("readYLine", "auto y ="), ("mapLine", "auto delta ="),
                       ("lateLine", "m::publish(signedDiff,")):
        line = next(i for i, t in enumerate(text.splitlines(), 1) if token in t)
        oracle += f"constexpr unsigned {key} = {line};\n"
    oracle += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "map_pair.cpp").read_text()
    source.write_text(text if sdk else text + oracle)
    if sdk:
        caller = root / "caller.cpp"
        caller.write_text('#include "pairs.h"\n' + oracle)
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20",
                 "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", sdk / "include"]
        if b1.producer_sanitized(b1.cmd([driver, "--version"])):
            clang.append("-fsanitize=address,undefined")
        obj = root / "caller.o"
        b1.cmd([*clang, "-c", caller, "-o", obj])

    records = []
    for policy, pairs in (("fresh", {}), ("fused", PAIRS)):
        dest = root / policy
        dest.mkdir()
        exe = dest / "app"
        output = dest / "libpairs.so" if sdk else exe
        flags = FLAGS if pairs else scalar.FLAGS
        retired = RETIRED if sdk and pairs else ""
        if sdk:
            flags = [*flags, "--shared-region"]
        if retired:
            flags.append("--retire-temporaries")
        b1.cmd([driver, source, *flags, "-o", output])
        if sdk:
            b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", dest, "-o", exe])
            shared.check_owners(exe, sdk, [output])
        check(b1.cmd([exe]) == "map pairs passed\n", policy + " map pair oracle")
        records.append(inspect(output, 8, FRESH, pairs, 22, library=bool(sdk), retired=retired))
    fresh, fused = records
    check(fresh["source_context_sha256"] == fused["source_context_sha256"] and
          fresh["binding_sha256"] != fused["binding_sha256"], "source drift or identical bindings")
    if not sdk:
        rank_one(driver, root)
        repeated_chain(driver, root)
    print("Strict adjacent map-pair tests passed")


if __name__ == "__main__":
    main()
