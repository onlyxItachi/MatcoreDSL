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
OPT = ["--optimization", "fuse-map-chain"]
FLAGS = [*scalar.FLAGS, *OPT]
ADD, MUL, SUB, DIV = range(1, 5)
FRESH = {5: SUB, 6: MUL, 7: ADD, 10: DIV, 11: ADD, 13: ADD, 14: SUB,
         16: MUL, 17: DIV, 19: SUB, 20: ADD}
PAIRS = {5: (SUB, MUL, "PP"), 10: (DIV, ADD, "PP"), 13: (ADD, SUB, "PP"),
         16: (MUL, DIV, "PP"), 19: (SUB, ADD, "PP")}
RETIRED = "8:7,14:6,14:11,15:14,18:17,20:1,20:2,21:20"


def signature(rank, first, second=None, order="PP"):
    ranks = rank << 8 | rank << 16
    if second is None:
        return ranks | first
    spec = ranks | 22 | second << 24 | first << 32
    if order == "PP":
        return spec
    tag = {"PX": 1, "PY": 2, "XP": 3, "YP": 4, "PS": 5}[order]
    return f"{spec}_args{tag}"


def check_fusion(bundle, rank, pairs, recipes):
    before = (bundle / "tensor.ll.structured.mlir").read_text()
    after = (bundle / "tensor.ll.fused.mlir").read_text()
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    check(before.count("linalg.generic") == len(recipes) + len(set(pairs.values())) and
          "tensor<" in before and after.count("linalg.generic") == len(recipes) and
          not any(k in after for k in ("tensor<", "memref.alloc", "memref.copy", "linalg.fill")),
          "not a direct single destination per recipe")
    names = {ADD: "addf", MUL: "mulf", SUB: "subf", DIV: "divf"}
    for p, q, order in set(pairs.values()):
        sym = "__mdsl_tensor_body_" + str(signature(rank, p, q, order))
        body = re.search(r"func.func @" + sym + r"\(.*?\n  \}", loops, re.S)
        check(body and body[0].count("scf.for ") == rank and body[0].count("memref.store ") == 1,
              "wrong loop nest for " + sym)
        # Follow SSA rather than just counting opcodes. A second producer
        # evaluation, wrong root or a read of the destination must fail.
        ops = re.findall(r"(%\w+) = arith\.(\w+f) (%\w+), (%\w+) : f32", body[0])
        loads = dict(re.findall(r"(%\w+) = memref.load (%\w+)\[", body[0]))
        check(len(ops) == len(loads) == 2 and ops[0][1] == names[p] and
              [loads.get(a) for a in ops[0][2:]] == ["%arg0", "%arg1"] and
              f"memref.store {ops[1][0]}, %arg2[" in body[0], "wrong strict SSA for " + sym)
        values = {"P": ops[0][0], "X": ops[0][2], "Y": ops[0][3], "S": "%arg3"}
        check(ops[1][1:] == (names[q], values[order[0]], values[order[1]]), "wrong inputs for " + sym)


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
    policy = OPT[1] if pairs else "none"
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
    inspect(exe, 1, {3: ADD, 4: MUL}, {3: (ADD, MUL, "PP")}, 5)

    def deny(path, args, reason="fuse-map-chain requires"):
        bad = root / "refused"
        b1.cmd([driver, path, *args, "-o", bad], refuse=reason)
        check(not bad.exists() and not Path(str(bad) + ".mdslc-private").exists(), "published refusal")

    for label, old, new in (
        ("left", "mul(p,p", "mul(p,z"),
        ("right", "mul(p,p", "mul(z,p"),
        ("scalar", "add(x,y", "add(x,scale"),
        ("effect", "  auto q=", "  m::observe(X);\n  auto q="),
        ("extent", "  return m::", "  auto d=m::extent(p,0);\n  auto late=m::read(Y,d);\n  return m::"),
        ("mask", "  return m::", "  auto z=m::select_cmp<m::Predicate::less>(x,y,q,p,m::Numerics::strict_f32);\n  return m::"),
        ("escape", "  return m::", "  m::publish(p,Out);\n  return m::"),
    ):
        bad = root / (label + ".mdsl")
        check(source.count(old) == 1, "ambiguous source mutation")
        case = source.replace(old, new)
        if label in ("left", "right"):
            # Same descriptor as X, but neither root value: a third SSA input.
            case = case.replace("  auto p=", "  auto z=m::read(X,n);\n  auto p=")
        bad.write_text(case)
        if label in ("extent", "mask", "escape"):
            token = {"extent": "m::read(Y,d)", "mask": "m::select_cmp", "escape": "m::publish(p"}[label]
            line, column = next((i, s.index(token) + 1) for i, s in enumerate(case.splitlines(), 1) if token in s)
            kind = " (read extent)" if label == "extent" else ""
            reason = f"map at frontier 3 is still needed at frontier 6{kind} at {bad}:{line}:{column}"
            deny(bad, FLAGS, "fuse-map-chain requires.*" + re.escape(reason) + r"(?!\d)")
        else:
            deny(bad, FLAGS)
        if label == "escape":
            # A missed edge is not an error if a later run is legal. Use
            # the suffix to publish the result expected by the same main.
            tail = root / "suffix.mdsl"
            later = root / "suffix"
            tail.write_text(case.replace("  return m::", """  auto s=m::add(x,y,m::Numerics::strict_f32);
  auto t=m::mul(s,s,m::Numerics::strict_f32);
  m::publish(t,Out);
  return m::"""))
            b1.cmd([driver, tail, *FLAGS, "-o", later])
            b1.cmd([later])
            inspect(later, 1, {3: ADD, 4: MUL, 7: ADD, 8: MUL}, {7: (ADD, MUL, "PP")}, 9)
    for args in (["--region", "pipeline", *OPT], [*FLAGS, "-c"], [*FLAGS, "--native-shims", "optimized"],
                 [*scalar.FLAGS[:-1], "generated-strict-avx2", *OPT], [*FLAGS, "--gemm-output-tiles", "2,3"]):
        deny(path, args, "fuse-map-chain requires --pipeline")
    deny(path, [*FLAGS, "--optimization", "fuse-map-sum"], "duplicate --optimization")
    deny(path, [*scalar.FLAGS, "--optimization", "fuse-map-pair"], "unknown region optimization: fuse-map-pair")


def ordered_pairs(driver, root):
    # The same opcode pair and rank, but five distinct ordered recipes.
    # Publishing over X after each pair must not change its original value.
    source, exe = root / "ordered.mdsl", root / "ordered"
    text = scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X, V Y, V Out, float scale) noexcept {
  auto x=m::read(X,1);
  auto y=m::read(Y,1);
"""
    pairs = {3: (SUB, SUB, "PX"), 7: (SUB, SUB, "PY"), 11: (SUB, SUB, "XP"),
             15: (SUB, SUB, "YP"), 19: (SUB, SUB, "PS")}
    for f, (_, _, order) in pairs.items():
        args = {"P": f"p{f}", "X": "x", "Y": "y", "S": "scale"}
        lhs, rhs = (args[k] for k in order)
        text += f"""  auto p{f}=m::sub(x,y,m::Numerics::strict_f32);
  auto q{f}=m::sub({lhs},{rhs},m::Numerics::strict_f32);
  m::publish(q{f},Out);
  m::observe(Out);
"""
    source.write_text(text + """  return m::complete();
}
int main() {
  float x=11, y=3;
  auto r=pipeline({&x,{1},1},{&y,{1},1},{&x,{1},1,m::Access::read_write},2.F);
  if (!r || r.completed_frontier()!=23 || r.publication_count()!=5 ||
      r.observation_count()!=5 || x!=6 || y!=3) return 1;
  constexpr float expected[]={-3,5,3,-5,6};
  for (unsigned i=0; i<5; ++i) {
    auto o=r.observation(i);
    if (!o.valid() || o.rank()!=1 || o.extent(0)!=1 || o.data()[0]!=expected[i]) return 2;
  }
}
""")
    b1.cmd([driver, source, *FLAGS, "-o", exe])
    b1.cmd([exe])
    inspect(exe, 1, {f+i: SUB for f in pairs for i in (0, 1)}, pairs, 22)


def repeated_chain(driver, root):
    source, exe = root / "pair-chain.mdsl", root / "pair-chain"
    source.write_text("""#include <matcore/region.h>
namespace m = matcore::mdsl;
using M = m::tensor_view<float,2>;
using S = m::tensor_view<float,0>;
MATCORE_REGION m::Result pipeline(M X, M Y, M Early, M Squares, S Out, m::Shape k) noexcept {
  auto x = m::read(X,2,3);
  auto y = m::read(Y,2,k);
  auto z = m::read(Y,2,k);
  m::publish(x,Early);
  auto p = m::sub(x,y,m::Numerics::strict_f32);
  auto q = m::mul(p,p,m::Numerics::strict_f32);
  // Another read of Y is not a root of the first pair.
  auto r = m::sub(q,z,m::Numerics::strict_f32);
  auto s = m::mul(r,r,m::Numerics::strict_f32);
  auto rows = m::sum_axis<1>(s,m::Numerics::strict_f32);
  auto total = m::sum(rows,m::Numerics::strict_f32);
  m::publish(s,Squares);
  m::publish(total,Out);
  return m::complete();
}
int main() {
  float x[] = {64,1,1,3,0,5}, y[] = {0,0,0,1,2,3}, squares[6] = {}, total = -1;
  const auto rw = m::Access::read_write;
  auto result = pipeline({x,{2,3},6}, {y,{2,3},6}, {y,{2,3},6,rw},
                         {squares,{2,3},6,rw}, {&total,1,rw}, 3);
  // Both pairs need the original Y. The second reads Q, not X.
  // S = [2^24,1,1; 9,4,1]. Both unit additions round back to 2^24.
  constexpr float expected[] = {16777216,1,1,9,4,1};
  for (unsigned i = 0; i < 6; ++i) if (y[i] != x[i] || squares[i] != expected[i]) return 1;
  return !result || result.completed_frontier()!=13 || result.publication_count()!=3 ||
         total != 16777230.F;
}
""")
    b1.cmd([driver, source, *FLAGS, "--retire-temporaries", "-o", exe])
    b1.cmd([exe])
    record = reuse.checked_binding(exe)
    check(record["optimization"] == OPT[1] and record["fused_map_frontiers"] == "5,7",
          "wrong back-to-back map producers")
    # Q and Z stay live through 8, S through its late publication at 11.
    retirement.control_edges(exe, record, 12, "6:1,6:2,8:3,8:6,10:9,11:8")
    bundle = Path(str(exe) + ".mdslc-private")
    pair = signature(2, SUB, MUL)
    sites = {6: pair, 8: pair, 9: 6 | 2 << 8 | 1 << 24, 10: 5 | 1 << 8}
    check(sorted((bundle / "tensor.ll.sites.txt").read_text().splitlines()) ==
          sorted(f"frontier={f} signature={s}" for f, s in sites.items()), "wrong mixed-rank recipes")
    control = (bundle / "region.executable.mlir").read_text()
    linked = (bundle / "math.ll").read_text()
    check(control.count(f"call @__mdsl_native_checked_tensor_{pair}(") == 2 and
          record["llvm_sha256"] == b1.sha(bundle / "math.ll") and
          linked.count(f"call void @__mdsl_tensor_body_{pair}(") == 1,
          "expected two source sites sharing one fused body")
    # Equal Y snapshots have distinct SSA identities. Check both guards
    # and both invocations since numerical results cannot distinguish them.
    ir = (bundle / "region.control.ll").read_text()
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", ir)
    check(len(handles) == 6, "wrong read, pair or row result count")
    x, y, z, q, _, _ = handles
    for f, left, right in ((5, x, y), (7, q, z)):
        args = f"ptr {left}, ptr {right}"
        check(f", i64 {f}, i64 {signature(2, SUB)}, {args})" in ir and
              re.search(rf"call ptr @__mdsl_native_tensor_{pair}\(ptr %[^,]+, i64 {f+1}, {args}, ptr ", ir),
              f"wrong snapshot or deferred inputs at {f}")
    check_link(exe, record, bundle, True, False)


def main():
    driver, root, sdk = scalar.producer("map-pair")
    source = reuse.comparison_source(root, "pairs.mdsl")
    text = (scalar.HERE / "map_pair.mdsl").read_text()
    if sdk:
        declarations, region = text.split("MATCORE_REGION ")
        (source.parent / "pairs.h").write_text(declarations)
        text = '#include "pairs.h"\nMATCORE_REGION ' + region
    oracle = ""
    for key, token in (("readYLine", "auto y ="), ("mapLine", "auto delta ="),
                       ("lateLine", "m::publish(signedDiff,")):
        line = next(i for i, t in enumerate(text.splitlines(), 1) if token in t)
        oracle += f"constexpr unsigned {key} = {line};\n"
    oracle += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "map_pair.cpp").read_text()
    source.write_text(text if sdk else text + oracle)
    if sdk:
        caller = source.parent / "caller.cpp"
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
        ordered_pairs(driver, root)
        repeated_chain(driver, root)
    print("Strict adjacent map-pair tests passed")


if __name__ == "__main__":
    main()
