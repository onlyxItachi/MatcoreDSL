#!/usr/bin/env python3
"""One gain parameter and a late, aliased scalar snapshot in strict map chains."""
import os
from pathlib import Path
import re

import map_pair
import retirement
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
RUNS = (range(5, 8), range(11, 14), range(16, 21))
SCALAR_MAPS = {6, 12, 13, 17, 18}
RETIRED = "8:7,14:13,20:1,20:2,21:20"


def check_scalar_guard(output, record, bundle, fused, library):
    host = b1.calls(b1.objdump(output))
    entries = ([b1.fields(bundle / "shared-region.manifest")["entry"]] if library else
               [name for name in host if name.startswith("_Z8pipeline") and "." not in name])
    method = "checkScalarRhsMap"
    tag = f"SessionAbiV2{len(method)}{method}E"
    calls = [name for name in b1.reachable(host, entries) if tag in name]
    check(len(entries) == 1 and len(calls) == int(fused), "wrong reachable scalar guard")
    if not fused:
        return
    guard = calls[0].removesuffix("@plt")
    owner = host
    if not library:
        candidate = bundle / record["candidate_soname"]
        exports = b1.cmd(["nm", "-D", "--defined-only", "--format=posix", candidate])
        check(calls[0].endswith("@plt") and guard not in host and
              any(row.split()[0] == guard for row in exports.splitlines() if row.strip()),
              "scalar guard not imported from the issued runtime")
        owner = b1.calls(b1.objdump(candidate))
    check(guard in owner and "__matcore_strict_tensor_v2" not in b1.reachable(owner, [guard]),
          "missing owned scalar guard or guard dispatches arithmetic")


def inspect_loops(scheduled, sites):
    # Follow the rounded values, including the *same* scalar for both
    # centering and normalization. Obtain the body names from the receipt.
    for end, spec in sites.items():
        fn = re.search(r"func.func @__mdsl_tensor_body_" + spec + r"\(.*?\n  \}", scheduled, re.S)
        check(fn, f"missing scheduled body at {end}")
        body = fn[0]
        params = re.findall(r"(%\w+): f32", body.splitlines()[0])
        ops = re.findall(r"(%\w+) = arith\.(\w+f) (%\w+), (%\w+) : f32", body)
        loads = dict(re.findall(r"(%\w+) = memref.load (%\w+)\[", body))
        stores = re.findall(r"memref.store (%\w+), (%\w+)\[", body)
        fold = end == 20
        check(len(params) == 1 and len(ops) == (5 if fold else 3) and
              len(loads) == 2 + fold and len(stores) == 1 + fold and
              stores[-1][0] == ops[-1][0], f"extra storage or missing math at {end}")
        change, op, y, x = ops[0]
        scale = params[0]
        check(op == "subf" and y in loads and x in loads and
              len({loads[y], loads[x], stores[-1][1]}) == 3, "wrong change inputs or destination")
        if end == 7:
            check(ops[1][1:] == ("mulf", change, scale) and
                  ops[2][1:] == ("addf", x, ops[1][0]), "wrong gain update")
        else:
            check(ops[1][1:] == ("subf", change, scale) and
                  ops[2][1:] == ("divf", ops[1][0], scale), "wrong relative change")
        if fold:
            _, operation, accumulator, term = ops[4]
            check(ops[3][1:] == ("mulf", ops[2][0], ops[2][0]) and
                  operation == "addf" and term == ops[3][0] and
                  loads.get(accumulator) == stores[0][1] == stores[1][1], "wrong energy fold")


def inspect(output, policy, library):
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    fused = policy == "fuse-map-chain"
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0].splitlines()
    guards = [f for run in RUNS for f in run[:-1]] if fused else []
    expected = ",".join(map(str, guards)) if fused else None
    check(record["optimization"] == policy and "optimization=" + policy in prefix and
          record.get("fused_map_frontiers") == expected and
          (not fused or "fused_map_frontiers=" + expected in prefix) and
          not {"reuse_lhs_frontiers", "projected_broadcast_frontiers"} & record.keys(),
          "wrong or unbound map policy")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key + "_name"], record[key + "_sha256"]
        check(name not in stages and key + "_name=" + name in prefix and
              key + "_sha256=" + digest in prefix and b1.sha(bundle / name) == digest,
              "unbound stage " + name)
        stages[name] = digest
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    check(manifest["profile"] == "strict_f32" and record["llvm_sha256"] == stages["math.ll"]
          and "tensor.ll.manifest" in stages and
          ("tensor.ll.fused.mlir" in stages) == ("fused_sha256" in manifest) == fused,
          "wrong tensor handoff")
    for key, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                        ("scheduled", ".scheduled.mlir"), ("llvm", ""), ("fused", ".fused.mlir")):
        if fused or key != "fused":
            check(stages["tensor.ll" + suffix] == manifest[key + "_sha256"], "stale " + key)

    sites = {}
    for line in (bundle / "tensor.ll.sites.txt").read_text().splitlines():
        match = re.fullmatch(r"frontier=(\d+) signature=(\w+)", line)
        check(match and int(match[1]) not in sites, "malformed or duplicate site: " + line)
        sites[int(match[1])] = match[2]
    frontiers = [f for run in RUNS for f in run]
    check(sites.keys() == set(frontiers) - set(guards), f"wrong tensor sites: {sites}")
    control = (bundle / "region.control.ll").read_text()
    check(control.count(" = phi ptr ") == 2 + len(sites), "wrong number of issued tensor handles")
    snapshots = re.findall(r"(%[\w.$-]+) = load float,", control)
    check(len(snapshots) == 1, "missing or repeated nominal read")
    calls = re.findall(r"call (?:ptr|i32) @__mdsl_native_"
                       r"(check_(?:scalar_rhs_)?map_v1|tensor_\w+)\(([^)]*)\)", control)
    check(len(calls) == len(frontiers), "wrong number of map checks and issuances")
    gain = None
    for f, (callee, args) in zip(frontiers, calls):
        guard = "check_scalar_rhs_map_v1" if f in SCALAR_MAPS else "check_map_v1"
        target = guard if f in guards else "tensor_" + sites[f]
        check(callee == target and f", i64 {f}," in args, f"wrong ordered guard or terminal at {f}")
        values = re.findall(r"\bfloat (%[\w.$-]+)", args)
        if f == 6:
            gain = values
            check(len(gain) == 1 and gain != snapshots, "gain and nominal confused")
        expected_values = []
        if f in SCALAR_MAPS or (fused and f in sites):
            expected_values = gain if f < 10 else snapshots
        check(values == expected_values, f"wrong scalar SSA at {f}")

    ir = (bundle / "tensor.ll").read_text()
    linked = (bundle / "math.ll").read_text()
    for spec in set(sites.values()):
        token = "call void @__mdsl_tensor_body_" + spec + "("
        check(ir.count(token) == linked.count(token) == 1, "wrong linked recipe count: " + spec)
    check(not re.search(r"\bf(?:muladd|ma)\b|\b(?:fast|reassoc|afn|contract|nnan|nsz|ninf|arcp)\b", ir),
          "unexpected numerical permission")
    if fused:
        before = (bundle / "tensor.ll.structured.mlir").read_text()
        after = (bundle / "tensor.ll.fused.mlir").read_text()
        loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
        check(before.count("linalg.generic") == len(frontiers) and
              after.count("linalg.generic") == len(RUNS) and after.count("linalg.fill") == 1 and
              not any(k in after + loops for k in ("tensor<", "memref.alloc", "memref.copy")),
              "unexpected materialization")
        inspect_loops(loops, sites)
    retirement.control_edges(output, record, 22, RETIRED if fused else "", shared=library)
    map_pair.check_link(output, record, bundle, fused, library)
    check_scalar_guard(output, record, bundle, fused, library)
    return record


def inspect_split(output, last):
    # q must be materialized for a barrier or a later use. The scalar
    # remains a terminal operand, not a guard or a second dense root.
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    check(record["optimization"] == "fuse-map-chain" and record["fused_map_frontiers"] == "3" and
          not {"reuse_lhs_frontiers", "projected_broadcast_frontiers"} & record.keys(),
          "wrong scalar prefix")
    pair = f"{map_pair.signature(1, 3, 2)}_args5"
    div = 4 | 1 << 8  # rank-one tensor divided by scalar SSA
    sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(sorted(sites) == [f"frontier=4 signature={pair}", f"frontier={last} signature={div}"],
          f"wrong split scalar sites: {sites}")
    control = (bundle / "region.control.ll").read_text()
    calls = re.findall(r"call (?:ptr|i32) @__mdsl_native_"
                       r"(check_(?:scalar_rhs_)?map_v1|tensor_\w+)\(ptr [^,]+, i64 (\d+), ([^)]*)\)", control)
    check([(name, int(f)) for name, f, _ in calls] ==
          [("check_map_v1", 3), ("tensor_" + pair, 4), (f"tensor_{div}", last)],
          "wrong scalar split guard or terminal")
    gain = re.findall(r"\bfloat (%[\w.$-]+)", calls[1][2])
    check(len(gain) == 1 and re.findall(r"\bfloat (%[\w.$-]+)", calls[2][2]) == gain,
          "split terminals must use the same scalar SSA")
    retirement.control_edges(output, record, 7, "")
    map_pair.check_link(output, record, bundle, True, False)
    check_scalar_guard(output, record, bundle, False, False)


def boundaries(driver, root):
    text = scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,V Out,float gain,float bias) noexcept {
  auto x=m::read(X,3);
  auto y=m::read(Y,3);
  auto p=m::sub(x,y,m::Numerics::strict_f32);
  auto q=m::mul(p,gain,m::Numerics::strict_f32);
  auto r=m::div(q,gain,m::Numerics::strict_f32);
  m::publish(r,Out);
  return m::complete();
}
int main() { return 0; }
"""
    for label, old, new in (
        ("distinct", "div(q,gain", "div(q,bias"),
        ("snapshots", "div(q,gain", "div(q,bias"),
        ("root", "sub(x,y", "sub(x,gain"),
        ("barrier", "  auto q=", "  m::observe(Y);\n  auto q="),
        ("publish", "  return m::", "  m::publish(p,Out);\n  return m::"),
        ("dimension", "  return m::", "  auto n=m::extent(p,0);\n  auto late=m::read(X,n);\n  return m::"),
    ):
        source, output = root / (label + ".mdsl"), root / label
        check(text.count(old) == 1, "ambiguous source mutation")
        case = text.replace(old, new)
        if label == "snapshots":
            # Same descriptor, two distinct scalar SSA definitions.
            case = case.replace("float gain,float bias", "S Scale").replace(
                "  auto p=", "  auto gain=m::read(Scale);\n  auto bias=m::read(Scale);\n  auto p=")
        source.write_text(case)
        reason = "requires"
        if label in ("distinct", "snapshots"):
            token = "m::div(q,bias"
            check(case.count(token) == 1, "ambiguous second scalar use")
            line, col = next((i, s.index(token)+1) for i, s in enumerate(case.splitlines(), 1) if token in s)
            reason = "supports at most one distinct scalar SSA operand per run at " + re.escape(
                f"{source}:{line}:{col}") + r"(?!\d)"
        b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "fuse-map-chain", "-o", output],
               refuse="fuse-map-chain " + reason)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "published refused source: " + label)

    for label, old, new, last in (
        ("observe", "  auto r=", "  m::observe(Y);\n  auto r=", 6),
        ("escape", "  return m::", "  m::publish(q,Out);\n  return m::", 5),
        ("extent", "  return m::", "  auto n=m::extent(q,0);\n  auto late=m::read(X,n);\n  return m::", 5),
    ):
        source, output = root / (label + ".mdsl"), root / label
        check(text.count(old) == 1, "ambiguous source mutation")
        case = text.replace(old, new)
        source.write_text(case.replace("int main() { return 0; }", """int main() {
  float x[]={3,2,0}, y[]={1,3,0};
  auto r=pipeline({x,{3},3},{y,{3},3},{x,{3},3,m::Access::read_write},2.F,4.F);
  return !r || r.completed_frontier()!=8 || x[0]!=%d || x[1]!=%d || x[2]!=0;
}""" % ((4, -2) if label == "escape" else (2, -1))))
        b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "fuse-map-chain", "-o", output])
        b1.cmd([output])
        inspect_split(output, last)


def shared_scalar(driver, root):
    # Two full sums have one shape and recipe, not one captured value.
    # Site 14 uses a scalar only in the terminal, requiring no scalar guard.
    src, exe = root / "parameters.mdsl", root / "parameters"
    src.write_text(scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,float gain,S A,S B,V C) noexcept {
  auto x=m::read(X,2);
  auto y=m::read(Y,2);
  auto gain2=m::mul(gain,gain,m::Numerics::strict_f32);
  auto p=m::sub(x,y,m::Numerics::strict_f32);
  auto first=m::mul(p,gain,m::Numerics::strict_f32);
  auto a=m::sum(first,m::Numerics::strict_f32);
  m::publish(a,A);
  auto q=m::sub(x,y,m::Numerics::strict_f32);
  auto second=m::mul(q,gain2,m::Numerics::strict_f32);
  auto b=m::sum(second,m::Numerics::strict_f32);
  m::publish(b,B);
  auto t=m::sub(x,y,m::Numerics::strict_f32);
  auto sq=m::mul(t,t,m::Numerics::strict_f32);
  auto c=m::div(sq,gain,m::Numerics::strict_f32);
  m::publish(c,C);
  return m::complete();
}
int main() {
  float x[]={5,3}, y[]={3,2}, a=-1, b=-1;
  constexpr auto rw=m::Access::read_write;
  auto r=pipeline({x,{2},2},{y,{2},2},2.0f,{&a,1,rw},{&b,1,rw},{x,{2},2,rw});
  return !r || r.completed_frontier()!=16 || a!=6 || b!=12 || x[0]!=2 || x[1]!=0.5f;
}
""")
    b1.cmd([driver, src, *scalar.FLAGS, "--optimization", "fuse-map-chain", "-o", exe])
    b1.cmd([exe])
    record = reuse.checked_binding(exe)
    check(record["fused_map_frontiers"] == "4,5,8,9,12,13", "unexpected shared map guards")
    bundle = Path(str(exe) + ".mdslc-private")
    sites = dict(re.findall(r"frontier=(\d+) signature=(\w+)", (bundle / "tensor.ll.sites.txt").read_text()))
    check(sites.keys() == {"6", "10", "14"} and sites["6"] == sites["10"] != sites["14"],
          "scalar parameter identity was confused with recipe identity")
    token = "func.func @__mdsl_tensor_body_" + sites["6"] + "("
    check((bundle / "tensor.ll.scheduled.mlir").read_text().count(token) == 1, "duplicate sum body")


def main():
    driver, root, sdk = scalar.producer("scalar-chain")
    source = reuse.comparison_source(root, "scalar_chain.mdsl")
    text = (scalar.HERE / source.name).read_text()
    if sdk:
        declarations, region = text.split("MATCORE_REGION ")
        (source.parent / "scalar_chain.h").write_text(declarations)
        text = '#include "scalar_chain.h"\nMATCORE_REGION ' + region
    caller = ""
    for key, token in (("changeLine", "auto change ="), ("nominalLine", "auto nominal ="),
                       ("energyLine", "m::publish(energy,")):
        line = next(i for i, row in enumerate(text.splitlines(), 1) if token in row)
        caller += f"constexpr unsigned {key} = {line};\n"
    caller += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "scalar_chain.cpp").read_text()
    source.write_text(text if sdk else text + caller)
    if sdk:
        cpp = source.parent / "caller.cpp"
        cpp.write_text('#include "scalar_chain.h"\n' + caller)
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
        output = dest / "libscalar_chain.so" if sdk else exe
        flags = [*scalar.FLAGS, "--optimization", policy]
        if sdk:
            flags.append("--shared-region")
        if policy != "none":
            flags.append("--retire-temporaries")
        b1.cmd([driver, source, *flags, "-o", output])
        if sdk:
            b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", dest, "-o", exe])
            shared.check_owners(exe, sdk, [output])
        check(b1.cmd([exe]) == "scalar chains passed\n", policy + " scalar chain oracle")
        records.append(inspect(output, policy, bool(sdk)))
    fresh, fused = records
    check(fresh["source_context_sha256"] == fused["source_context_sha256"] and
          fresh["binding_sha256"] != fused["binding_sha256"], "source drift or policy collision")
    if not sdk:
        shared_scalar(driver, root)
        boundaries(driver, root)
    print("Strict scalar chain tests passed")


if __name__ == "__main__":
    main()
