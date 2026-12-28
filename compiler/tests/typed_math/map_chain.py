#!/usr/bin/env python3
"""Strict map chains: source frontiers, loop SSA, private ELF and ordinary SDK caller."""
import os
from pathlib import Path
import re

import map_pair
import map_sum
import retirement
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
FLAGS = [*scalar.FLAGS, "--optimization", "fuse-map-chain"]
# Terminal frontier -> source operations (1..4: add, mul, sub, div; S: full sum).
AXES = {"A": 7, "M": 4, "B": 0}
FOLDS = {*AXES, "S"}
CHAINS = {7: "321", 12: "421", 18: "121A", 28: "3212121S", 34: "421M"}
OPS = {"1": "addf", "2": "mulf", "3": "subf", "4": "divf", **dict.fromkeys(FOLDS, "addf")}
RETIRED = "8:7,13:12,19:18,34:1,34:2,35:34"


def signature(rank, ops):
    last = ops[-1]
    if last in FOLDS:
        base = map_sum.mapped(rank, int(ops[-2]), AXES.get(last))
    else:
        base = map_pair.signature(rank, int(ops[-2]), int(last))
    return f"{base}_pre{ops[:-2]}" if len(ops) > 2 else str(base)


def check_body(bundle, rank, spec, ops):
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    fn = re.search(r"func.func @__mdsl_tensor_body_" + spec + r"\(.*?\n  \}", loops, re.S)
    check(fn, "no scheduled " + spec)
    body = fn[0]
    fold = ops[-1] in FOLDS
    loads = dict(re.findall(r"(%\w+) = memref.load (%\w+)\[", body))
    writes = re.findall(r"memref.store (%\w+), (%\w+)\[", body)
    math = re.findall(r"(%\w+) = arith\.(\w+f) (%\w+), (%\w+) : f32", body)
    check(len(math) == len(ops) and len(loads) == 2 + fold and
          len(writes) == 1 + fold and writes[-1] == (math[-1][0], "%arg2") and
          body.count("scf.for ") == rank + (rank-1 if ops[-1] in AXES else 0),
          "wrong loop or memory traffic: " + spec)
    # Follow both uses of *the same* rounded value. Only a reduction can
    # read the destination, and its old value is the left addend.
    for i, (op, (_, name, x, y)) in enumerate(zip(ops, math)):
        if not i:
            inputs = loads.get(x) == "%arg0" and loads.get(y) == "%arg1"
        elif op in FOLDS:
            inputs = loads.get(x) == "%arg2" and y == math[i-1][0]
        else:
            inputs = x == y == math[i-1][0]
        check(inputs and name == OPS[op], f"wrong strict step {i} in {spec}")


def inspect(output, rank, chains, count, args, *, library=False, retired="", fresh=None,
            projections=None, reads=2):
    # Optional per-terminal RHS rank and offset. In this case the initial
    # check of the virtual map uses the shape witness in both slots.
    projections = projections or {}
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    sites = {f: signature(rank, ops) for f, ops in chains.items()}
    projected = {}
    for end, (small, offset) in projections.items():
        ops = chains[end]
        projected[end-len(ops)] = 11 | small << 8 | rank << 16 | offset << 24
        code = 24 if ops[-1] == "S" else 25 if ops[-1] in AXES else 23
        fields = 0 if code == 24 else AXES[ops[-1]] if code == 25 else int(ops[-1])
        spec = (code | rank << 8 | small << 16 | fields << 24 |
                int(ops[-2]) << 32 | offset << 40)
        sites[end] = str(spec) + ("_pre" + ops[:-2] if len(ops) > 2 else "")
    sites.update(fresh or {})
    guards = {f: map_pair.signature(rank, int(op)) for end, ops in chains.items()
              for f, op in enumerate(ops[:-1], end-len(ops)+1)}
    policy = {"optimization": "fuse-map-chain", "fused_map_frontiers": ",".join(map(str, sorted(guards)))}
    if projected:
        policy["projected_broadcast_frontiers"] = ",".join(map(str, sorted(projected)))
    check(all(record[k] == v and f"{k}={v}" in prefix.splitlines() for k, v in policy.items()) and
          "reuse_lhs_frontiers" not in record and
          ("projected_broadcast_frontiers" in record) == bool(projected),
          "wrong or unbound chain policy")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key+"_name"], record[key+"_sha256"]
        check(name not in stages and b1.sha(bundle / name) == digest and
              f"\n{key}_name={name}\n{key}_sha256={digest}" in prefix, "unbound " + name)
        stages[name] = digest
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    check("tensor.ll.manifest" in stages and record["llvm_sha256"] == stages["math.ll"],
          "unbound manifest or math")
    for key, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                        ("scheduled", ".scheduled.mlir"), ("llvm", ""), ("fused", ".fused.mlir")):
        check(stages["tensor.ll" + suffix] == manifest[key + "_sha256"], "stale " + key)

    actual = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(sorted(actual) == sorted(f"frontier={f} signature={s}" for f, s in sites.items()),
          f"wrong issued sites: {actual}")
    graph = (bundle / "region.executable.mlir").read_text()
    calls = re.findall(r"call @__mdsl_native_(check_map_v1|check_broadcast_v1|checked_tensor_\w+)\(", graph)
    check(calls == ["check_broadcast_v1" if f in projected else
                    "check_map_v1" if f in guards else "checked_tensor_" + str(sites[f])
                    for f in sorted(guards.keys() | sites.keys() | projected.keys())], "out-of-order guard or consumer")

    # Recover issued handles independently from successful control-flow edges.
    control = (bundle / "region.control.ll").read_text()
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", control)
    check(len(handles) == reads + len(sites) - sum(ops.endswith("S") for ops in chains.values()),
          "guard fabricated a handle or tensor issue missing")
    for end, ops in chains.items():
        x, y = (handles[i] for i in args[end])
        first = end-len(ops)+1
        if end in projections:
            p = first-1
            check(f", i64 {p}, i64 {projected[p]}, ptr {y}, ptr {x})" in control, f"wrong projection at {p}")
        for f in range(first, end):
            rhs = y if f == first and end not in projections else x
            check(f", i64 {f}, i64 {guards[f]}, ptr {x}, ptr {rhs})" in control, f"wrong guard at {f}")
        check(re.search(r"call (ptr|i32) @__mdsl_native_tensor_" + sites[end] +
                        rf"\(ptr %[^,]+, i64 {end}, ptr {x}, ptr {y}, ptr ", control),
              f"wrong terminal inputs at {end}")

    before = (bundle / "tensor.ll.structured.mlir").read_text()
    after = (bundle / "tensor.ll.fused.mlir").read_text()
    ir = (bundle / "tensor.ll").read_text()
    linked = (bundle / "math.ll").read_text()
    recipes = {sites[end]: ops for end, ops in chains.items()}
    originals = sum(map(len, recipes.values())) + len(set((fresh or {}).values()))
    check("tensor<" in before and before.count("linalg.generic") == originals and
          after.count("linalg.generic") == len(set(sites.values())) and
          after.count("linalg.fill") == sum(ops[-1] in FOLDS for ops in recipes.values()) and
          not any(k in after for k in ("tensor<", "memref.alloc", "memref.copy")), "wrong fusion or bufferization")
    for spec, ops in recipes.items():
        check_body(bundle, rank, spec, ops)
        token = f"call void @__mdsl_tensor_body_{spec}("
        check(ir.count(token) == linked.count(token) == 1, "wrong body count: " + spec)
    check(not re.search(r"\bf(?:muladd|ma)\b|\b(?:fast|reassoc|afn|contract|nnan|nsz|ninf|arcp)\b", ir),
          "unexpected numerical permission")
    retirement.control_edges(output, record, count, retired, shared=library)
    map_pair.check_link(output, record, bundle, True, library)
    return record


def rank_one(driver, root):
    # The same recipe twice, including repeated initial operands. Each
    # new input starts a new run, including the final two-map run.
    text = scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,V Out) noexcept {
  auto x=m::read(X,2);
  auto y=m::read(Y,2);
  auto a=m::add(x,x,m::Numerics::strict_f32);
  auto b=m::mul(a,a,m::Numerics::strict_f32);
  auto c=m::add(b,b,m::Numerics::strict_f32);
  auto d=m::add(c,y,m::Numerics::strict_f32);
  auto e=m::mul(d,d,m::Numerics::strict_f32);
  auto f=m::add(e,e,m::Numerics::strict_f32);
  auto g=m::mul(f,x,m::Numerics::strict_f32);
  auto h=m::add(g,g,m::Numerics::strict_f32);
  m::publish(h,Out);
  return m::complete();
}
int main() {
  float x[]={2,-1}, y[]={-31,-5};
  auto r=pipeline({x,{2},2},{y,{2},2},{x,{2},2,m::Access::read_write});
  return !r || r.completed_frontier()!=12 || x[0]!=8 || x[1]!=-36;
}
"""
    source, exe = root / "vector.mdsl", root / "vector"
    source.write_text(text)
    b1.cmd([driver, source, *FLAGS, "-o", exe])
    b1.cmd([exe])
    inspect(exe, 1, {5: "121", 8: "121", 10: "21"}, 11, {5: (0, 0), 8: (2, 1), 10: (3, 0)})


def boundaries(driver, root, main):
    # An already eligible set of runs must not hide an overlong fourth.
    ninth = main.replace("auto total = m::sum(g,", "auto h = m::add(g,g,m::Numerics::strict_f32);\n"
                                                   "  auto total = m::sum(h,")
    short = scalar.PRE + """
MATCORE_REGION m::Result pipeline(V X,V Y,V Out) noexcept {
  auto x=m::read(X,2);
  auto y=m::read(Y,2);
  auto a=m::add(x,y,m::Numerics::strict_f32);
  auto b=m::mul(a,a,m::Numerics::strict_f32);
  m::publish(b,Out);
  return m::complete();
}
int main() { return 0; }
"""
    three = short.replace("  m::publish(b", "  auto c=m::add(b,b,m::Numerics::strict_f32);\n  m::publish(c")
    # Adding a root edge to a previously self-only eight-op subrun
    # must not silently fall back to fusing the shorter suffix.
    steps = ["  auto b=m::mul(a,x,m::Numerics::strict_f32);"]
    for prev, new in zip("bcdefg", "cdefgh"):
        steps.append(f"  auto {new}=m::mul({prev},{prev},m::Numerics::strict_f32);")
    second = "  auto b=m::mul(a,a,m::Numerics::strict_f32);"
    mixed = short.replace(second, "\n".join([*steps, "  auto i=m::sub(h,h,m::Numerics::strict_f32);"]))
    mixed = mixed.replace("publish(b,Out)", "publish(i,Out)")
    # A cut can leave a legal prefix or suffix. Check every site and the
    # physical inputs, including a fresh snapshot of the same descriptor.
    snapshot = "  auto z=m::read(X,2);\n  auto a="
    observe = "  m::observe(X);\n  auto b="
    extent = "  auto n=m::extent(a,0);\n  auto z=m::read(Y,n);\n  return m::"
    add = map_pair.signature(1, 1)
    for label, text, end, ops, count, args, fresh, reads, expected in (
        ("short", short, 4, "12", 5, (0, 1), {}, 2, (25, 9)),
        ("wrong-input", three.replace("  auto a=", snapshot).replace("add(b,b", "add(b,z"),
         5, "12", 7, (0, 1), {6: add}, 3, (27, 10)),
        ("effect", three.replace("  auto b=", observe), 6, "21", 7, (2, 2), {3: add}, 2, (50, 18)),
        ("escape", three.replace("  return m::", "  m::publish(b,Out);\n  return m::"),
         4, "12", 7, (0, 1), {5: add}, 2, (25, 9)),
        ("extent", three.replace("  return m::", extent), 5, "21", 7, (2, 2), {3: add}, 3, (50, 18)),
    ):
        source, out = root / (label + ".mdsl"), root / label
        source.write_text(text.replace("int main() { return 0; }", """int main() {
  float x[]={2,1}, y[]={3,2};
  auto r=pipeline({x,{2},2},{y,{2},2},{x,{2},2,m::Access::read_write});
  return !r || r.completed_frontier()!=%d || x[0]!=%d || x[1]!=%d;
}""" % (count+1, *expected)))
        b1.cmd([driver, source, *FLAGS, "-o", out])
        b1.cmd([out])
        inspect(out, 1, {end: ops}, count, {end: args}, fresh=fresh, reads=reads)

    # With only two maps the same cuts must leave no eligible run.
    for label, text in (
        ("nine", ninth), ("nine-mixed", mixed),
        ("single", short.replace(second, "").replace("publish(b", "publish(a")),
        ("third", short.replace("  auto a=", snapshot).replace("mul(a,a", "mul(a,z")),
        ("barrier", short.replace("  auto b=", observe)),
        ("publish", short.replace("  return m::", "  m::publish(a,Out);\n  return m::")),
        ("dimension", short.replace("  return m::", extent)),
    ):
        source, out = root / (label + ".mdsl"), root / label
        source.write_text(text)
        reason = "requires"
        if label.startswith("nine"):
            token = "m::sum(h," if label == "nine" else "m::sub(h,h,"
            check(text.count(token) == 1, "ambiguous ninth op")
            line, col = next((i, s.index(token)+1) for i, s in enumerate(text.splitlines(), 1) if token in s)
            reason = "exceeds the eight-operation issuance bound at " + re.escape(
                f"{source}:{line}:{col}") + r"(?!\d)"
        b1.cmd([driver, source, *FLAGS, "-o", out], refuse="fuse-map-chain " + reason)
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(), "published " + label)


def build(driver, root, sdk, text, flags, oracle_name, lines):
    source, exe = reuse.comparison_source(root, "chains.mdsl"), root / "chains"
    if sdk:
        declarations, region = text.split("MATCORE_REGION ")
        (source.parent / "chains.h").write_text(declarations)
        text = '#include "chains.h"\nMATCORE_REGION ' + region
    oracle = ""
    for key, token in lines:
        line = next(i for i, t in enumerate(text.splitlines(), 1) if token in t)
        oracle += f"constexpr unsigned {key} = {line};\n"
    oracle += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / oracle_name).read_text()
    source.write_text(text if sdk else text + oracle)
    if sdk:
        output = root / "libchains.so"
        caller = source.parent / "caller.cpp"
        caller.write_text('#include "chains.h"\n' + oracle)
        b1.cmd([driver, source, *flags, "--retire-temporaries", "--shared-region", "-o", output])
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20",
                 "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", sdk / "include"]
        if b1.producer_sanitized(b1.cmd([driver, "--version"])):
            clang.append("-fsanitize=address,undefined")
        b1.cmd([*clang, caller, output, "-Xlinker", "-rpath", "-Xlinker", root, "-o", exe])
        shared.check_owners(exe, sdk, [output])
    else:
        output = exe
        b1.cmd([driver, source, *flags, "-o", output])
    return source, exe, output


def rank_eight(driver, root, sdk, flags):
    text = (scalar.HERE / "map_chain.mdsl").read_text()
    # Keep the frontend substitution fixture at four terminals. Exercise
    # the fifth in all three driver variants without another compilation.
    text = text.replace("  // Driver-only middle chain.", """  auto p = m::div(x,y,m::Numerics::strict_f32);
  auto q = m::mul(p,p,m::Numerics::strict_f32);
  auto r = m::add(q,q,m::Numerics::strict_f32);
  auto middle = m::sum_axis<4>(r,m::Numerics::strict_f32);
  m::publish(middle,Middle);
  m::observe(Middle);""")
    markers = (("readYLine", "auto y ="), ("mapLine", "auto delta ="),
               ("totalLine", "m::publish(total,"), ("middleLine", "m::sum_axis<4>("),
               ("publishLine", "m::publish(middle,"))
    source, exe, output = build(driver, root, sdk, text, flags, "map_chain.cpp", markers)
    check(b1.cmd([exe]) == "map chains passed\n", "map chain oracle")
    fused = inspect(output, 8, CHAINS, 36, {7: (0, 1), 12: (1, 0), 18: (0, 1), 28: (0, 1), 34: (0, 1)},
                    library=bool(sdk), retired=RETIRED if sdk else "")
    return source, output, fused


def main():
    driver, root, sdk = scalar.producer("map-chain")
    source, _, fused = rank_eight(driver, root, sdk, FLAGS)
    if not sdk:
        baseline = root / "baseline"
        b1.cmd([driver, source, *scalar.FLAGS, "-o", baseline])
        check(b1.cmd([baseline]) == "map chains passed\n", "fresh oracle")
        fresh = reuse.inspect(baseline, {f: "" for end, ops in CHAINS.items()
                                        for f in range(end-len(ops)+1, end+1)})
        check("fused_map_frontiers" not in fresh and fresh["binding_sha256"] != fused["binding_sha256"] and
              fresh["source_context_sha256"] == fused["source_context_sha256"], "source or policy drift")
        rank_one(driver, root)
        boundaries(driver, root, source.read_text())
    print("Strict map chain tests passed")


if __name__ == "__main__":
    main()
