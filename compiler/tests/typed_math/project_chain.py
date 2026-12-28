#!/usr/bin/env python3
"""A projected operand must survive through each checked fused terminal."""
from pathlib import Path
import re

import map_chain
import map_pair
import mapped_input
from mixed_run import mixed_run
import retirement
import scalar
import reuse

check, b1 = scalar.b1.require, scalar.b1
FLAGS = map_chain.FLAGS


def ordered_bodies(bodies):
    # Recover values from the physical loads, not the names of the recipes.
    for f in (6, 11, 17, 20, 26):
        body = bodies[f]
        loads = re.findall(r"(%\w+) = memref.load %arg(\d+)\[([^\]]+)\]", body)
        ops = re.findall(r"(%\w+) = arith\.(\w+f) (%\w+), (%\w+) : f32", body)
        stores = re.findall(r"memref.store (%\w+), %arg2\[([^\]]+)\]", body)
        check(len(loads) == len(ops) == (3 if f == 26 else 2) and len(stores) == 1 + (f == 26) and
              stores[-1][0] == ops[-1][0], f"wrong traffic or result at {f}")
        a, b = loads[0][0], loads[1][0]
        p = ops[0][0]
        if f == 26:
            # mapped_input.inspect checks the fill, reduction and projection
            # coordinates. The tail must reuse logical Y, not the small plane.
            expected = [("divf", b, a), ("subf", a, p), ("addf", loads[2][0], ops[1][0])]
        else:
            row, col = re.findall(r"scf\.for (%\w+) =", body)
            full = f"{row}, {col}"
            check([v[1:] for v in loads] == [("0", full), ("1", col if f in (6, 11) else full)]
                  and stores == [(ops[-1][0], full)], f"wrong matrix coordinates at {f}")
            expected = [("subf", b, a) if f == 6 else ("subf", a, b),
                        ("divf", p, a) if f == 20 else ("addf", p, p)]
        check([v[1:] for v in ops] == expected, f"wrong operand order at {f}: {ops}")


def ordered_calls(control, sites, grid, plane):
    # No handle for a projected broadcast. Both orientations pass the full
    # tensor first to the terminal, and use only that shape at map guards.
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", control)
    check(len(handles) == 4 + len(sites), "wrong read or tensor result count")
    a, b, t, _, _, now, other, base, held, _, _ = handles
    sub = map_pair.signature(2, 3)
    guards = {4: (grid, b, a), 5: (sub, a, a), 9: (grid, b, a), 10: (sub, a, a),
              16: (sub, other, now), 19: (sub, held, base), 23: (plane, a, t),
              24: (map_pair.signature(3, 4), t, t), 25: (map_pair.signature(3, 3), t, t)}
    inputs = {6: (a, b), 11: (a, b), 15: (b, a), 17: (other, now),
              18: (b, base), 20: (held, base), 26: (t, a)}
    calls = re.findall(r"call (?:ptr|i32) @__mdsl_native_"
                       r"(check_(?:broadcast|map)_v1|tensor_\w+)\(([^)]*)\)", control)
    check(len(calls) == len(guards) + len(sites), "missing or extra oriented call")
    for f, (name, args) in zip(sorted(guards.keys() | sites.keys()), calls):
        if f in guards:
            spec, x, y = guards[f]
            kind = "broadcast" if spec in (grid, plane) else "map"
            check(name == f"check_{kind}_v1" and args.endswith(f", i64 {f}, i64 {spec}, ptr {x}, ptr {y}"),
                  f"wrong oriented guard at {f}")
        else:
            x, y = inputs[f]
            check(name == f"tensor_{sites[f]}" and f", i64 {f}, ptr {x}, ptr {y}, ptr " in args,
                  f"wrong physical inputs at {f}")


def oriented(driver, root, sdk):
    root.mkdir()
    markers = (("leftLine", "auto left="), ("planeLine", "auto plane="))
    source = (scalar.HERE / "oriented.mdsl").read_text()
    flags = [*FLAGS, mapped_input.FLAG] if sdk else FLAGS
    path, exe, output = map_chain.build(driver, root, sdk, source, flags, "oriented.cpp", markers)
    check(b1.cmd([exe]) == "oriented projections passed\n", "oriented projection oracle")
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0].splitlines()
    policy = {"optimization": "fuse-map-chain", "projected_broadcast_frontiers": "4,9,23",
              "fused_map_frontiers": "5,10,16,19,24,25"}
    check(all(record[k] == v and f"{k}={v}" in prefix for k, v in policy.items())
          and "reuse_lhs_frontiers" not in record, "incorrect oriented guards or policy")
    # Physical bytes, high to low: offset, penultimate map, terminal
    # opcode/axis, small rank, full rank, projected pair/fold tag.
    pair, fold = 0x010301010217, 0x010300020319
    grid, plane = 0x0102010B, 0x0103020B
    sites = {6: f"{pair}_left", 11: pair, 15: grid, 17: map_pair.signature(2, 3, 1),
             18: grid, 20: map_pair.signature(2, 3, 4, "PX"), 26: f"{fold}_pre4_args4_left"}
    rows = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(sorted(rows) == sorted(f"frontier={f} signature={s}" for f, s in sites.items()),
          f"wrong oriented recipes: {rows}")
    ordered_calls((bundle / "region.control.ll").read_text(), sites, grid, plane)
    bodies = mapped_input.inspect(output, record, {26: (0, (1, 2))}, enabled=bool(sdk))
    ordered_bodies(bodies)
    fused = (bundle / "tensor.ll.fused.mlir").read_text()
    check(fused.count("linalg.generic") == len(set(sites.values())) and fused.count("linalg.fill") == 1
          and not any(op in fused for op in ("tensor<", "memref.alloc", "memref.copy")),
          "unexpected intermediate materialization")
    linked = (bundle / "math.ll").read_text()
    check(record["llvm_sha256"] == b1.sha(bundle / "math.ll") and
          all(linked.count(f"call void @__mdsl_tensor_body_{spec}(") == 1 for spec in set(sites.values())),
          "missing, duplicate or stale oriented body")
    retired = "7:6,12:11,17:14,17:15,18:2,20:17,20:18,21:20,26:1,26:3,27:26" if sdk else ""
    retirement.control_edges(output, record, 28, retired, shared=bool(sdk))
    map_pair.check_link(output, record, bundle, True, bool(sdk))
    if not sdk:
        # A separate loan survives either way. It does not license changing
        # the left-broadcast policy elsewhere in the same request.
        both = root / "combined"
        b1.cmd([driver, path, *flags, "--borrow-inputs", retirement.FLAG, "-o", both])
        check(b1.cmd([both]) == "oriented projections passed\n", "combined projection oracle")
        borrowed = reuse.checked_binding(both)
        check(borrowed["source_context_sha256"] == record["source_context_sha256"] and
              borrowed["projected_broadcast_frontiers"] == "9" and
              borrowed["borrowed_tensor_reads"] == "14:17", "independent loan changed projection")
        retirement.control_edges(both, borrowed, 28,
                                 "6:4,7:6,12:11,17:15,18:2,20:17,20:18,21:20,23:1,26:3,26:23,27:26")


def boundaries(driver, root, text):
    prefix = text.partition("  auto v=")[0] + """  auto gain=m::read(Gain,g);
  auto grid=m::broadcast<1>(gain,x,m::Numerics::strict_f32);
  auto p=m::sub(x,grid,m::Numerics::strict_f32);
"""

    def issue(label, body, expected=None, *, start=prefix):
        source, out = root / (label + ".mdsl"), root / label
        caller = """int main() {
  float x=5, gain=3, early=-1, total=-1;
  constexpr auto rw=m::Access::read_write;
  auto r=pipeline({&x,{1,1,1},1},{},{&gain,{1},1},{&early,{1,1,1},1,rw},
                  {},{},{},{&total,1,rw},1,1,1,1,1,1);
  return !r || r.completed_frontier()!=%d || early!=%d || total!=%s;
}
""" % expected if expected else "int main() { return 0; }\n"
        source.write_text(start + body + "  return m::complete();\n}\n" + caller)
        args = [driver, source, *FLAGS, "-o", out]
        if expected:
            b1.cmd(args)
            b1.cmd([out])
        else:
            b1.cmd(args, refuse="fuse-map-chain requires")
            check(not out.exists() and not out.with_suffix(".mdslc-private").exists(), "output on refusal")
        return out

    # Neither an unrelated run nor a later use of grid permits its projection.
    # Keep the broadcast at f3 and fuse only the legal arithmetic.
    grid = 11 | 1 << 8 | 3 << 16 | 1 << 24
    fold = """  auto d=m::mul(p,p,m::Numerics::strict_f32);
  auto z=m::sum(d,m::Numerics::strict_f32);
  m::publish(z,Total);
"""
    separate = issue("separate", "  m::publish(p,Early);\n  auto q=m::mul(x,x,m::Numerics::strict_f32);\n"
                     + fold.replace("mul(p,p", "mul(q,q"), (10, 2, 625))
    map_chain.inspect(separate, 3, {8: "22S"}, 9, {8: (0, 0)},
                      fresh={3: grid, 4: map_pair.signature(3, 3)})
    late = issue("late", fold + "  m::publish(grid,Early);\n", (9, 3, 4))
    map_chain.inspect(late, 3, {6: "32S"}, 8, {6: (0, 2)}, fresh={3: grid})

    # Snapshot the old output (-1). Even with physical inputs (x,gain)
    # the logical Y of the left-projected root is x: (3-5)/(-1)-5 == -3.
    left = prefix.replace("  auto gain=", "  auto s=m::read(Total);\n  auto gain=").replace(
        "sub(x,grid", "sub(grid,x")
    out = issue("scalar-full", """  auto q=m::div(p,s,m::Numerics::strict_f32);
  auto r=m::sub(q,x,m::Numerics::strict_f32);
  auto total=m::sum(r,m::Numerics::strict_f32);
  m::publish(total,Total);
""", (10, -1, -3), start=left)
    record = reuse.checked_binding(out)
    rows = (out.with_suffix(".mdslc-private") / "tensor.ll.sites.txt").read_text().splitlines()
    check(record["projected_broadcast_frontiers"] == "4" and record["fused_map_frontiers"] == "5,6,7"
          and len(rows) == 1 and re.fullmatch(r"frontier=8 signature=\d+_pre34_args52_left", rows[0]),
          "left projection lost the scalar or full tensor role")

    # The projection is not an arithmetic operation at either bound.
    issue("single", "  m::publish(p,Early);\n")
    steps = "".join(f"  auto {b}=m::mul({a},{a},m::Numerics::strict_f32);\n"
                    for a, b in zip("pqrst", "qrstu"))
    eight = issue("eight", steps + fold.replace("mul(p,p", "mul(u,u"), (13, -1, "0x1p64F"))
    map_chain.inspect(eight, 3, {11: "3222222S"}, 12, {11: (0, 1)}, projections={11: (1, 1)})


def main():
    driver, root, sdk = scalar.producer("project-chain")
    text = (scalar.HERE / "project_chain.mdsl").read_text()
    markers = (("rowLine", "auto row="), ("colLine", "auto col="),
               ("gainLine", "auto scale="), ("publishLine", "m::publish(total,"))
    source, exe, output = map_chain.build(driver, root, sdk, text, FLAGS, "project_chain.cpp", markers)
    check(b1.cmd([exe]) == "projected chains passed\n", "projected chain oracle")
    record = map_chain.inspect(
        output, 3, {9: "32B", 15: "32B", 20: "42", 25: "2S"}, 27,
        {9: (0, 1), 15: (0, 1), 20: (0, 2), 25: (0, 2)},
        projections={9: (2, 0), 15: (2, 1), 20: (1, 1), 25: (1, 2)},
        reads=3, library=bool(sdk), retired="10:9,15:2,16:15,21:20,25:1,25:3" if sdk else "")
    if not sdk:
        baseline = root / "normal"
        b1.cmd([driver, source, *scalar.FLAGS, "-o", baseline])
        check(b1.cmd([baseline]) == "projected chains passed\n", "materialized oracle")
        fresh = reuse.checked_binding(baseline)
        check(fresh["optimization"] == "none" and
              fresh["source_context_sha256"] == record["source_context_sha256"] and
              fresh["binding_sha256"] != record["binding_sha256"] and
              not {"projected_broadcast_frontiers", "fused_map_frontiers"} & fresh.keys(),
              "source drift or reused binding")
        boundaries(driver, root, text)
    mixed_run(driver, root / "mixed", sdk)
    oriented(driver, root / "oriented", sdk)
    print("Projected chain tests passed")


if __name__ == "__main__":
    main()
