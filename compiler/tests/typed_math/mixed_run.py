"""Projection, repeated roots, ordinary/snapshotted scalars, and a retained broadcast."""
from pathlib import Path
import re

import map_chain
import map_pair
import retirement
import reuse
import scalar
import scalar_chain

b1, check = scalar.b1, scalar.b1.require


def mixed_run(driver, root, sdk):
    root.mkdir()
    markers = (("sampleLine", "auto s ="), ("projectLine", "auto first ="),
               ("finalLine", "m::publish(out,"))
    src, exe, output = map_chain.build(driver, root, sdk, (scalar.HERE / "mixed_run.mdsl").read_text(),
                                      map_chain.FLAGS, "mixed_run.cpp", markers)
    check(b1.cmd([exe]) == "mixed runs passed\n", "mixed run oracle")
    record = reuse.checked_binding(output)
    if not sdk:
        normal = root / "normal"
        b1.cmd([driver, src, *scalar.FLAGS, "-o", normal])
        check(b1.cmd([normal]) == "mixed runs passed\n", "materialized oracle")
        base = reuse.checked_binding(normal)
        check(base["optimization"] == "none" and base["source_context_sha256"] == record["source_context_sha256"]
              and base["binding_sha256"] != record["binding_sha256"], "source or policy drift")
        carried = root / "carry"
        b1.cmd([driver, src, *scalar.FLAGS, "--optimization", "carry-reductions", "-o", carried])
        check(b1.cmd([carried]) == "mixed runs passed\n", "carry oracle")
        loops = reuse.checked_binding(carried)
        check(loops["optimization"] == "carry-reductions" and loops["carried_reduction_frontiers"] == "10"
              and not loops.keys() & {"projected_broadcast_frontiers", "reuse_lhs_frontiers",
                                      "fused_map_frontiers", "retired_tensor_handles"}
              and loops["source_context_sha256"] == record["source_context_sha256"]
              and loops["binding_sha256"] not in (base["binding_sha256"], record["binding_sha256"]),
              "wrong carry binding for mixed program")
        denied = root / "duplicate"
        for a, b in (("fuse-map-chain", "carry-reductions"), ("carry-reductions", "fuse-map-chain")):
            b1.cmd([driver, src, *scalar.FLAGS, "--optimization", a, "--optimization", b, "-o", denied],
                   refuse="duplicate --optimization")
            check(not denied.exists() and not Path(str(denied) + ".mdslc-private").exists(),
                  "duplicate schedules issued an artifact")
    check("carried_reduction_frontiers" not in record, "chain silently selected carry")
    library = bool(sdk)
    bundle = Path(str(output) + ".mdslc-private")
    check(record["optimization"] == "fuse-map-chain" and record["projected_broadcast_frontiers"] == "6,13"
          and record["fused_map_frontiers"] == "7,8,9,14,19,20", "wrong guard set")
    # V and X outlive their original source uses: site 18 issues a real
    # broadcast because the result is needed TWICE (as Y in Y/(X-Y)).
    retirement.control_edges(output, record, 23, "11:10,16:15,18:2,21:1,21:18,22:21" if sdk else "",
                             shared=library)
    map_pair.check_link(output, record, bundle, True, library)
    scalar_chain.check_scalar_guard(output, record, bundle, True, library)
    sites = {10: "1108118471449_pre34_args35", 15: "1112463770391_args5", 18: "16974347",
             21: "17213621014_pre3_args45"}
    actual = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(sorted(actual) == sorted(f"frontier={f} signature={s}" for f, s in sites.items()),
          f"mixed recipes: {actual}")
    control = (bundle / "region.control.ll").read_text()
    # Recover values from their actual source-connected success edges.
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", control)
    reads = re.findall(r"(%[\w.$-]+) = load float,", control)
    check(len(handles) == 6 and len(reads) == 1, "extra handle or lost scalar read")
    x, v, _, _, y, _ = handles
    s, = reads
    calls = re.findall(r"call (?:ptr|i32) @__mdsl_native_"
                       r"(check_(?:broadcast|map|scalar_rhs_map)_v1|tensor_\w+)\(([^)]*)\)", control)
    guards = {6: ("broadcast", 16974347, v, x), 7: ("map", 197379, x, x),
              8: ("map", 197380, x, x), 9: ("scalar_rhs_map", 770, x, s),
              13: ("broadcast", 16974347, v, x), 14: ("map", 197379, x, x),
              19: ("map", 197379, x, y), 20: ("map", 197380, x, x)}
    inputs = {10: (x, v), 15: (x, v), 18: (v, x), 21: (x, y)}
    check(len(calls) == len(guards) + len(sites), "missing or extra mixed call")
    for f, (symbol, args) in zip(sorted(guards.keys() | sites.keys()), calls):
        check(f", i64 {f}," in args, f"mixed run order at {f}")
        if f in guards:
            kind, signature, a, b = guards[f]
            ty = "float" if b == s else "ptr"
            check(symbol == f"check_{kind}_v1" and args.endswith(f", i64 {signature}, ptr {a}, {ty} {b}"),
                  f"guard at {f} lost an input")
        else:
            a, b = inputs[f]
            check(symbol == "tensor_" + sites[f] and f", ptr {a}, ptr {b}," in args, f"inputs at {f}")
            params = re.findall(r"float (%[\w.$-]+)", args)
            check((f == 15 and len(params) == 1 and params != reads) or
                  (f != 15 and params == ([] if f == 18 else reads)), f"scalar substitution at {f}")
    structured = (bundle / "tensor.ll.structured.mlir").read_text()
    fused = (bundle / "tensor.ll.fused.mlir").read_text()
    check(structured.count("linalg.generic") == 10 and fused.count("linalg.generic") == 4
          and fused.count("linalg.fill") == 1 and not any(
              name in fused for name in ("tensor<", "memref.alloc", "memref.copy")), "mixed materialization")
    llvm = (bundle / "math.ll").read_text()
    for spec in sites.values():
        check(llvm.count(f"call void @__mdsl_tensor_body_{spec}(") == 1, "unlinked recipe " + spec)
