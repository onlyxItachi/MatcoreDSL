#!/usr/bin/env python3
"""Check a dynamic rank-three broadcast bridge, its input lifetimes and failure prefixes."""
import os
from pathlib import Path
import re
import shutil

import retirement
import reuse
import scalar
import shared

b1 = scalar.b1
check = b1.require
POLICY = "fuse-broadcast-reduction"
FLAGS = [*scalar.FLAGS, "--optimization", POLICY]
LOAN = "--borrow-inputs"
ORDER = "--mapped-sum-input-order"


def refusals(driver, root, text):
    # Each edit is a legal source operation. A shorter ordinary chain
    # is not permission to accept a request for a projection bridge.
    for label, token, replacement in (
        ("wrong-like", "broadcast<1>(w,twice,", "broadcast<1>(w,x,"),
        ("reversed", "sub(twice,grid,", "sub(grid,twice,"),
        ("effect", "  auto grid =", "  m::observe(X);\n  auto grid ="),
        ("map-escape", "  auto shifted = m::read(Late,b,",
         "  auto n = m::extent(twice,0);\n  auto shifted = m::read(Late,n,"),
        ("grid-escape", "  auto shifted = m::read(Late,b,",
         "  auto n = m::extent(grid,0);\n  auto shifted = m::read(Late,n,"),
    ):
        check(text.count(token) == 1, "stale edit: " + label)
        source = root / (label + ".mdsl")
        source.write_text(text.replace(token, replacement) + "\nint main() { return 0; }\n")
        exe = root / label
        b1.cmd([driver, source, *FLAGS, "-o", exe], refuse=POLICY + " requires")
        check(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(),
              "published rejected bridge: " + label)


def inspect(output, flags, sdk):
    record = reuse.checked_binding(output)
    bundle = Path(str(output) + ".mdslc-private")
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    # W and the final shifted read must stay owned. Only real owners
    # retire, on the success edge of their last realized consumer.
    resets = "9:3,10:9,13:12" if retirement.FLAG in flags else ""
    fields = {"optimization": POLICY, "projected_broadcast_frontiers": "6",
              "bridged_broadcast_frontiers": "6", "fused_map_frontiers": "4,5,7,8",
              "mapped_input_frontiers": "9" if ORDER in flags else None,
              "borrowed_tensor_reads": "1:9,2:9" if LOAN in flags else None,
              "reuse_lhs_frontiers": None}
    for key, want in fields.items():
        check(record.get(key) == want and (want is None or f"{key}={want}" in prefix.splitlines()),
              f"{output}: expected bound {key}={want}, saw {record.get(key)}")
    retirement.control_edges(output, record, 14, resets, shared=bool(sdk))

    sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
    check(len(sites) == 1 and sites[0].startswith("frontier=9 "), "unexpected issued sites: " + str(sites))
    ir = (bundle / "region.control.ll").read_text()
    # Three inputs, the fold and the late snapshot. None of f4..8
    # should issue a handle. Follow the same loan handles through f9.
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", ir)
    check(len(handles) == 5, "missing or extra physical tensor")
    calls = re.findall(r"\bcall (?:ptr|i32|void) @__mdsl_native_(?!retire_v1\()(\w+)\(([^)]*)\)", ir)
    check(len(calls) == 15, "missing or extra checked call")
    for f, (name, args) in enumerate(calls, 1):
        check(args.split(", ")[1] == f"i64 {f}", f"disordered frontier {f}")
        if f in (1, 2):
            check(name == ("borrow_rank3_v1" if LOAN in flags else "read_rank3_v1"),
                  f"wrong full-rank snapshot/loan at {f}")
        if f in (3, 12):
            check(name == "read_v1", f"missing rank-two snapshot at {f}")
        if f == 9:
            pointers = re.findall(r"ptr (%[\w.$-]+)", args)
            check(pointers[1:-1] == handles[:3], "terminal lost X, Y or W")
    if sdk:
        receipt = b1.fields(bundle / "shared-region.manifest")
        check(receipt["library_sha256"] == b1.sha(output) and
              receipt["source_candidate_sha256"] == record["dso_sha256"] and
              receipt["entry"] in b1.cmd(["nm", "-D", "--defined-only", output]),
              "wrong bridge library binding")
    else:
        shared.check_owners(output, None, [bundle / record["candidate_soname"]])
    return record


def bounded_suffix(driver, root):
    root.mkdir()
    source = reuse.comparison_source(root, "bridge_suffix.mdsl")
    for item in (source.name, "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / item, source.parent / item)
    text = source.read_text()

    # Make both potential suffix roots tensor/scalar. The remaining
    # eight-map candidate exceeds the bridge budget. Separately, leave
    # the seven-map root intact but require two distinct scalar SSAs.
    common = ("add(a,a,", "add(a,scale,")
    for label, edits in (
        ("over-budget", (common, ("mul(p,p,", "mul(p,scale,"))),
        ("two-scalars", (common, ("float scale) noexcept", "float scale,float other) noexcept"),
                         ("div(c,scale,", "div(c,other,"), ("b,t,t,scale);", "b,t,t,scale,scale);"),
                         ("b,0,u,1.F);", "b,0,u,1.F,1.F);"))),
    ):
        changed = text
        for token, replacement in edits:
            check(changed.count(token) == 1, "stale suffix edit: " + token)
            changed = changed.replace(token, replacement)
        rejected = source.with_name(label + ".mdsl")
        rejected.write_text(changed)
        dest = root / label
        b1.cmd([driver, rejected, *FLAGS, "-o", dest], refuse=POLICY + " requires")
        check(not dest.exists() and not Path(str(dest) + ".mdslc-private").exists(),
              "published rejected suffix: " + label)

    exe = root / "suffix"
    b1.cmd([driver, source, *FLAGS, LOAN, ORDER, retirement.FLAG, "-o", exe])
    check(b1.cmd([exe]) == "bridge suffix oracle passed\n", "suffix results")
    record = reuse.checked_binding(exe)
    check(record["projected_broadcast_frontiers"] == record["bridged_broadcast_frontiers"] == "8" and
          record["fused_map_frontiers"] == "5,6,7,9,10,11,12" and
          record["mapped_input_frontiers"] == "13" and
          record["borrowed_tensor_reads"] == "1:4,2:4", "wrong bridge suffix or lifetime")
    retirement.control_edges(exe, record, 15, "13:3,13:4,14:13")
    bundle = Path(str(exe) + ".mdslc-private")
    sites = (bundle / "tensor.ll.sites.txt").read_text()
    check(sorted(re.findall(r"^frontier=(\d+) ", sites, re.M), key=int) == ["4", "13"],
          "expected the prefix and terminal sites")
    ir = (bundle / "region.control.ll").read_text()
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", ir)
    scale, = re.findall(r"^define void @__mdsl_native_control_v1\([^)]*float (%[\w.$-]+),", ir, re.M)
    check(re.search(r"call ptr @__mdsl_native_tensor_\d+_borrow_3\(ptr [^,]+, i64 4,", ir),
          "prefix must receive both loans")
    terminal, = re.findall(r"call ptr @__mdsl_native_tensor_\d+_pre221341_args506500"
                           r"\(ptr [^,]+, i64 13, ([^)]*)\)", ir)
    check(re.findall(r"float (%[\w.$-]+)", terminal) == [scale], "wrong captured scale")
    check(len(handles) == 5 and re.findall(r"ptr (%[\w.$-]+)", terminal)[:-1] ==
          [handles[3], handles[3], handles[2]], "suffix must use the owned prefix twice and W")
    shared.check_owners(exe, None, [bundle / record["candidate_soname"]])


def mixed_axes(driver, root):
    # Full fold with a pre-broadcast scalar capture. A publication into
    # the old input separates it from a second, axis-specific bridge
    # with no scalar capture. W omits the reduced axis of this fold.
    root.mkdir()
    source = reuse.comparison_source(root, "bridge_mixed.mdsl")
    for item in (source.name, "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / item, source.parent / item)
    original = None
    for label, opts in (("original", scalar.FLAGS),
                        ("bridge", [*FLAGS, LOAN, ORDER, retirement.FLAG])):
        exe = root / label
        b1.cmd([driver, source, *opts, "-o", exe])
        check(b1.cmd([exe]) == "mixed bridge oracle passed\n", "mixed bridge bits")
        record = reuse.checked_binding(exe)
        if not original:
            original = record
            continue
        check(original["source_context_sha256"] == record["source_context_sha256"] and
              record["optimization"] == POLICY and
              record["bridged_broadcast_frontiers"] == record["projected_broadcast_frontiers"] == "6,13" and
              record["fused_map_frontiers"] == "4,5,7,12,14" and
              record["mapped_input_frontiers"] == "15" and
              record["borrowed_tensor_reads"] == "2:8,11:15", "mixed bridge ownership")
        retirement.control_edges(exe, record, 17, "15:1,15:3,16:15")
        sites = (Path(str(exe) + ".mdslc-private") / "tensor.ll.sites.txt").read_text()
        check(sorted(re.findall(r"^frontier=(\d+) ", sites, re.M), key=int) == ["8", "15"],
              "expected two actual math sites")
        shared.check_owners(exe, None, [Path(str(exe) + ".mdslc-private") / record["candidate_soname"]])


def main():
    driver, root, sdk = scalar.producer("bridge")
    producer = (scalar.HERE / "bridge.mdsl").read_text()
    caller = scalar.HERE / "bridge.cpp"
    if not sdk:
        shutil.copyfile(scalar.HERE / "bridge.h", root / "bridge.h")
        refusals(driver, root, producer)
        bounded_suffix(driver, root / "bounded-suffix")
        mixed_axes(driver, root / "mixed-axes")
    source = reuse.comparison_source(root, "bridge.mdsl")
    for header in ("bridge.h", "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / header, source.parent / header)
    source.write_text(producer if sdk else producer + "\n" + caller.read_text())
    if sdk:
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20",
                 "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", sdk / "include"]
        if b1.producer_sanitized(b1.cmd([driver, "--version"])):
            clang.append("-fsanitize=address,undefined")
        obj = root / "caller.o"
        b1.cmd([*clang, "-c", caller, "-o", obj])

    # One frozen source per mode. The installed caller uses input order;
    # the direct executable uses the default output-major traversal.
    order = [ORDER] if sdk else []
    mixed = [retirement.FLAG, LOAN] if sdk else [LOAN, retirement.FLAG]
    records = []
    for label, flags in (("materialized", scalar.FLAGS), ("owned", [*FLAGS, *order]),
                         ("loaned", [*FLAGS, *order, LOAN]), ("mixed", [*FLAGS, *order, *mixed])):
        dest = root / label
        dest.mkdir()
        exe = dest / "check"
        output = dest / "libbridge.so" if sdk else exe
        args = ["--shared-region"] if sdk else []
        b1.cmd([driver, source, *flags, *args, "-o", output])
        if sdk:
            b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", dest, "-o", exe])
            shared.check_owners(exe, sdk, [output])
        check(b1.cmd([exe]) == "broadcast bridge oracle passed\n", label + " oracle")
        if label == "materialized":
            base = reuse.checked_binding(output)
            check(base["optimization"] == "none" and "bridged_broadcast_frontiers" not in base,
                  "default policy acquired a bridge")
        else:
            records.append(inspect(output, flags, sdk))
    check(all(r["source_context_sha256"] == base["source_context_sha256"] for r in records) and
          len({r["binding_sha256"] for r in [base, *records]}) == 4 and
          len({r["llvm_sha256"] for r in records}) == 1,
          "source drift, stale policy binding or lifetime-dependent arithmetic")
    print("Broadcast bridge checks passed")


if __name__ == "__main__":
    main()
