#!/usr/bin/env python3
"""Compare four strict steps as explicit maps or a carried value, plus two Clang controls."""
import hashlib
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from installed_regions import compare, issue, require

CELLS = {"small-2x3x4x17": (32768, "b30415dd2f6eafe6"),
         "large-2x95x8x67": (128, "bd1af463eaae8616")}
BLOCK = "NFDLCR FLNRDC LRFCND RCLDFN CDRNLF DNCFRL".split()
ORDER = ["NFLRCD", *BLOCK, *reversed(BLOCK)]
SOURCES = {"N": "1849369de08ae5605586a4b7d0d0625aca04fc0523b07859c6163ef08e5245c3",
           "R": "d72eaad169cf77d1188afa53a96135a4d258b30ed4b70c3186d6933fd1add1c1"}


def check_loan(loan, copy):
    # A loan changes checked control only. The math object, schedule and
    # all other stage files must be identical. Declaration order may vary.
    lhs, _, a, x = loan
    rhs, _, b, y = copy
    changed = {"region.executable.mlir", "region.control.ll"}
    require(x == y and a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == changed,
            "seed loan changed the issued math or failed to change control")
    for name in changed:
        mlir = name.endswith(".mlir")
        decl = "  func.func private " if mlir else "declare "
        tensor = "__mdsl_native_" + ("checked_" if mlir else "") + "tensor_1053_mul1_1_add3_2"

        def body(lib, borrowed):
            raw = (Path(str(lib) + ".mdslc-private") / name).read_text()
            if borrowed:
                require(raw.count("__mdsl_native_borrow_rank4_v1(") == 2 and
                        raw.count(tensor + "_borrow_1(") == 2, "wrong borrowed seed adapter")
                raw = raw.replace("__mdsl_native_borrow_rank4_v1(", "__mdsl_native_read_rank4_v1(")
                raw = raw.replace(tensor + "_borrow_1(", tensor + "(")
            lines = raw.splitlines()
            return ([s for s in lines if not s.startswith(decl)],
                    sorted(s for s in lines if s.startswith(decl)))

        require(body(lhs, True) == body(rhs, False), "seed loan changed ordered SSA: " + name)


def prepare(out, driver, hashes, run, *, specialize=False, spatial=False, seeds=False):
    require(sum((specialize, spatial, seeds)) <= 1, "choose one study")
    sources = {}
    for tag, digest in SOURCES.items():
        source = (HERE / f"advance{tag}.mdsl").read_bytes()
        require(hashlib.sha256(source).hexdigest() == digest, "source drift: " + tag)
        sources[tag] = source
    sources["F"] = sources["N"].replace(b"advanceN(", b"advanceF(")
    sources["L"] = sources["R"].replace(b"advanceR(", b"advanceL(").replace(
        b"m::iterate(count,", b"m::iterate(4,")

    sources["U"] = sources["L"].replace(b"advanceL(", b"advanceU(")
    for arm in "VPB":
        sources[arm] = sources["R"].replace(b"advanceR(", f"advance{arm}(".encode())
    arms = {}
    for tag in ("PVBR" if seeds else "UVLR" if spatial else "UFLR" if specialize else "NFLR"):
        name = "advance" + tag
        fused = tag == "F"
        unrolled = tag == "U"
        packed = tag in "PV"
        borrowed = tag in "PB"
        policy = {"U": "unroll-iterate", "F": "fuse-map-chain"}.get(
            tag, "vectorize-iterate" if packed else "none")
        arms[tag] = issue(name, name + ".mdsl", sources[tag], out, driver, hashes, run,
                          policy=policy, count=51 + fused, unrolled="2:4" if unrolled else None,
                          fused="2,3,4,5,6,7,8" if fused else None,
                          vectorized="2" if packed else None, borrowed="1:2" if borrowed else None)
        library = arms[tag][0]
        bundle = Path(str(library) + ".mdslc-private")
        sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
        loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
        arithmetic = re.findall(r"arith\.(\w+f) ", loops)
        if tag in "UVLRPB":
            signature = "1053_mul1_1_add3_2" + ("_u4" if unrolled else "")
            require(sites == ["frontier=2 signature=" + signature] and
                    loops.count("scf.for ") == (4 if unrolled else 7 if packed else 5) and
                    loops.count("iter_args") == (0 if unrolled else 2 if packed else 1) and
                    arithmetic == ["mulf", "addf"] * (4 if unrolled else 2 if packed else 1),
                    "wrong coordinate schedule")
            control = (bundle / "region.control.ll").read_text()
            bound = "%8" if tag in "PVRB" else "4"
            if borrowed:
                signature += "_borrow_1"
            calls = re.findall("call ptr @__mdsl_native_tensor_" + signature +
                               r"\(ptr %0, i64 2, ptr %\d+, float %7, i64 ([%\d]+), ptr %10\)",
                               control)
            require(calls == [bound], f"wrong count source in {tag}")
            symbols = run(["/usr/bin/nm", "--defined-only", library])
            require("squareShift" not in symbols, "C++ step survived")
        elif fused:
            require(len(sites) == 1 and sites[0].startswith("frontier=9 signature=") and
                    loops.count("scf.for ") == 4 and arithmetic == ["mulf", "addf"] * 4,
                    "wrong fused chain")
        else:
            require(sorted(int(x.split(" ")[0].split("=")[1]) for x in sites) == list(range(2, 10)),
                    "not eight explicit map frontiers")
        ir = (bundle / "math.ll").read_text()
        require(not re.search(r"\b(?:fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
                "relaxed FP permissions")
    if seeds:
        for loan, copy in (("P", "V"), ("B", "R")):
            check_loan(arms[loan], arms[copy])
    else:
        require(arms["L"][2]["tensor.ll"] == arms["R"][2]["tensor.ll"],
                "literal/runtime control changed the private math body")
    if spatial or seeds:
        # Exactly one difference in the issued schedule; the original
        # structured math, private ABI and ordered graph remain unchanged.
        _, _, a, x = arms["V"]
        _, _, b, y = arms["R"]
        changed = {"tensor.ll.scheduled.mlir", "tensor.ll", "tensor.ll.manifest",
                   "math.ll", "math.leaves.manifest"}
        require(x != y and a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == changed,
                "unexpected V/R artifact delta")
    return arms


if __name__ == "__main__":
    compare(__doc__, HERE, ["advanceN.mdsl", "advanceR.mdsl"], prepare, CELLS, ORDER,
            "libadvance", runtime_arg=True)
