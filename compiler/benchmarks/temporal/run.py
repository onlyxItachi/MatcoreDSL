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


def prepare(out, driver, hashes, run):
    sources = {}
    for tag, digest in SOURCES.items():
        source = (HERE / f"advance{tag}.mdsl").read_bytes()
        require(hashlib.sha256(source).hexdigest() == digest, "source drift: " + tag)
        sources[tag] = source
    sources["F"] = sources["N"].replace(b"advanceN(", b"advanceF(")
    sources["L"] = sources["R"].replace(b"advanceR(", b"advanceL(").replace(
        b"m::iterate(count,", b"m::iterate(4,")

    arms = {}
    for tag in "NFLR":
        name = "advance" + tag
        fused = tag == "F"
        arms[tag] = issue(name, name + ".mdsl", sources[tag], out, driver, hashes, run,
                          policy="fuse-map-chain" if fused else "none", count=51 + fused,
                          fused="2,3,4,5,6,7,8" if fused else None)
        library = arms[tag][0]
        bundle = Path(str(library) + ".mdslc-private")
        sites = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
        loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
        arithmetic = re.findall(r"arith\.(\w+f) ", loops)
        if tag in "LR":
            require(sites == ["frontier=2 signature=1053_mul1_1_add3_2"] and
                    loops.count("scf.for ") == 5 and loops.count("iter_args") == 1 and
                    arithmetic == ["mulf", "addf"], "missing coordinate recurrence")
            control = (bundle / "region.control.ll").read_text()
            bound = "4" if tag == "L" else "%8"
            calls = re.findall(r"call ptr @__mdsl_native_tensor_1053_mul1_1_add3_2"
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
    require(arms["L"][2]["tensor.ll"] == arms["R"][2]["tensor.ll"],
            "literal/runtime control changed the private math body")
    return arms


if __name__ == "__main__":
    compare(__doc__, HERE, ["advanceN.mdsl", "advanceR.mdsl"], prepare, CELLS, ORDER,
            "libadvance", runtime_arg=True)
