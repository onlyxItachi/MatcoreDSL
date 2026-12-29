#!/usr/bin/env python3
"""Compare a coupled right-multiply recurrence with four explicit contractions."""
from pathlib import Path
import hashlib
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from installed_regions import compare, issue, require

CELLS = {"small-5x9": (8192, "d24d0933beb747d2"), "large-127x33": (32, "d0e35f25afe76177")}
BLOCK = "RKDMCF KMRFDC MFKCRD FCMDKR CDFRMK DRCKFM".split()
ORDER = ["RKMFCD", *BLOCK, *reversed(BLOCK)]
SLICE_ORDER = [row.replace("M", "S") for row in ORDER]
SEED = {"R": "74ae2e092077f117bc93b8578bf66074cd2c236096a94dd7f7bd044f1fbb65f2",
        "M": "c86ef4f3804dc4be08843bef3ce7ed1f0e68e42ec5884e2b6fc736ecb7898959"}


def source(arm):
    base = "R" if arm in "RKS" else "M"
    text = (HERE / f"propagate{base}.mdsl").read_bytes()
    name = f"propagate{base}".encode()
    require(hashlib.sha256(text).hexdigest() == SEED[base] and text.count(name) == 1, "source drift")
    return text.replace(name, f"propagate{arm}".encode())


def inspect(arm, lib):
    dynamic, carry = arm in "RKS", arm in "KFS"
    sites = [3] if dynamic else [3, 4, 5, 6]
    recipe = 16908831 if arm == "S" else 16908830 if dynamic else 16908810
    bundle = Path(str(lib) + ".mdslc-private")

    def read(filename):
        return (bundle / filename).read_text()

    require(read("tensor.ll.sites.txt").splitlines() ==
            [f"frontier={f} signature={recipe}" for f in sites], "wrong source frontiers")
    step = "__mdsl_tensor_body_" + str(recipe)
    high, loops = read("tensor.ll.structured.mlir"), read("tensor.ll.scheduled.mlir")
    require(high.count("linalg.generic") == high.count("linalg.fill") == 1 and
            high.count("scf.for ") == dynamic and step in high, "wrong logical contraction")
    require(loops.count("scf.for ") == (3 if carry else 5) + dynamic and
            loops.count("iter_args") == carry + dynamic and
            loops.count("memref.store ") == (1 if carry else 2) and
            loops.count("arith.mulf") == loops.count("arith.addf") == 1 and
            not re.search(r"alloc|call|fastmath|memref\.copy", loops), "unexpected loop schedule")

    if dynamic:
        prefix = loops[:loops.index(" to %arg4 ")]
        require(prefix.count("scf.for ") == (2 if arm == "S" else 1), "wrong time order")
    control = read("region.executable.mlir")
    calls = re.findall(r"call @__mdsl_native_checked_tensor_(\d+)\(%\w+, %arg0, %c(\d+)_i64,", control)
    require(calls == [(str(recipe), str(n)) for n in sites], "wrong checked control")
    for part in ("tensor.ll", "math.ll"):
        ir = read(part)
        fn = re.search(r"^define internal void @" + step + r"\(.*?\n\}", ir, re.S | re.M)
        require(fn and ir.count("call void @" + step + "(") == 1 and
                fn[0].count("phi float ") == int(carry) and
                fn[0].count("store float ") == (1 if carry else 2) and
                fn[0].count("fmul float ") == fn[0].count("fadd float ") == 1 and
                not re.search(r"\b(?:fast|reassoc|contract|afn|arcp|nsz|nnan|ninf|call)\b", fn[0]),
                f"{part}: lost strict step or accumulator")


def carry_sites(arm):
    return {"K": "3", "F": "3,4,5,6"}.get(arm)


def schedule(arm):
    return "slice-iterate" if arm == "S" else "carry-reductions" if carry_sites(arm) else "none"


def prepare(out, driver, hashes, run, *, sliced=False):
    arms = {}
    for arm in (SLICE_ORDER if sliced else ORDER)[0][:4]:
        name = "propagate" + arm
        sites = carry_sites(arm)
        arms[arm] = issue(name, name + ".mdsl", source(arm), out, driver, hashes, run,
                          policy=schedule(arm), count=51, carried=sites,
                          sliced="3" if arm == "S" else None)
        lib = arms[arm][0]
        inspect(arm, lib)
        require("nextState" not in run(["/usr/bin/nm", "--defined-only", lib]), "C++ step survived")
    if sliced:
        k, _, _, a = arms["K"]
        s, _, _, b = arms["S"]
        require(a != b, "short storage signature did not reach object")
        for file in ("tensor.ll.structured.mlir", "region.executable.mlir", "region.control.ll"):
            full = (Path(str(k) + ".mdslc-private") / file).read_text()
            row = (Path(str(s) + ".mdslc-private") / file).read_text()
            require("16908831" in row and "16908830" not in row and
                    row.replace("16908831", "16908830") == full, "changed semantics " + file)
    for left, right in (["KR"] if sliced else ["KR", "FM"]):
        _, _, a, x = arms[left]
        _, _, b, y = arms[right]
        changed = {"math.ll", "math.leaves.manifest", "tensor.ll", "tensor.ll.manifest",
                   "tensor.ll.scheduled.mlir"}
        require(x != y and a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == changed,
                "unexpected artifact delta: " + left + right)
    return arms


if __name__ == "__main__":
    compare(__doc__, HERE, ["propagateR.mdsl", "propagateM.mdsl"], prepare, CELLS, ORDER,
            "libpropagate", runtime_arg=True)
