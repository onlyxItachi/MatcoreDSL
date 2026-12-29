#!/usr/bin/env python3
"""Build a checked four-policy MDSLC and C++ comparison with an installed SDK."""
import hashlib
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from installed_regions import compare, issue, require

CELLS = {"small-2x3x4x17": (32768, "1acb8502078a0d85"),
         "large-2x95x8x67": (128, "ed2b14424a02c8ce")}
ORDER = "STUVC STCUV TUSVC UVTCS VCUST CSVTU VUCTS CVSUT SCTVU TSUCV UTVSC".split()


def prepare(out, driver, hashes, run):
    source = (HERE / "chainU.mdsl").read_bytes()
    require(source.count(b"sdkChainU") == 1 and
            hashlib.sha256(source.replace(b"sdkChainU", b"sdkChain")).hexdigest() ==
            "8d45565a3ff38acf09d24446b763f82286d2b8872962e0d4aa9049e7e6039dcb", "source drift")
    arms = {}
    for tag in "STUV":
        name = "sdkChain" + tag
        chain = tag in "TU"
        arms[tag] = issue(name, f"chain{tag}.mdsl", source.replace(b"sdkChainU", name.encode()),
                          out, driver, hashes, run, policy="fuse-map-chain" if chain else "fuse-map-sum",
                          count=52, fused="3,4" if chain else "4", ordered="5" if tag in "UV" else None)
    expected = {"tensor.ll.scheduled.mlir", "tensor.ll", "tensor.ll.manifest",
                "math.ll", "math.leaves.manifest"}
    for alt, base in ("UT", "VS"):
        _, _, a, x = arms[alt]
        _, _, b, y = arms[base]
        require(x != y and a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == expected,
                f"{alt}/{base}: unexpected schedule delta")
    return arms


if __name__ == "__main__":
    compare(__doc__, HERE, ["chainU.mdsl"], prepare, CELLS, ORDER, "libsdk")
