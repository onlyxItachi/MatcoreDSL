#!/usr/bin/env python3
"""Strict rank-one map and ordered sum: real source, aliasing, status and private ELF."""
from pathlib import Path

import scalar


HERE = Path(__file__).resolve().parent
CASES = {
    "chain": (("gemm", "gemv", "add_vs", "mul_vv", "sum", "mul"), 13, "chain", ("m::publish(t,",)),
    "alias": (("add_vv", "mul_vv", "mul_vs", "sum"), 13, "aliasing",
              ("auto z=m::add", "auto late=m::read", "auto w=m::mul")),
    "sum": (("sum",), 4, "ordered", ()),
}


def fixture(root, mode):
    text = (HERE / f"vector_{mode}.mdsl").read_text()
    _, _, consumer, anchors = CASES[mode]
    lines = [next(i for i, line in enumerate(text.splitlines(), 1) if anchor in line) for anchor in anchors]
    text += (HERE / "strict_oracle.h").read_text() + (HERE / "vector_oracle.h").read_text()
    args = ",".join(["pipeline"] + list(map(str, lines)))
    text += '\nint main(){need(std::fesetenv(FE_DFL_ENV)==0,"oracle RNE");' + consumer + "(" + args + ");"
    if mode == "alias":
        text += "edgeMaps(pipeline);"
    text += 'std::puts("vector oracle passed");}\n'
    source = root / f"map_{mode}.mdsl"
    source.write_text(text)
    return source


def main():
    driver, root, sdk = scalar.producer("vector-map")
    b1 = scalar.b1
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    for mode in (("chain",) if sdk else CASES):
        source = fixture(root, mode)
        exe = root / mode
        b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
        b1.require(b1.cmd([exe]) == "vector oracle passed\n", "source-level map oracle did not finish")
        operations, frontiers, _, _ = CASES[mode]
        scalar.artifacts(exe, mode, sanitized, sdk, vector_operations=operations, frontiers=frontiers)
        bundle = Path(str(exe) + ".mdslc-private")
        for op in scalar.VECTOR_OPS:
            stem = "vector-" + op.replace("_", "-") + ".ll"
            structured = (bundle / (stem + ".structured.mlir")).read_text()
            issuer = b1.fields(bundle / (stem + ".manifest"))
            token = "arith.mulf" if op.startswith("mul") else "arith.addf"
            b1.require(issuer["schema"] == "matcore-builtin-strict-vector-v1" and
                       issuer["bufferization"] == ("one_shot_fixed_scalar_stack" if op == "sum" else
                                                  "one_shot_in_place_dps") and "linalg.generic" in structured and
                       token in structured, "wrong issued arithmetic or output storage: " + op)
    if not sdk:
        source = root / "map_alias.mdsl"
        for options, reason in ((["--pipeline", "hybrid"], "hybrid"),
                                (["--pipeline", "mlir-native", "--optimization", "publication-read-forwarding"],
                                 "not qualified|optimization none")):
            b1.cmd([driver, source, "--region", "pipeline", "--candidate", "generated-strict", *options,
                    "-o", root / "refused"], refuse=reason)
    print("source-bound rank-one maps and ordered reduction passed")


if __name__ == "__main__":
    main()
