#!/usr/bin/env python3
"""Actual full-matrix source expressions on the unchanged Value/Storage bindings."""
from pathlib import Path

import scalar


CASES = {
    "chain": (("gemm", "matrix_add_vs", "matrix_mul_vv", "matrix_sum"), 8, "matrixChain",
              ("auto p=m::gemm", "m::publish(s,")),
    "fold": (("matrix_add_vs", "matrix_mul_vv", "matrix_sum"), 9, "matrixFold",
             ("m::publish(shifted,", "auto late=m::read", "auto product=m::mul", "m::publish(s,")),
}


def main():
    driver, root, sdk = scalar.producer("matrix")
    b1 = scalar.b1
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    for mode, (leaves, frontiers, consumer, anchors) in CASES.items():
        if sdk and mode != "chain":
            continue
        source = (scalar.HERE / f"matrix_{mode}.mdsl").read_text()
        lines = [next(i for i, line in enumerate(source.splitlines(), 1) if anchor in line) for anchor in anchors]
        source += (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "matrix_oracle.h").read_text()
        source += ('\nint main(){need(std::fesetenv(FE_DFL_ENV)==0,"oracle RNE");' + consumer +
                   '(pipeline,' + ",".join(map(str, lines)) + ');std::puts("matrix oracle passed");}\n')
        path = root / f"matrix_{mode}.mdsl"
        path.write_text(source)
        if sdk:
            # Both are genuine, installed archives; a different closure is not
            # interchangeable. Only touch this test's isolated SDK copy.
            kit, = sdk.rglob("libmatcore_closed_candidates_source_matrix_v1.a")
            other = kit.with_name("libmatcore_closed_candidates_source_rank3_v1.a")
            original = kit.read_bytes()
            rejected = root / "wrong-kit"
            try:
                kit.write_bytes(other.read_bytes())
                b1.cmd([driver, path, *scalar.FLAGS, "-o", rejected],
                       refuse="differs from its compiled identity: .*source_matrix_v1")
                b1.require(not rejected.exists() and not Path(str(rejected) + ".mdslc-private").exists(),
                           "substitution published an executable or a private bundle")
            finally:
                kit.write_bytes(original)
        exe = root / mode
        b1.cmd([driver, path, *scalar.FLAGS, "-o", exe])
        b1.require(b1.cmd([exe]) == "matrix oracle passed\n", "actual matrix oracle did not finish")
        scalar.artifacts(exe, mode, sanitized, sdk, vector_operations=leaves, frontiers=frontiers, matrix=True)
        bundle = Path(str(exe) + ".mdslc-private")
        for op, scalar_op in (("add-vs", "addf"), ("mul-vv", "mulf"), ("sum", "addf")):
            stem = "matrix-" + op + ".ll"
            structured = (bundle / (stem + ".structured.mlir")).read_text()
            scheduled = (bundle / (stem + ".scheduled.mlir")).read_text()
            token = "arith." + scalar_op
            b1.require("linalg.generic" in structured and "tensor<?x?xf32>" in structured and token in structured and
                       "memref<?x?xf32>" in scheduled and scheduled.count("scf.for ") == 2 and
                       scheduled.count(token) == 1 and "collapse_shape" not in scheduled,
                       "missing rank-two structured arithmetic or loop domain in " + stem)
    if not sdk:
        path = root / "matrix_chain.mdsl"
        for options, reason in ((["--pipeline", "hybrid"], "hybrid"),
                                (["--pipeline", "mlir-native", "--optimization", "publication-read-forwarding"],
                                 "not qualified|optimization none")):
            b1.cmd([driver, path, "--region", "pipeline", "--candidate", "generated-strict", *options,
                    "-o", root / "refused"], refuse=reason)
    print("source-bound full-matrix polynomial and ordered reduction passed")


if __name__ == "__main__":
    main()
