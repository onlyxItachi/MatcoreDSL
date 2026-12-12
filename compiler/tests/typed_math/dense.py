#!/usr/bin/env python3
"""Execute the same dense arithmetic law across ranks with exact source-kit binding."""
from pathlib import Path

import scalar


def main():
    driver, root, sdk = scalar.producer("dense")
    b1 = scalar.b1
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    src = (scalar.HERE / "dense_chain.mdsl").read_text()
    anchors = {"productLine": "auto v=m::mul", "addLine": "auto t=m::add", "lastLine": "m::publish(score"}
    for name, token in anchors.items():
        line = next(i for i, text in enumerate(src.splitlines(), 1) if token in text)
        src += f"constexpr unsigned {name}={line};\n"
    common = (scalar.HERE / "strict_oracle.h").read_text()
    source, exe = root / "chain.mdsl", root / "chain"
    source.write_text(src + common + (scalar.HERE / "dense_oracle.h").read_text())
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "dense oracle passed\n", "rank-changing dataflow did not finish")
    sequence = ("rank3_add_vs", "rank3_mul_vv", "rank3_mul_vs", "rank3_sum",
                "matrix_add_vv", "matrix_mul_vs", "gemv", "sum")
    scalar.artifacts(exe, "dense", sanitized, sdk, dense=True, vector_operations=sequence, frontiers=17)
    bundle = Path(str(exe) + ".mdslc-private")
    for op in scalar.DENSE_OPS:
        stem = op.replace("_", "-") + ".ll"
        rank = 2 if op.startswith("matrix") else 3
        body = (bundle / (stem + ".structured.mlir")).read_text()
        scf = (bundle / (stem + ".scheduled.mlir")).read_text()
        token = "arith.addf" if "_add_" in op else "arith.mulf"
        b1.require("linalg.generic" in body and ("tensor<" + "?x"*rank + "f32>") in body and
                   scf.count("scf.for ") == rank and scf.count(token) == 1 and
                   "collapse_shape" not in scf, "lost ranked dense map " + stem)
    # Exercise the rank-two trigger without rank-three resources. A valid
    # but narrower matrix archive must not satisfy this source closure.
    source, exe = root / "matrix.mdsl", root / "matrix"
    source.write_text((scalar.HERE / "dense_matrix.mdsl").read_text() + common + r"""
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  float a[]{1,2,3,4,5,6},b[]{-1,0,-3,1,2,0},out=0;
  auto r=checked([&] {return pipeline({a,2,3,6,m::Access::read_only},
                                      {b,2,3,6,m::Access::read_only},0.5F,one(&out),2,3);});
  done(r,8,1);need(same(out,10.0F),"matrix-only scaled sum");observed(r.observation(0),out);
}
""")
    if sdk:
        kit, = sdk.rglob("libmatcore_closed_candidates_source_dense_v1.a")
        original = kit.read_bytes()
        try:
            kit.write_bytes(kit.with_name("libmatcore_closed_candidates_source_matrix_v1.a").read_bytes())
            b1.cmd([driver, source, *scalar.FLAGS, "-o", exe], refuse="differs from its compiled identity: .*source_dense_v1")
            b1.require(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(),
                       "narrower archive substitution left output")
        finally:
            kit.write_bytes(original)
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.cmd([exe])
    scalar.artifacts(exe, "dense", sanitized, sdk, dense=True,
                     vector_operations=("matrix_add_vv", "matrix_mul_vs", "matrix_sum"), frontiers=7)
    if not sdk:
        # The new rank-three overload needs the extended signature closure
        # independently of whether the program uses any matrix at all.
        source, exe = root / "only.mdsl", root / "only"
        source.write_text((scalar.HERE / "dense_rank3.mdsl").read_text() + common + r"""
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  float values[]{1,2,3},out=0;
  auto r=checked([&] {return pipeline({values,{3,1,1},3,m::Access::read_only},0.5F,one(&out),3);});
  done(r,6,1);need(same(out,7.5F),"rank-three-only bias");observed(r.observation(0),out);
}
""")
        b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
        b1.cmd([exe])
        scalar.artifacts(exe, "dense", sanitized, dense=True, vector_operations=("rank3_add_vs", "rank3_sum"),
                         frontiers=5)
    print("dense signatures and cross-rank SSA passed")


if __name__ == "__main__":
    main()
