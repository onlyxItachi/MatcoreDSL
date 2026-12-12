#!/usr/bin/env python3
"""Axis-preserving f32 rank-three map/reduction from actual source to the owning ELF."""
from pathlib import Path

import scalar


def main():
    driver, root, sdk = scalar.producer("rank3")
    b1 = scalar.b1
    src = (scalar.HERE / "rank3.mdsl").read_text()
    anchors = {"mapLine": "auto z=m::add", "pubLine": "m::publish(z", "lateLine": "auto late=m::read",
               "scoreLine": "m::publish(t"}
    lines = {key: next(i for i, line in enumerate(src.splitlines(), 1) if token in line)
             for key, token in anchors.items()}
    source = root / "rank3.mdsl"
    source.write_text(src + "".join(f"constexpr unsigned {key}={value};\n" for key, value in lines.items()) +
                      (scalar.HERE / "strict_oracle.h").read_text() + (scalar.HERE / "rank3_oracle.h").read_text())
    exe = root / "rank3"
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "rank-three oracle passed\n", "rank-three source oracle did not finish")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    scalar.artifacts(exe, "rank3", sanitized, sdk, rank3=True,
                     vector_operations=("rank3_add", "rank3_sum", "add"), frontiers=10)
    bundle = Path(str(exe) + ".mdslc-private")
    for kind in ("add", "sum"):
        stem = "rank3-" + kind + ".ll"
        structured = (bundle / (stem + ".structured.mlir")).read_text()
        buffered = (bundle / (stem + ".bufferized.mlir")).read_text()
        scheduled = (bundle / (stem + ".scheduled.mlir")).read_text()
        b1.require("tensor<?x?x?xf32>" in structured and "linalg.generic" in structured and
                   "memref<?x?x?xf32>" in buffered and scheduled.count("scf.for ") == 3 and
                   "memref<?x?x?xf32>" in scheduled, "absent genuine rank-three loop domain: " + kind)
    if not sdk:
        # Both outcomes come from exactly the same compiled source. The two
        # statically huge factors are not themselves a proven whole-product overflow.
        dyn = (scalar.HERE / "rank3_dynamic_product.mdsl").read_text()
        read_line = next(i for i, line in enumerate(dyn.splitlines(), 1) if "auto x=m::read" in line)
        driver_source = root / "rank3_dynamic_product.mdsl"
        driver_source.write_text(dyn + (scalar.HERE / "strict_oracle.h").read_text() +
                                 f"constexpr unsigned readLine={read_line};" + r"""
int main() {
  need(std::fesetenv(FE_DFL_ENV)==0,"RNE");
  constexpr m::Shape hi=0x7fffffffffffffffULL;
  for (m::Shape n : {0ULL,1ULL}) {
    float out=815;
    auto r=checked([&]{return pipeline(T3{nullptr,{n,hi,hi},0,m::Access::read_only},one(&out),n);});
    if(n==0) {done(r,5,1);need(same(out,0.0F),"empty sum");observed(r.observation(0),0.0F);}
    else {failed(r,1,m::Error::extent_overflow,0,0,readLine);need(out==815,"overflow modified result");}
  }
  std::puts("runtime product checked");
}
""")
        dyn_exe = root / "rank3-dynamic-product"
        b1.cmd([driver, driver_source, *scalar.FLAGS, "-o", dyn_exe])
        b1.require(b1.cmd([dyn_exe]) == "runtime product checked\n", "dynamic product was not checked at read")
        scalar.artifacts(dyn_exe, "rank3", sanitized, rank3=True, vector_operations=("rank3_sum",), frontiers=4)
    print("source-bound rank-three map and ordered all-axis sum passed")


if __name__ == "__main__":
    main()
