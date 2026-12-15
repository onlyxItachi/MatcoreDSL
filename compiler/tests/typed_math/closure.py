#!/usr/bin/env python3
"""Typed SSA arithmetic without tensorizing scalars, plus a mixed-rank pipeline."""
from pathlib import Path
import re

import scalar

b1 = scalar.b1
PURE = scalar.PRE + """MATCORE_REGION m::Result pipeline(float x,float y,S Output) noexcept {
  auto diff=m::sub(x,y,m::Numerics::strict_f32);
  auto ratio=m::div(diff,y,m::Numerics::strict_f32);
  auto value=m::sqrt(ratio,m::Numerics::strict_f32);
  m::publish(value,Output);
  return m::complete();
}
#include <bit>
#include <cmath>
int main() {
  float out=-1;
  S view{&out,1,m::Access::read_write};
  if(!pipeline(10,2,view) || out!=2) return 1;
  if(!pipeline(2,0,view) || out!=INFINITY) return 2;
  if(!pipeline(0,0,view) || !std::isnan(out)) return 3;
  if(!pipeline(-1,-1,view) || std::bit_cast<unsigned>(out)!=0x80000000u) return 4;
  view.capacity_elements=0;
  auto bad=pipeline(10,2,view);
  if(bad || bad.failed_frontier()!=4 || bad.completed_frontier()!=3 ||
     bad.publication_count() || std::bit_cast<unsigned>(out)!=0x80000000u) return 5;
}
"""


def main():
    driver, root, sdk = scalar.producer("closure")
    pure = root / "pure.mdsl"
    pure.write_text(PURE)
    for source in (pure, scalar.HERE / "general_unseen_scalar.mdsl"):
        exe = root / source.stem
        b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
        mixed = source != pure
        b1.require(b1.cmd([exe]) == ("scalar closure passed\n" if mixed else ""), "scalar oracle")
        private = Path(str(exe) + ".mdslc-private")
        issued = b1.fields(private / "source-pattern.manifest")
        owner = private / issued["candidate_soname"]
        b1.require(issued["dso_sha256"] == b1.sha(owner), "scalar adapter identity")
        graph = (private / "region.executable.mlir").read_text()
        payload = (private / "tensor.ll.structured.mlir").read_text()
        ir = (private / "tensor.ll").read_text()
        for sig, op in [(16, "arith.subf"), (17, "arith.divf"), (18, "math.sqrt")] + (
                [(19, "math.exp")] if mixed else []):
            sym = "__mdsl_tensor_body_" + str(sig)
            b1.require(f"call @__mdsl_native_checked_tensor_{sig}(" in graph and
                       f"func.func @{sym}(%arg0: f32" in payload and op in payload and
                       f"call float @{sym}(" in ir, "unconnected SSA operation " + op)
        b1.require(("memref<" in payload) == mixed and
                   ("unary_exp_profile" in issued) == mixed and
                   not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
                   "scalar storage or numerical permissions drift")
        edges = b1.calls(b1.objdump(exe))
        entry = [n for n in edges if n.startswith("_Z8pipeline") and "." not in n]
        methods = [s.removesuffix("@plt") for s in b1.reachable(edges, entry)
                   if "SessionAbiV215strictScalarMapE" in s]
        checked = b1.reachable(b1.calls(b1.objdump(owner)), methods)
        b1.require(methods and "__matcore_strict_tensor_v2" in checked and
                   ("expf@plt" in checked) == mixed, "wrong scalar slot or host expf")
        if sdk:
            b1.require(str(sdk) in b1.cmd(["ldd", exe]), "relocated runtime not selected")

    # Written independently against the installed header after implementation.
    # Compile the same source unchanged; the application owns the oracle.
    source = scalar.HERE.parents[1] / "examples" / "experimental" / "calibrated_flicker.mdsl"
    exe = root / "flicker"
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "PASS\n", "flicker differential")


if __name__ == "__main__":
    main()
