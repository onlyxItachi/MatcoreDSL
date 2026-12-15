#!/usr/bin/env python3
"""Maximum identity/NaN/zero laws, explicit expf and a composed packed attention aggregate."""
from pathlib import Path
import re

import scalar

b1 = scalar.b1


def main():
    driver, root, sdk = scalar.producer("axis")
    for path, expected in ((scalar.HERE / "max_exp.mdsl", "max and exp"),
                           (scalar.HERE.parents[1] / "examples/experimental/attention_residuals.mdsl",
                            "packed attention residuals")):
        exe = root / path.stem
        b1.cmd([driver, path, *scalar.FLAGS, "-o", exe])
        b1.require(b1.cmd([exe]) == expected + " passed\n", expected)
        private = Path(str(exe) + ".mdslc-private")
        info = b1.fields(private / "source-pattern.manifest")
        payload = (private / "tensor.ll.structured.mlir").read_text()
        llvm = (private / "tensor.ll").read_text()
        b1.require(info["unary_exp_profile"] == "explicit_host_libm_f32" and
                   "math.exp" in payload and "arith.maximumf" in payload and
                   "@llvm.maximum.f32" in llvm and "@llvm.exp.f32" in llvm and
                   not re.search(r"\b(afn|fast|reassoc|nnan|ninf|nsz|contract|arcp)\b", llvm),
                   "lost ordered maximum or explicit exp permissions")
        owner = private / info["candidate_soname"]
        edges = b1.calls(b1.objdump(owner))
        b1.require("expf@plt" in b1.reachable(edges, ["__matcore_strict_tensor_v1"]),
                   "missing physical libm expf call from checked arithmetic")
        if path.stem=="max_exp":
            # Both reductions of the contiguous inner axis formerly became
            # eight-way reassociated maxps trees, even in the absence of FMF.
            b1.require('!"llvm.loop.vectorize.enable", i1 false' in llvm, "missing ordered loop metadata")
            for spec in (520, 16777737):
                name = "__mdsl_tensor_body_" + str(spec)
                code = b1.cmd(["objdump", "-d", "--disassemble=" + name, owner])
                b1.require("<" + name + ">:" in code and not re.search(r"\bv?maxps\b", code),
                           "missing or packed maximum recurrence: " + name)
        if sdk:
            b1.require(str(sdk) in b1.cmd(["ldd", exe]), "missing relocated SDK runtime")
    if not sdk:
        fake = root / "shadow.mdsl"
        fake.write_text((scalar.HERE / "max_exp.mdsl").read_text() +
                        '\nextern "C" float sneaky(float) asm("expf");\n'
                        'extern "C" float sneaky(float x) {return x;}\n')
        dest = root / "shadow"
        b1.cmd([driver, fake, *scalar.FLAGS, "-o", dest], refuse="owned by trusted artifact: expf")
        b1.require(not dest.exists(), "unexpected shadow artifact")


if __name__ == "__main__":
    main()
