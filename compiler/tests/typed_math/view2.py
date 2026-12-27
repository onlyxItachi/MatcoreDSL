#!/usr/bin/env python3
"""Exercise both rank-two descriptor spellings and isolate legacy-only controls."""
from pathlib import Path
import re

import scalar

b1 = scalar.b1


def bundle(exe):
    return Path(str(exe) + ".mdslc-private")


def mixed(driver, root, sdk, sanitized):
    src = (scalar.HERE / "view2.mdsl").read_text()
    for name, token in (("lateLine", "m::read(Late"), ("outLine", "m::publish(result")):
        line = next(i for i, text in enumerate(src.splitlines(), 1) if token in text)
        src += f"constexpr unsigned {name}={line};\n"
    source, exe = root / "mixed.mdsl", root / "mixed"
    source.write_text(src + (scalar.HERE / "strict_oracle.h").read_text() +
                      (scalar.HERE / "view2_oracle.h").read_text())
    b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "view2 oracle passed\n", "mixed view oracle did not finish")
    scalar.artifacts(exe, "view2", sanitized, sdk, dense=True, frontiers=8,
                     vector_operations=("matrix_add_vv", "matrix_mul_vv"))
    control = (bundle(exe) / "region.control.ll").read_text()
    # Both spellings must use the matrix shims, at the original absolute ABI
    # indices (including intervening shape parameters), even when addresses overlap.
    calls = re.findall(r"call (?:ptr|i32) @__mdsl_native_(read|publish|observe)_v1"
                       r"\(ptr %0, i64 (\d+), (?:ptr %\d+, )?ptr %(\d+)", control)
    b1.require(calls == [("read", "1", "1"), ("publish", "3", "4"), ("observe", "4", "4"),
                         ("read", "5", "3"), ("publish", "7", "6"), ("observe", "8", "6")],
               "wrong rank-two resource, frontier or shim: " + repr(calls))


def pair_controls(driver, root, sanitized):
    pair = (scalar.HERE / "view2_pair.mdsl").read_text()
    # Establish that this exact body is eligible with only legacy parameters.
    legacy = root / "storage.mdsl"
    legacy.write_text(pair.replace("T A,", "m::Storage A,"))
    for opt, bridge in (("strict-fused-pair", "fused_pair"), ("publication-read-forwarding", "read_forwarded")):
        exe = root / opt
        b1.cmd([driver, legacy, *scalar.FLAGS, "--optimization", opt, "-o", exe])
        b1.cmd([exe])
        control = (bundle(exe) / "region.control.ll").read_text()
        b1.require(control.count(f"call ptr @__mdsl_native_{bridge}_v1(") == 1, "ineffective control: " + opt)

    def refuse(source, label, flags, reason):
        exe = root / label
        b1.cmd([driver, source, *flags, "-o", exe], refuse=reason)
        b1.require(not exe.exists() and not bundle(exe).exists(), "refusal published output: " + label)

    for label, params in (("used", "T A,m::Storage Unused"), ("unused", "m::Storage A,T Unused")):
        source, exe = root / (label + ".mdsl"), root / label
        source.write_text(pair.replace("T A,m::Storage Unused", params))
        b1.cmd([driver, source, *scalar.FLAGS, "-o", exe])
        b1.cmd([exe])
        b1.manifest_and_code(exe, "pipeline", None, None, sanitized, guards=10)
        for opt in ("strict-fused-pair", "publication-read-forwarding"):
            refuse(source, label + opt, [*scalar.FLAGS, "--optimization", opt], "not qualified for typed resources")
        for option in ("--gemm-output-tiles", "--gemm-output-tiles-peel-n"):
            refuse(source, label + option, [*scalar.FLAGS, option, "3,5"], "expanded native graph requires baseline scalar")
        refuse(source, label + "-avx2", [*scalar.FLAGS[:-1], "generated-strict-avx2"],
               "expanded native graph requires baseline scalar")
        refuse(source, label + "-shims", [*scalar.FLAGS, "--native-shims", "optimized"],
               "expanded native graph requires baseline private shims")
        hybrid = ["--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict"]
        refuse(source, label + "-hybrid", hybrid,
               r"hybrid execution [^\n]+\nFor general tensor math .*--pipeline mlir-native --candidate generated-strict")
        refuse(source, label + "-hybrid-tiles", [*hybrid, "--gemm-output-tiles", "3,5"],
               "hybrid execution cannot issue a source pattern")
    relaxed = root / "relaxed.mdsl"
    relaxed.write_text(pair.replace("strict_f32", "reassociate_f32", 1))
    refuse(relaxed, "relaxed", scalar.FLAGS, "only straight-line strict-f32")


def main():
    driver, root, sdk = scalar.producer("view2")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    mixed(driver, root, sdk, sanitized)
    example = scalar.HERE.parent.parent / "examples" / "experimental" / "typed_projection.mdsl"
    exe = root / "projection"
    b1.cmd([driver, example, *scalar.FLAGS, "-o", exe])
    b1.require(b1.cmd([exe]) == "score = -11.5\n", "mixed-rank projection failed")
    scalar.artifacts(exe, "projection", sanitized, sdk, dense=True, scalar_reads=1, frontiers=15,
                     vector_operations=("rank3_mul_vs", "rank3_sum", "gemm", "matrix_add_vs",
                                        "matrix_mul_vv", "gemv", "add_vs", "dot"))
    if not sdk:
        # Same shapes, but the distinct left vector makes the score
        # sensitive to GEMV orientation. Execute the opposite as a control.
        source, transposed = root / "transpose.mdsl", root / "transpose"
        source.write_text(example.read_text().replace("Orientation::normal", "Orientation::transpose")
                                            .replace("-11.5F", "-169.0F"))
        b1.cmd([driver, source, *scalar.FLAGS, "-o", transposed])
        b1.require(b1.cmd([transposed]) == "score = -169.0\n", "transpose discriminator failed")
        for program, orientation in ((exe, 0), (transposed, 1)):
            control = (bundle(program) / "region.control.ll").read_text()
            b1.require(re.findall(r"call ptr @__mdsl_native_gemv_v1\(ptr %0, i64 11, ptr %\d+, ptr %\d+, i64 (\d+),",
                                  control) == [str(orientation)], "wrong GEMV orientation in issued control")
        pair_controls(driver, root, sanitized)
    print("checked rank-two matrix views passed")


if __name__ == "__main__":
    main()
