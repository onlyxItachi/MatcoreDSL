#!/usr/bin/env python3
"""Qualify the compiler-private shim profile through the real source driver."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
import run as native

COMPILER = Path(__file__).resolve().parents[2]
STATUS = "_ZNK7matcore5mdslc7runtime14closed_host_v16StatuscvbEv"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--scratch-parent", type=Path)
    args = p.parse_args()
    driver = args.driver.resolve(strict=True)
    out = Path(tempfile.mkdtemp(prefix="mdslc-native-shims-", dir=args.scratch_parent))
    print("Native shim execution evidence (retained):", out, flush=True)
    sanitized = native.producer_sanitized(native.cmd([driver, "--version"]))
    records = {}
    example = COMPILER / "examples/experimental/two_gemm.mdsl"

    def product(label, source, region, profile, opt="none", guards=9, control=None):
        exe = out / label
        native.cmd([driver, source, "--region", region, "--pipeline", "mlir-native", "--candidate", "generated-strict",
                    "--optimization", opt, *(["--native-shims", profile] if profile else []), "-o", exe])
        result = native.manifest_and_code(exe, region, control / "gemm.ll" if control else None,
                                          control / "gemm.o" if control else None, sanitized,
                                          optimization=opt, guards=guards)
        records[label] = result
        return exe, Path(str(exe) + ".mdslc-private"), result

    baseline, owner = None, None
    for label, profile in (("default", None), ("baseline", "baseline"), ("optimized", "optimized")):
        exe, bundle, result = product(label, example, "pipeline", profile, control=baseline)
        for index, extra in enumerate(([], ["late-capacity"])):
            native.check_output("example", index, native.cmd([exe, *extra]))
        if baseline is None:
            baseline, owner = bundle, result["record"]
        else:
            # The shim request is applied after DSO issuance. No separate
            # leaf, source/control derivation or DSO owner may explain a win.
            native.require(result["record"] == owner, f"{label}: source/control or math ownership changed")
        edges = native.calls(native.objdump(exe))
        live = native.reachable(edges, [result["public_entry"]])
        reads = {n for n in live if n.split(".")[0] == "__mdsl_native_read_v1"}
        if profile != "optimized":
            native.require(reads and any(n.startswith(STATUS) for n in native.reachable(edges, reads)),
                           "baseline checked read did not reach its concrete status conversion")
        else:
            # Clang may inline the complete read into the MLIR control. Check
            # the reachable graph from the public entry in either case.
            native.require(not any(n.startswith(STATUS) for n in live),
                           "optimized checked path still calls Status::operator bool")

    for label, src, region, opt, guards, expected in (
        ("strict", "tests/closed_driver/strict_fused_pair.mdsl", "strict_fused_pipeline", "none", 9, None),
        ("lhs", "tests/driver_storage_conformance/lhs.mdsl", "pipeline", "none", 9, None),
        ("rhs", "tests/driver_storage_conformance/rhs.mdsl", "pipeline", "none", 9, None),
        ("forward", "tests/mlir_native/forward.mdsl", "pipeline", "publication-read-forwarding", 10,
         "PASS forwarding: success, late shape, extent priority, subsequent capacity"),
        ("invalidate", "tests/mlir_native/invalidate.mdsl", "pipeline", "publication-read-forwarding", 11,
         "PASS invalidation: disjoint/exact/partial x four source traces")):
        exe, bundle, _ = product(label, COMPILER / src, region, "optimized", opt, guards, baseline)
        stdout = native.cmd([exe])
        if expected:
            native.require(stdout == expected + "\n", "failure/alias oracle did not run: " + label)
            native.require((bundle / "region.control.ll").read_text().count("call ptr @__mdsl_native_read_forwarded_v1(")
                           == int(label == "forward"), "incorrect checked forwarding selection: " + label)
        else:
            native.check_output(label, 0, stdout)

    for i, (flags, reason) in enumerate((
        (["--pipeline", "hybrid", "--native-shims", "optimized"], "requires --pipeline mlir-native"),
        (["--native-shims", "baseline"], "requires --pipeline mlir-native"),
        (["--pipeline", "mlir-native", "--native-shims", "auto"], "unknown native shim profile"),
        (["--pipeline", "mlir-native", "--native-shims", "baseline", "--native-shims", "optimized"],
         "duplicate --native-shims"))):
        exe = out / f"refused-{i}"
        native.cmd([driver, example, "--candidate", "generated-strict", "--region", "pipeline", *flags, "-o", exe],
                   refuse=reason)
        native.require(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(), "refusal published output")
    (out / "evidence.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Verified baseline and optimized shim code, fixed math DSO, original FP/alias/failure/forwarding traces")


if __name__ == "__main__":
    main()
