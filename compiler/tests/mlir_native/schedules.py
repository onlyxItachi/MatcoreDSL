#!/usr/bin/env python3
"""Check source-issued native schedules against the matching real hybrid leaf."""
import argparse
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import run as native

TESTS = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("verified_peel_checks", TESTS / "source_pattern_peel/run.py")
peel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(peel)


def pair(driver, scratch, source, region, tiles, peeled, forwarded, sanitized):
    sched = "output-tiled-peel-n-mkn" if peeled else "output-tiled-mkn"
    opt = "publication-read-forwarding" if forwarded else "none"
    label = f"{source.stem}-{tiles[0]}x{tiles[1]}-{sched}"
    products = {}
    for pipeline in ("hybrid", "mlir-native"):
        exe = scratch / (label + "-" + pipeline)
        native.cmd([driver, source, "--region", region, "--pipeline", pipeline, "--candidate", "generated-strict",
                    "--optimization", opt, "--gemm-output-tiles-peel-n" if peeled else "--gemm-output-tiles",
                    f"{tiles[0]},{tiles[1]}", "-o", exe])
        output = native.cmd([exe])
        if forwarded:
            native.require(output == "PASS forwarding: success, late shape, extent priority, subsequent capacity\n",
                           "forwarded read success and original failure prefixes were not verified")
        elif source.stem == "rhs":
            native.check_output("rhs", 0, output)
        else:
            native.check_output("strict", 0, output)
        bundle = Path(str(exe) + ".mdslc-private")
        text = (bundle / "source-pattern.manifest").read_text()
        if pipeline == "hybrid":
            record = (peel.manifest if peeled else peel.legacy.manifest)(text)
        else:
            other = products["hybrid"][0]
            instance = native.manifest_and_code(exe, region, other / "gemm.ll", other / "gemm.o", sanitized,
                                                optimization=opt, guards=10 if forwarded else 9, schedule=sched)
            record = instance["record"]
            native.require(record["realization"] == sched, "native source binding lost requested schedule")
            native.require((bundle / "region.control.ll").read_text().count(
                "call ptr @__mdsl_native_read_forwarded_v1(") == int(forwarded), "wrong checked forwarding use")
        native.require(record["pattern_parameters"] == f"M:{tiles[0]},N:{tiles[1]},K:untiled",
                       "source binding lost requested tiles")
        # Independently follow the Transform handles and tiled/full/tail bounds.
        (peel.output_tile_consumption if peeled else peel.legacy.output_tile_consumption)(
            (bundle / "gemm.ll.transform.mlir").read_text(), (bundle / "gemm.ll.scheduled.mlir").read_text(), tiles)
        for key, filename in peel.legacy.HASH_FILES.items():
            native.require(native.sha(bundle / filename) == record[key], "source request lost " + key)
        products[pipeline] = bundle, output, record
    hb, ho, h = products["hybrid"]
    nb, no, n = products["mlir-native"]
    native.require(ho == no and h["source_context_sha256"] == n["source_context_sha256"] and
                   h["binding_sha256"] != n["binding_sha256"], "not a matched source pair with distinct owners")
    for filename in ("gemm.ll.manifest", "gemm.ll.structured.mlir", "gemm.ll.bufferized.mlir",
                     "gemm.ll.transform.mlir", "gemm.ll.scheduled.mlir"):
        native.require((hb / filename).read_bytes() == (nb / filename).read_bytes(), "different derived " + filename)
    # Only report actual output-lane packed instructions from these objects. No
    # new ISA, vector-width or performance claim follows from the request name.
    code = native.objdump(nb / "gemm.o")
    native.require(not re.search(r"\bv?f(?:madd|msub|nmadd|nmsub)\w*\b", code), "contracted FP arithmetic")
    result = {"native": n, "hybrid": h, "source_output": no,
              "observed_packed_opcodes": sorted(set(re.findall(r"\bv?(?:mul|add)ps\b", code)))}
    if sanitized:
        # Positive source/full-tail execution with the actual instrumented native
        # DSO. This is not a negative memory-fault test for the native artifact.
        traced = subprocess.run([exe], env={**native.ENV, "LD_DEBUG": "libs"},
                                capture_output=True, text=True, timeout=120)
        native.sanitizer_clean(traced.stderr)
        loaded = [Path(path).resolve(strict=True) for path in re.findall(
            r"^\s*\d+:\s+calling init:\s+(/[^\n]+?)\s*$", traced.stderr, re.M)
            if Path(path).name.startswith(("libmdslc-pattern-", "libmatcore_closed_candidates_"))]
        native.require(traced.returncode == 0 and traced.stdout == no and
                       loaded == [(nb / n["candidate_soname"]).resolve(strict=True)],
                       "positive ASan fixture did not run with its native scheduled DSO")
        result["scheduled_asan"] = {"initialized_candidate": str(loaded[0]),
                                    "reachable": instance["scheduled_reachable_asan"],
                                    "native_negative_probe": "not_run"}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--scratch-parent", type=Path)
    args = p.parse_args()
    driver = args.driver.resolve(strict=True)
    scratch = Path(tempfile.mkdtemp(prefix="mdslc-native-schedules-", dir=args.scratch_parent))
    print("Native schedules evidence (retained):", scratch, flush=True)
    sanitized = native.producer_sanitized(native.cmd([driver, "--version"]))
    records = {}
    for tiles in ((5, 3), (5, 1)):
        a, b = (pair(driver, scratch, TESTS / "closed_driver/strict_fused_pair.mdsl", "strict_fused_pipeline",
                     tiles, peeled, False, sanitized) for peeled in (False, True))
        left, right = a["native"], b["native"]
        for key in ("region_structured_sha256", "region_control_llvm_sha256", "source_context_sha256"):
            native.require(left[key] == right[key], "leaf schedule changed region control/source: " + key)
        for key in ("binding_sha256", "region_derivation_sha256", "candidate_soname"):
            native.require(left[key] != right[key], "tiled and peeled shared request authority: " + key)
        for key in ("transform_sha256", "scheduled_sha256", "llvm_sha256"):
            native.require((left[key] == right[key]) == (tiles[1] == 1), "wrong unit-N vs actual peel: " + key)
        records[str(tiles)] = [a, b]
    records["forwarded-peel"] = pair(driver, scratch, TESTS / "mlir_native/forward.mdsl", "pipeline",
                                     (5, 3), True, True, sanitized)
    records["late-rhs-tiled"] = pair(driver, scratch, TESTS / "driver_storage_conformance/rhs.mdsl", "pipeline",
                                     (5, 3), False, False, sanitized)
    (scratch / "evidence.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Verified real source-issued schedules, strict two-stage traces, request separation and checked forwarding")


if __name__ == "__main__":
    main()
