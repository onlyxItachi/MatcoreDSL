#!/usr/bin/env python3
"""Bounded, unfiltered source-region comparison; see preregistered README."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import tempfile


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analyze(rows, labels):
    if labels == ("C", "E"):
        # The shim protocol has four complete CEEC/ECCE rows, not a partial
        # zip or a vacuous all([]) comparison.
        if len(rows) != 16 or {r["group"] for r in rows} != set(range(4)) or any(
                sum(r["group"] == group and r["label"] == label for r in rows) != 2
                for group in range(4) for label in labels):
            raise ValueError("incomplete shim comparison")
    if labels == ("C", "T", "U", "V", "W"):
        pairs = (("T","U"),("V","W"),("T","V"),("U","W"),("C","U"))
        if len(rows) != 80 or {r["group"] for r in rows} != set(range(20)) or any(
                sum(r["group"] == group and r["label"] == label for r in rows) !=
                (2 if label in pairs[(group % 10)//2] else 0)
                for group in range(20) for label in labels):
            raise ValueError("incomplete schedule comparison")
    if labels in (("C", "E"), ("C", "T", "U", "V", "W")):
        pairs = (("C", "E"),) if labels == ("C", "E") else (
                 ("T","U"),("V","W"),("T","V"),("U","W"),("C","U"))
        expected = [(group, label) for group in range(4*len(pairs))
                    for a, b in [pairs[(group//2) % len(pairs)]]
                    for label in ((a,b,b,a) if group % 2 == 0 else (b,a,a,b))]
        if [(r["group"], r["label"]) for r in rows] != expected:
            raise ValueError("wrong comparison launch order")
        for row in rows:
            samples = row["samples"]
            if len(samples) != 5 or any(s["calls"] <= 0 or s["wall_ns"] <= 0 for s in samples):
                raise ValueError("invalid raw timing samples")
            if row["ns_per_call"] != sum(s["wall_ns"] for s in samples)/sum(s["calls"] for s in samples):
                raise ValueError("summary differs from raw samples")
    by_label = {label: [r["ns_per_call"] for r in rows if r["label"] == label]
                for label in labels}
    raw = {label: [s["wall_ns"]/s["calls"] for r in rows if r["label"] == label
                   for s in r["samples"]] for label in labels}
    stable = all(values and max(values) / min(values) <= 1.20 for values in raw.values())
    floor = all(s["wall_ns"] >= 1_000_000 for r in rows for s in r["samples"])
    ratios = {}
    for numerator, denominator in (("C", "A"), ("D", "B"), ("B", "A"), ("D", "C"), ("E", "C"),
                                   ("U", "T"), ("W", "V"), ("V", "T"), ("W", "U"), ("U", "C")):
        if numerator not in labels or denominator not in labels:
            continue
        pairs = []
        for group in sorted({r["group"] for r in rows}):
            a = [r["ns_per_call"] for r in rows if r["group"] == group and r["label"] == denominator]
            b = [r["ns_per_call"] for r in rows if r["group"] == group and r["label"] == numerator]
            if labels == ("C", "T", "U", "V", "W") and not (a and b):
                continue
            pairs.extend(x/y for x, y in zip(b, a))
        if not pairs:
            raise ValueError("missing paired measurements")
        verdict = ("lower_latency_within_protocol" if all(r <= .95 for r in pairs)
                   else "higher_latency_within_protocol" if all(r >= 1/.95 for r in pairs)
                   else "no_demonstrated_directional_separation")
        ratios[f"{numerator}/{denominator}"] = {"ratios": pairs, "verdict": verdict if stable and floor else "INCONCLUSIVE"}
    return {"stability_pass": stable, "floor_pass": floor,
            "ranges_ns_per_call": {k: [min(v), max(v)] for k, v in by_label.items()},
            "comparisons": ratios}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--phase", choices=("baseline", "factorial", "shims", "schedules"), default="baseline")
    p.add_argument("--stock-llvm", type=Path, required=True)
    p.add_argument("--stock-object", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--cpu", type=int, default=2)
    args = p.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        p.error("this experiment is native Linux x64 only")
    if args.cpu not in os.sched_getaffinity(0):
        p.error("requested CPU is not in the allowed affinity mask")
    driver = args.driver.resolve(strict=True)
    stock_llvm = args.stock_llvm.resolve(strict=True)
    stock_object = args.stock_object.resolve(strict=True)
    environment = {k: v for k, v in os.environ.items() if k not in (
        "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH", "LIBRARY_PATH", "COMPILER_PATH",
        "GCC_EXEC_PREFIX", "LD_RUN_PATH")}
    environment.update(LC_ALL="C", DEBUGINFOD_URLS="")
    source = Path(__file__).resolve().with_name("two_gemm.mdsl")
    if args.output:
        output = args.output.absolute()
        output.mkdir(parents=False, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="mdslc-mlir-native-timing-"))
    report = {"status": "running", "phase": args.phase, "cpu": args.cpu,
              "platform": platform.platform(),
              "driver": str(driver), "driver_sha256": sha(driver),
              "source": str(source), "source_sha256": sha(source),
              "protocol_sha256": sha(source.with_name("README.md")),
              "runner_sha256": sha(__file__), "commands": [], "products": {}, "cells": {}}
    receipt = output / "evidence.json"

    def save():
        receipt.write_text(json.dumps(report, indent=2) + "\n")

    def run(argv):
        result = subprocess.run([str(x) for x in argv], capture_output=True,
                                text=True, timeout=240, check=False, env=environment)
        report["commands"].append({"argv": [str(x) for x in argv],
            "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
        save()
        if result.returncode:
            raise RuntimeError(f"command failed: {argv}; {result.stderr}")
        return result.stdout

    try:
        repository = source.parents[3]
        report["repository_head"] = run(["git", "-C", repository, "rev-parse", "HEAD"]).strip()
        report["repository_status"] = run(["git", "-C", repository, "status", "--porcelain"])
        if report["repository_status"]:
            raise RuntimeError("performance receipt requires a clean committed source checkout")
        report["cpu_information"] = json.loads(run(["lscpu", "--json"]))
        labels = (("C", "T", "U", "V", "W") if args.phase == "schedules" else
                  ("C", "E") if args.phase == "shims" else
                  ("A", "B", "C") if args.phase == "baseline" else ("A", "B", "C", "D"))
        snapshots = {str(driver): report["driver_sha256"], str(source): report["source_sha256"],
                     str(stock_llvm): sha(stock_llvm), str(stock_object): sha(stock_object),
                     str(source.with_name("README.md")): report["protocol_sha256"],
                     str(Path(__file__).resolve()): report["runner_sha256"]}
        if "uninstrumented" not in run([driver, "--version"]):
            raise RuntimeError("performance experiment requires an uninstrumented producer")
        def instructions(path):
            _, sep, body = run(["objdump", "-dr", "-j", ".text", path]).partition("Disassembly of section .text:")
            if not sep or not body.strip():
                raise RuntimeError("missing leaf text/relocations")
            return body
        stock_instructions = instructions(stock_object)
        for label in labels:
            pipeline = "hybrid" if label in "ABTV" else "mlir-native"
            optimization = "publication-read-forwarding" if label in "BD" else "none"
            shim_flags = ["--native-shims", "optimized"] if label == "E" else []
            schedule_flags = (["--gemm-output-tiles", "5,3"] if label in "TU" else
                              ["--gemm-output-tiles-peel-n", "5,3"] if label in "VW" else [])
            exe = output / label
            run([driver, source, "--region", "pipeline", "--pipeline", pipeline,
                 "--candidate", "generated-strict", "--optimization", optimization,
                 *shim_flags, *schedule_flags, "-o", exe])
            product = {"pipeline": pipeline, "optimization": optimization,
                       "native_shims": "optimized" if label == "E" else "baseline",
                       "schedule_request": schedule_flags,
                       "executable_sha256": sha(exe), "needed": run(["readelf", "-d", exe])}
            instructions_exe = run(["objdump", "-d", "-C", "--no-show-raw-insn", exe])
            forwarded_calls = len(re.findall(r"\b(?:callq?|jmpq?)\s+[0-9a-f]+ <[^>]*SessionAbiV2::readForwarded\(", instructions_exe))
            if bool(forwarded_calls) != (optimization == "publication-read-forwarding"):
                raise RuntimeError("executable does not call the requested read realization")
            product["forwarded_call_sites"] = forwarded_calls
            dependencies = run(["ldd", exe])
            product["loader_resolution"] = dependencies
            if "not found" in dependencies:
                raise RuntimeError("unresolved runtime dependency")
            snapshots[str(exe)] = product["executable_sha256"]
            for line in dependencies.splitlines():
                for word in line.split():
                    if word.startswith("/") and Path(word).is_file():
                        observed = sha(word)
                        if word in snapshots and snapshots[word] != observed:
                            raise RuntimeError("dependency changed during publication")
                        snapshots[word] = observed
            bundle = Path(str(exe) + ".mdslc-private")
            if bundle.is_dir() != (pipeline == "mlir-native" or bool(schedule_flags)):
                raise RuntimeError("selected pipeline did not create exactly its expected artifact bundle")
            needed = re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", product["needed"])
            stock_name = "libmatcore_closed_candidates_isolated_v1.so"
            if bundle.exists():
                manifest = dict(line.split("=", 1) for line in (bundle / "source-pattern.manifest").read_text().splitlines())
                soname = manifest.get("candidate_soname", "")
                schema = ("matcore-source-mlir-native-output-schedule-v1" if schedule_flags else
                          "matcore-source-mlir-native-region-v1") if pipeline == "mlir-native" else (
                          "matcore-source-output-peel-n-v1" if label == "V" else "matcore-source-output-pattern-v1")
                if (manifest.get("schema") != schema or
                        (pipeline == "mlir-native" and manifest.get("compiler_pipeline") != "mlir-native-v1") or
                        manifest.get("optimization") != optimization or
                        manifest.get("candidate") != "generated-strict" or
                        not re.fullmatch(r"libmdslc-pattern-[0-9a-f]{64}\.so", soname) or
                        needed.count(soname) != 1 or stock_name in needed or
                        any(n.startswith("libmdslc-pattern-") and n != soname for n in needed)):
                    raise RuntimeError("selected executable does not own exactly its source-bound candidate")
                resolved = re.search(r"^\s*" + re.escape(soname) + r" => (.+) \(0x[0-9a-f]+\)$", dependencies, re.M)
                if not resolved or Path(resolved[1]).resolve() != (bundle / soname).resolve() or sha(bundle / soname) != manifest.get("dso_sha256"):
                    raise RuntimeError("loader does not resolve the exact freshly issued candidate")
                if not schedule_flags and ((bundle / "gemm.ll").read_bytes() != stock_llvm.read_bytes() or
                                           instructions(bundle / "gemm.o") != stock_instructions):
                    raise RuntimeError("pipeline comparison does not have identical actual leaf computation")
                if schedule_flags and manifest.get("pattern_parameters") != "M:5,N:3,K:untiled":
                    raise RuntimeError("wrong requested scheduled parameters")
                if pipeline == "mlir-native":
                    control = (bundle / "region.control.ll").read_text()
                    reads = len(re.findall(r"call ptr @__mdsl_native_read_v1\(", control))
                    forwarded = len(re.findall(r"call ptr @__mdsl_native_read_forwarded_v1\(", control))
                    if (reads, forwarded) != ((4, 0) if optimization == "none" else (3, 1)):
                        raise RuntimeError("actual selected control has unexpected snapshot/forwarding calls")
                    if control.count("br i1 ") != 10 or control.count("call void @__mdsl_native_complete_v1(") != 1:
                        raise RuntimeError("benchmark control lost an ordered branch/completion")
                    product["checked_reads"] = reads
                    product["checked_forwarded_reads"] = forwarded
                product["bundle_sha256"] = {str(f.relative_to(bundle)): sha(f)
                    for f in bundle.iterdir() if f.is_file()}
                snapshots.update({str(bundle / name): digest
                                  for name, digest in product["bundle_sha256"].items()})
            elif needed.count(stock_name) != 1 or any(n.startswith("libmdslc-pattern-") for n in needed):
                raise RuntimeError("hybrid control did not retain exactly the stock candidate")
            report["products"][label] = product
        if args.phase == "schedules":
            for label in ("T", "U", "V", "W"):
                bundle = Path(str(output / label) + ".mdslc-private")
                leaf = dict(line.split("=", 1) for line in (bundle / "gemm.ll.manifest").read_text().splitlines())
                expected = "output-tiled-peel-n-mkn" if label in "VW" else "output-tiled-mkn"
                if leaf.get("schedule") != expected:
                    raise RuntimeError("scheduled comparison issued the wrong recipe")
                transform = (bundle / "gemm.ll.transform.mlir").read_text()
                if ("transform.loop.peel" in transform) != (label in "VW"):
                    raise RuntimeError("scheduled comparison did not perform requested peeling")
            for a, b in (("T", "U"), ("V", "W")):
                ab, bb = (Path(str(output / label) + ".mdslc-private") for label in (a, b))
                for filename in ("gemm.ll", "gemm.ll.manifest", "gemm.ll.transform.mlir", "gemm.ll.scheduled.mlir"):
                    if (ab / filename).read_bytes() != (bb / filename).read_bytes():
                        raise RuntimeError("scheduled pipeline controls differ: " + filename)
                if instructions(ab / "gemm.o") != instructions(bb / "gemm.o"):
                    raise RuntimeError("scheduled pipeline controls differ in actual leaf instructions")
            c, u, w = (Path(str(output / label) + ".mdslc-private") for label in ("C", "U", "W"))
            if len({(bundle / "region.control.ll").read_bytes() for bundle in (c,u,w)}) != 1:
                raise RuntimeError("schedule selection changed original region control")
            if (u / "gemm.ll.scheduled.mlir").read_bytes() == (w / "gemm.ll.scheduled.mlir").read_bytes():
                raise RuntimeError("non-unit tiled and peeled payloads unexpectedly match")
        if args.phase == "shims":
            c, e = (report["products"][label] for label in labels)
            if c["bundle_sha256"] != e["bundle_sha256"]:
                raise RuntimeError("shim comparison changed mathematical/control/artifact issuance")
            # RUNPATH differences already distinguish executable hashes. Check
            # the actual mechanism in the read bridge, not a hash difference.
            for label in labels:
                assembly = run(["objdump", "-d", "--no-show-raw-insn", output / label])
                body = re.search(r"^[0-9a-f]+ <__mdsl_native_read_v1>:\n(.*?)(?=\n\n)", assembly, re.M | re.S)
                if not body and label == "E":
                    body = re.search(r"^[0-9a-f]+ <__mdsl_native_control_v1>:\n(.*?)(?=\n\n)", assembly, re.M | re.S)
                if not body or "SessionAbiV24readE" not in body[1]:
                    raise RuntimeError("missing actual checked read bridge")
                status_call = "StatuscvbEv" in body[1]
                memcpy_call = "memcpy@plt" in body[1]
                if (status_call, memcpy_call) != ((True, True) if label == "C" else (False, False)):
                    raise RuntimeError("shim mechanism did not change as preregistered")
                report["products"][label]["read_bridge_or_inlined_control"] = body[1]
        report["frozen_files"] = snapshots
        for cell in (0, 1):
            rows = []
            report["cells"][str(cell)] = {"processes": rows}
            orders = tuple(order for a, b in (("T","U"),("V","W"),("T","V"),("U","W"),("C","U"))
                           for order in ((a,b,b,a),(b,a,a,b))) if args.phase == "schedules" else (
                     ("C", "E", "E", "C"), ("E", "C", "C", "E")) if args.phase == "shims" else (
                     ("A", "C", "C", "A"), ("C", "A", "A", "C"),
                      ("A", "B", "B", "A"), ("B", "A", "A", "B")) if args.phase == "baseline" else (
                ("A", "B", "D", "C"), ("B", "C", "A", "D"),
                ("C", "D", "B", "A"), ("D", "A", "C", "B"))
            for block in range(2):
                for group, order in enumerate(orders):
                    for label in order:
                        if any(sha(path) != expected for path, expected in snapshots.items()):
                            raise RuntimeError("frozen source/producer/artifact changed")
                        records = [json.loads(line) for line in run([
                            "taskset", "-c", args.cpu, output / label, cell, args.cpu]).splitlines()]
                        calls = 256 if cell else 8192
                        if len(records) != 6 or any(r["sample"] != i or r["warmup"] != (i == 0)
                                or r["calls"] != calls or r["verified_calls"] != calls
                                or r["cpu"] != args.cpu or r["wall_ns"] <= 0
                                for i, r in enumerate(records)):
                            raise RuntimeError("missing or invalid measured samples")
                        samples = records[1:]
                        rows.append({"label": label, "block": block,
                            "group": block * len(orders) + group, "warmup": records[0],
                            "samples": samples, "ns_per_call": sum(r["wall_ns"] for r in samples)/(5*calls)})
                        save()
            report["cells"][str(cell)]["analysis"] = analyze(rows, labels)
        if any(sha(path) != expected for path, expected in snapshots.items()):
            raise RuntimeError("frozen identity changed after measurement")
        if (run(["git", "-C", repository, "rev-parse", "HEAD"]).strip() != report["repository_head"] or
                run(["git", "-C", repository, "status", "--porcelain"])):
            raise RuntimeError("source checkout changed during measurement")
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "INVALID"
        report["error"] = str(error)
        raise
    finally:
        save()
        print(receipt)


if __name__ == "__main__":
    main()
