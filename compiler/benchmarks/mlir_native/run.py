#!/usr/bin/env python3
"""Bounded, unfiltered source-region comparison; see preregistered README."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import secrets
import subprocess
import tempfile
import private_outputs as po


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


WILLIAMS = ("ABDC", "BCAD", "CDBA", "DACB")
AVX2_SOURCE_SHA = "858d37621c5912f1dd059b00979f7039309da9447af19d1e6c66e29e43cf6fe1"
AVX2_MEASURE_SHA = "67f63138d35132aa602415943f2975a3a5d6a059a44c615d2abb1b53aa90598c"


def avx2_fixture(source_sha, measure_sha):
    if (source_sha, measure_sha) != (AVX2_SOURCE_SHA, AVX2_MEASURE_SHA):
        raise ValueError("AVX2 comparison requires the original observable-C source and measurement/oracle")


def shell_request(assembly, reachable, wide):
    # The pinned baseline shell passes one byte (Options::candidate) in ESI,
    # not a runtime report. Match the actual call and stack slot, not a stray
    # immediate elsewhere. A new compiler encoding needs independent review.
    owners = []
    for block in assembly.split("\n\n"):
        head = re.search(r"^[0-9a-f]+ <([^>]+)>:$", block, re.M)
        if not head or head[1] not in reachable:
            continue
        ops = re.findall(r"^\s*[0-9a-f]+:\s+(.+)$", block, re.M)
        for i, op in enumerate(ops):
            if not re.fullmatch(r"callq?\s+[0-9a-f]+ <_ZN7matcore5mdslc7runtime14closed_host_v112SessionAbiV2C[12]ENS2_7OptionsE>", op):
                continue
            setup = "\n".join(ops[max(i-3,0):i])
            args = re.fullmatch(r"movb\s+\$0x([0-9a-f]+),(-0x[0-9a-f]+\(%rbp\))\nmovzbl\s+\2,%esi\nlea\s+-0x[0-9a-f]+\(%rbp\),%rdi", setup)
            if not args or int(args[1],16) != (7 if wide else 2):
                raise ValueError("unverified or incorrect forced Session policy in benchmark shell")
            owners.append(head[1])
    if len(owners) != 1:
        raise ValueError("expected one reachable forced Session policy constructor call")
    return owners[0]


def analyze(rows, labels, *, fusion=False, avx2=False, commands=None, output=None, cell=None, pinned_cpu=None):
    if fusion or avx2:
        expected = [(block, 4*block + group, label) for block in range(2)
                    for group, order in enumerate(WILLIAMS) for label in order]
        if labels != ("A", "B", "C", "D") or [
                (r["block"], r["group"], r["label"]) for r in rows] != expected:
            raise ValueError("incomplete or reordered Williams comparison")
        calls, cpu = rows[0]["warmup"]["calls"], rows[0]["warmup"]["cpu"]
        if calls not in (256, 8192) or cpu < 0:
            raise ValueError("invalid Williams workload cell")
        if avx2 and (cell not in (0,1) or cpu != pinned_cpu or calls != (256 if cell else 8192)):
            raise ValueError("AVX2 process belongs to a different cell or CPU")
        tokens = set()
        for offset, row in enumerate(rows):
            records = [row["warmup"], *row["samples"]]
            if avx2:
                index = row["command_index"]
                if (not commands or not output or index != rows[0]["command_index"] + offset or
                        index < 0 or index >= len(commands)):
                    raise ValueError("missing or reordered AVX2 process capture")
                captured = commands[index]
                argv = ["taskset","-c",str(cpu),str(output/row["label"]),str(cell),str(cpu)]
                if (captured["argv"] != argv or captured["returncode"] != 0 or
                        [json.loads(line) for line in captured["stdout"].splitlines()] != records):
                    raise ValueError("AVX2 samples do not match the actual launch command/stdout")
            else:
                token = row["launch_token"]
                if (not re.fullmatch("[0-9a-f]{32}",token) or token in tokens or
                        any(s["launch_token"] != token for s in records)):
                    raise ValueError("stale fusion process token")
                tokens.add(token)
            if (len(records) != 6 or any(s["sample"] != i or s["warmup"] != (i == 0)
                        or s["cpu"] != cpu or s["calls"] != calls or s["verified_calls"] != calls or s["wall_ns"] <= 0
                        for i, s in enumerate(records))):
                raise ValueError("replayed or incomplete Williams process")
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
    if fusion or avx2 or labels in (("C", "E"), ("C", "T", "U", "V", "W")):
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
    p.add_argument("--driver", "--old-driver", type=Path, required=True)
    p.add_argument("--new-driver", type=Path)
    p.add_argument("--new-revision")
    p.add_argument("--new-driver-sha256")
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--phase", choices=("baseline", "factorial", "shims", "schedules", "fusion", "avx2", "private-outputs", "pair-mkn"), default="baseline")
    p.add_argument("--stock-llvm", type=Path)
    p.add_argument("--stock-object", type=Path)
    p.add_argument("--stock-pair-llvm", type=Path)
    p.add_argument("--stock-pair-object", type=Path)
    p.add_argument("--qualified-avx2-driver-sha256")
    p.add_argument("--avx2-preflight-only", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--cpu", type=int, default=2)
    args = p.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        p.error("this experiment is native Linux x64 only")
    if args.cpu not in os.sched_getaffinity(0):
        p.error("requested CPU is not in the allowed affinity mask")
    driver = args.driver.resolve(strict=True)
    mkn = args.phase == "pair-mkn"
    private = args.phase == "private-outputs" or mkn
    fusion = args.phase == "fusion" or private
    avx2 = args.phase == "avx2"
    if avx2 != bool(args.qualified_avx2_driver_sha256) or (avx2 and sha(driver) != args.qualified_avx2_driver_sha256):
        p.error("AVX2 phase requires the independently qualified SHA-256 of this exact driver")
    if args.avx2_preflight_only and not avx2:
        p.error("--avx2-preflight-only is only for --phase avx2")
    if args.preflight_only and not private:
        p.error("--preflight-only requires --phase private-outputs or pair-mkn")
    if any(private != bool(option) for option in (args.new_driver, args.new_revision, args.new_driver_sha256)):
        p.error("supply --new-driver, --new-revision and --new-driver-sha256 exactly for --phase private-outputs or pair-mkn")
    if private == bool(args.stock_llvm) or private == bool(args.stock_object):
        p.error("supply --stock-llvm and --stock-object except for private-outputs or pair-mkn (derived from both builds)")
    if (args.phase == "fusion") != bool(args.stock_pair_llvm) or (args.phase == "fusion") != bool(args.stock_pair_object):
        p.error("supply --stock-pair-llvm and --stock-pair-object exactly for --phase fusion")
    if not private:
        stock_llvm = args.stock_llvm.resolve(strict=True)
        stock_object = args.stock_object.resolve(strict=True)
    environment = {k: v for k, v in os.environ.items() if k not in (
        "LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH", "LIBRARY_PATH", "COMPILER_PATH",
        "GCC_EXEC_PREFIX", "LD_RUN_PATH")}
    environment.update(LC_ALL="C", DEBUGINFOD_URLS="")
    source = Path(__file__).resolve().with_name("pure_pair.mdsl" if fusion else "two_gemm.mdsl")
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
                     str(source.with_name("measure.h")): sha(source.with_name("measure.h")),
                     str(source.with_name("README.md")): report["protocol_sha256"],
                     str(Path(__file__).resolve()): report["runner_sha256"]}
        if not private:
            snapshots.update({str(f): sha(f) for f in (stock_llvm, stock_object)})
        if "uninstrumented" not in run([driver, "--version"]):
            raise RuntimeError("performance experiment requires an uninstrumented producer")
        def instructions(path):
            _, sep, body = run(["objdump", "-dr", "-j", ".text", path]).partition("Disassembly of section .text:")
            if not sep or not body.strip():
                raise RuntimeError("missing leaf text/relocations")
            return body
        if not private:
            stock_instructions = instructions(stock_object)
        if fusion or avx2:
            # Reuse the production test's direct-call walker only: subprocesses
            # and all code inspection still go through this receipt's recorder.
            walker = source.parents[2] / "tests/mlir_native/run.py"
            snapshots[str(walker)] = sha(walker)
            elf = runpy.run_path(str(walker))
        if args.phase == "fusion":
            stock_pair_llvm = args.stock_pair_llvm.resolve(strict=True)
            stock_pair_object = args.stock_pair_object.resolve(strict=True)
            snapshots.update({str(path): sha(path) for path in (stock_pair_llvm, stock_pair_object)})
            pair_instructions = instructions(stock_pair_object)
        if avx2:
            avx2_fixture(sha(source), sha(source.with_name("measure.h")))
            # Use the same qualified build tree, not an arbitrary report/probe.
            regions = driver.parents[1] / "lib/regions"
            build_cache = driver.parents[1] / "CMakeCache.txt"
            cmake_source = re.findall(r"^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$", build_cache.read_text(), re.M)
            if (len(cmake_source) != 1 or "CMAKE_BUILD_TYPE:STRING=Release" not in build_cache.read_text().splitlines() or
                    (stock_llvm, stock_object) != (regions/"strict-normal.ll", regions/"strict-normal.o")):
                raise ValueError("AVX2 phase requires the qualified Release build and its stock scalar leaf")
            compiler = Path(cmake_source[0]).resolve(strict=True)
            producer = compiler.parent
            report["producer_head"] = run(["git","-C",producer,"rev-parse","HEAD"]).strip()
            def verify_avx2_checkouts():
                for root, head in ((producer,report["producer_head"]), (repository,report["repository_head"])):
                    if run(["git","-C",root,"rev-parse","HEAD"]).strip() != head or run(["git","-C",root,"status","--porcelain"]):
                        raise ValueError("AVX2 producer or harness checkout changed")
            verify_avx2_checkouts()
            run(["git","-C",repository,"diff","--exit-code",report["producer_head"],report["repository_head"],
                 "--","compiler",":(exclude)compiler/benchmarks"])
            wide_ll, wide_o = regions/"strict-avx2-normal.ll", regions/"strict-avx2-normal.o"
            probe = driver.with_name("matcore_mlir_native_avx2_report")
            snapshots.update({str(f): sha(f) for f in (build_cache, wide_ll, wide_o, probe)})
            wide_instructions = instructions(wide_o)
            # This test-only shell checks the real requested/actual AVX2
            # report on 129 columns. Unsupported/skip (77) is NOT a pass.
            if run(["taskset", "-c",args.cpu,probe,compiler]).splitlines() != [
                    "AVX2 source available: 129 columns, ordered prefix and exact FP state"]:
                raise ValueError("missing physical forced-AVX2 selection/FP qualification")
        if private:
            report["frozen_files"] = snapshots
            new = args.new_driver.resolve(strict=True)
            po.producer_contrast(sha(driver), sha(new), args.new_driver_sha256, args.new_revision, mkn=mkn)
            po.require(sha(source) == po.OLD_SOURCE and sha(source.with_name("measure.h")) == po.OLD_MEASURE,
                       "not the original pure pair and scalar oracle")
            po.require("uninstrumented" in run([new, "--version"]), "instrumented new driver")
            helper = Path(po.__file__).resolve()
            snapshots.update({str(helper): sha(helper), str(new): sha(new)})
            builds = report["producer_builds"] = {}
            stocks = {}
            for role, tool, rev in (("old", driver, None), ("new", new, args.new_revision)):
                builds[role] = po.build_config(tool, run, snapshots, sha, rev, mkn=mkn)
                lib = tool.parents[1] / "lib"
                ll = lib / "regions/strict-fused-pair-normal.ll"
                obj = ll.with_suffix(".o")
                dso = lib / "libmatcore_closed_candidates_isolated_v1.so"
                kit = lib / "libmatcore_closed_candidates_source_pair_v1.a"
                rt = (lib / "libmatcore_runtime.so.0").resolve(strict=True)
                snapshots.update({str(f): sha(f) for f in (ll, obj, dso, kit, rt)})
                if mkn:
                    sidecars = ("manifest", "semantic.mlir", "structured.mlir", "scheduled.mlir",
                                "bufferized.mlir", "transform.mlir")
                    for suffix in sidecars:
                        path = Path(str(ll) + "." + suffix)
                        snapshots[str(path)] = sha(path)
                stocks[role] = (ll, obj, dso.resolve(strict=True), kit, rt, instructions(obj))
            old_ll, old_obj, old_dso, old_kit, old_rt, old_text = stocks["old"]
            new_ll, new_obj, new_dso, new_kit, new_rt, new_text = stocks["new"]
            po.require(builds["old"]["config"] == builds["new"]["config"], "different producer configuration")
            expected_stock = po.MKN_OLD_STOCK if mkn else (po.OLD_LL, po.OLD_OBJ, po.OLD_STOCK)
            po.require((sha(old_ll), sha(old_obj), sha(old_dso)) == expected_stock
                       and sha(old_rt) == sha(new_rt) == po.OLD_RUNTIME and sha(old_kit) == sha(new_kit),
                       "stale old artifacts or different canonical Runtime/adapter kit")
            if mkn:
                po.require(sha(old_kit) == po.MKN_OLD_KIT and sha(str(old_ll)+".manifest") == po.MKN_OLD_MANIFEST,
                           "not the preserved private-output kit and stage manifest")
                po.mkn_llvm(old_ll.read_bytes(), new_ll.read_bytes())
            else:
                po.ir_contrast(old_ll.read_bytes(), new_ll.read_bytes())
        for label in labels:
            pipeline = "hybrid" if label in "ABTV" else "mlir-native"
            optimization = ("strict-fused-pair" if fusion else "publication-read-forwarding") if label in "BD" else "none"
            wide = avx2 and label in "BD"
            candidate = "generated-strict-avx2" if wide else "generated-strict"
            if avx2:
                optimization = "none"
            tool = driver
            if private:
                role = "old" if label in "AC" else "new"
                tool = driver if role == "old" else new
                stock_pair_llvm, stock_pair_object, stock_dso, kit, expected_rt, pair_instructions = stocks[role]
                optimization = "strict-fused-pair"
            shim_flags = (["--native-shims", "optimized"] if label == "E" else
                         ["--native-shims", "baseline"] if (fusion or avx2) and pipeline == "mlir-native" else [])
            schedule_flags = (["--gemm-output-tiles", "5,3"] if label in "TU" else
                              ["--gemm-output-tiles-peel-n", "5,3"] if label in "VW" else [])
            exe = output / label
            run([tool, source, "--region", "pipeline", "--pipeline", pipeline,
                 "--candidate", candidate, "--optimization", optimization,
                 *shim_flags, *schedule_flags, "-o", exe])
            product = {"pipeline": pipeline, "optimization": optimization, "candidate": candidate,
                       "native_shims": "optimized" if label == "E" else "baseline",
                       "schedule_request": schedule_flags,
                       "executable_sha256": sha(exe), "needed": run(["readelf", "-d", exe])}
            if private:
                product.update(producer=role, driver=str(tool), driver_sha256=sha(tool))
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
                schema = ("matcore-source-mlir-native-strict-avx2-v1" if wide else
                          "matcore-source-mlir-native-output-schedule-v1" if schedule_flags else
                          "matcore-source-mlir-native-fused-pair-v1" if optimization == "strict-fused-pair" else
                          "matcore-source-mlir-native-region-v1") if pipeline == "mlir-native" else (
                          "matcore-source-output-peel-n-v1" if label == "V" else "matcore-source-output-pattern-v1")
                if (manifest.get("schema") != schema or
                        (pipeline == "mlir-native" and manifest.get("compiler_pipeline") != "mlir-native-v1") or
                        manifest.get("optimization") != optimization or
                        manifest.get("candidate") != candidate or
                        not re.fullmatch(r"libmdslc-pattern-[0-9a-f]{64}\.so", soname) or
                        needed.count(soname) != 1 or stock_name in needed or
                        any(n.startswith("libmdslc-pattern-") and n != soname for n in needed)):
                    raise RuntimeError("selected executable does not own exactly its source-bound candidate")
                resolved = re.search(r"^\s*" + re.escape(soname) + r" => (.+) \(0x[0-9a-f]+\)$", dependencies, re.M)
                if not resolved or Path(resolved[1]).resolve() != (bundle / soname).resolve() or sha(bundle / soname) != manifest.get("dso_sha256"):
                    raise RuntimeError("loader does not resolve the exact freshly issued candidate")
                pair = optimization == "strict-fused-pair"
                if not schedule_flags and ((bundle / "gemm.ll").read_bytes() != (wide_ll if wide else stock_pair_llvm if pair else stock_llvm).read_bytes()
                        or instructions(bundle / "gemm.o") != (wide_instructions if wide else pair_instructions if pair else stock_instructions)):
                    raise RuntimeError("pipeline comparison does not have identical actual leaf computation")
                if avx2:
                    raw = (bundle/"source-pattern.manifest").read_bytes()
                    prefix, marker, _ = raw.partition(b"\nbinding_sha256=")
                    domain = b"matcore-source-mlir-native-" + (b"strict-avx2" if wide else b"region") + b"-binding-v1"
                    seal = hashlib.sha256(b"".join(str(len(x)).encode()+b":"+x for x in (domain, prefix+b"\n"))).hexdigest()
                    kit = regions.parent / ("libmatcore_closed_candidates_source_" + ("avx2" if wide else "pattern") + "_v1.a")
                    snapshots[str(kit)] = sha(kit)
                    if (not marker or manifest["binding_sha256"] != seal or soname != f"libmdslc-pattern-{seal}.so" or
                            manifest["relink_kit_sha256"] != sha(kit) or any(manifest[key+"_sha256"] != sha(bundle/name)
                            for key,name in (("llvm","gemm.ll"),("object","gemm.o"),("issuer_manifest","gemm.ll.manifest"),
                                             ("region_structured","region.executable.mlir"),("region_control_llvm","region.control.ll")))):
                        raise ValueError("incorrect source/request binding, relink kit or math/control artifact")
                    leaf_record = elf["fields"](bundle/"gemm.ll.manifest")
                    if ((leaf_record.get("isa"), leaf_record["schedule"]) != (
                            ("avx2","row-contiguous-mkn") if wide else (None,"scalar-mnk")) or
                            leaf_record["profile"] != "strict_f32" or leaf_record["address_sanitizer"] != "off"):
                        raise ValueError("wrong actual strict ISA or schedule")
                    if (bundle/"gemm.o").read_bytes() != (wide_o if wide else stock_object).read_bytes():
                        raise ValueError("native full object differs from requested stock recipe")
                    if wide and (not all(re.search(op, wide_instructions) for op in (r"\bvmulps[^\n]*%ymm",r"\bvaddps[^\n]*%ymm",
                                r"\bvbroadcastss\s+%xmm\d+,%ymm",r"\bvmulss\b",r"\bvaddss\b")) or
                            re.search(r"\bv(?:fma|fnma|fms|fnms|cvtph)|%zmm", wide_instructions)):
                        raise ValueError("missing qualified strict AVX2 body/tail or unexpected ISA")
                if private:
                    po.require(sha(bundle / "gemm.o") == sha(stock_pair_object),
                               "stock/source pair full objects differ")
                    if mkn:
                        po.require(all((bundle/("gemm.ll."+s)).read_bytes() == Path(str(stock_pair_llvm)+"."+s).read_bytes()
                                       for s in sidecars), "stock/source pair issuer or mathematical stages differ")
                if schedule_flags and manifest.get("pattern_parameters") != "M:5,N:3,K:untiled":
                    raise RuntimeError("wrong requested scheduled parameters")
                if pipeline == "mlir-native":
                    control = (bundle / "region.control.ll").read_text()
                    reads = len(re.findall(r"call ptr @__mdsl_native_read_v1\(", control))
                    forwarded = len(re.findall(r"call ptr @__mdsl_native_read_forwarded_v1\(", control))
                    if (reads, forwarded) != ((3, 0) if fusion else (4, 0) if optimization == "none" else (3, 1)):
                        raise RuntimeError("actual selected control has unexpected snapshot/forwarding calls")
                    branches = 8 if pair else 9 if fusion else 10
                    if control.count("br i1 ") != branches or control.count("call void @__mdsl_native_complete_v1(") != 1:
                        raise RuntimeError("benchmark control lost an ordered branch/completion")
                    if fusion or avx2:
                        gemms = control.count("call ptr @__mdsl_native_gemm_v1(")
                        combined = control.count("call ptr @__mdsl_native_fused_pair_v1(")
                        if (gemms, combined) != ((0, 1) if pair else (2, 0)):
                            raise RuntimeError("wrong source-owned single/compound execution path")
                        if pair and (not re.search(r"call ptr @__mdsl_native_fused_pair_v1\(ptr %[^,]+, i64 6, i64 7,", control)
                                or manifest.get("realization") != "strict-fused-pair-row-panel-4"
                                or manifest.get("pattern_parameters") != "none;serial-row-panel-4"):
                            raise RuntimeError("wrong compound frontiers or realized recipe")
                        context = manifest.get("source_context_sha256", "")
                        if (not re.fullmatch("sha256:[0-9a-f]{64}", context) or
                                not private and label == "D" and context != report["products"]["C"]["source_context_sha256"]):
                            raise RuntimeError("different authenticated source context for C/D")
                        product["source_context_sha256"] = context
                        product.update(checked_gemms=gemms, checked_pairs=combined, branches=branches)
                    product["checked_reads"] = reads
                    product["checked_forwarded_reads"] = forwarded
                product["bundle_sha256"] = {str(f.relative_to(bundle)): sha(f)
                    for f in bundle.iterdir() if f.is_file()}
                snapshots.update({str(bundle / name): digest
                                  for name, digest in product["bundle_sha256"].items()})
            elif needed.count(stock_name) != 1 or any(n.startswith("libmdslc-pattern-") for n in needed):
                raise RuntimeError("hybrid control did not retain exactly the stock candidate")
            if fusion or avx2:
                def resolved(name):
                    paths = re.findall(r"^\s*" + re.escape(name) + r" => (.+) \(0x[0-9a-f]+\)$", dependencies, re.M)
                    if len(paths) != 1:
                        raise RuntimeError("missing or ambiguous resolved dependency: " + name)
                    return Path(paths[0]).resolve(strict=True)
                dso = resolved(soname if bundle.is_dir() else stock_name)
                runtime = resolved("libmatcore_runtime.so.0")
                dynamic = run(["readelf", "-d", dso])
                if "(SYMBOLIC)" not in dynamic or dynamic.count("[libmatcore_runtime.so.0]") != 1:
                    raise RuntimeError("candidate did not retain local binding/canonical Runtime ownership")
                product.update(runtime=str(runtime), candidate_dso=str(dso), candidate_dso_sha256=sha(dso))
                if private:
                    po.require(runtime == expected_rt and (dso == stock_dso if not bundle.is_dir() else
                               manifest["canonical_runtime_sha256"] == sha(runtime) and
                               manifest["relink_kit_sha256"] == sha(kit) and
                               manifest["stock_candidates_sha256"] == sha(stock_dso)),
                               "incorrect producer-specific stock/private or Runtime owner")
                elif label != "A":
                    a = report["products"]["A"]
                    if str(runtime) != a["runtime"] or (label == "B" and str(dso) != a["candidate_dso"]):
                        raise RuntimeError("fusion comparison changed its stock/runtime owner")
                    if bundle.is_dir() and (manifest.get("canonical_runtime_sha256") != sha(runtime) or
                            manifest.get("stock_candidates_sha256") != a["candidate_dso_sha256"]):
                        raise RuntimeError("native fusion comparison is bound to different stock/runtime bytes")
                def call_graph(path):
                    return elf["calls"](run(["objdump", "-d", "--no-show-raw-insn", path]))
                host_asm = run(["objdump", "-d", "--no-show-raw-insn", exe])
                host = elf["calls"](host_asm)
                public = [name for name in host if name.startswith("_Z8pipeline") and "." not in name]
                if len(public) != 1:
                    raise RuntimeError("missing or ambiguous public benchmark entry")
                targets = elf["reachable"](host, public)
                imports = [s for s in targets if s.endswith("@plt") and
                           ("SessionAbiV24gemmE" in s or "SessionAbiV219gemmStrictFusedPairE" in s)]
                pair = optimization == "strict-fused-pair"
                leaf = "__matcore_strict_" + ("fused_" if pair else "") + "gemm_f32_v1"
                if wide:
                    leaf = "__matcore_strict_gemm_f32_avx2_v1"
                wrapper = "_mlir_ciface_" + leaf
                symbols = run(["nm", "--defined-only", "--format=posix", dso])
                dso_graph = call_graph(dso)
                if (len(imports) != 1 or ("gemmStrictFusedPair" in imports[0]) != pair or
                        any(len(re.findall("^" + re.escape(s) + " t ", symbols, re.M)) != 1 for s in (leaf, wrapper)) or
                        wrapper not in elf["reachable"](dso_graph, [imports[0].removesuffix("@plt")])):
                    raise RuntimeError("actual public entry does not reach requested checked adapter/leaf")
                product.update(public_entry=public[0], checked_import=imports[0], reached_wrapper=wrapper)
                if avx2:
                    if dso != (bundle/soname if bundle.is_dir() else regions.parent/stock_name).resolve() or runtime != (regions.parent/"libmatcore_runtime.so.0").resolve():
                        raise ValueError("wrong selected build's loader owners")
                    product["forced_policy_shell"] = shell_request(host_asm, targets, wide)
                if private:
                    math = {}
                    for symbol in [wrapper] + ([leaf] if leaf in elf["reachable"](dso_graph, [wrapper]) else []):
                        asm = run(["objdump", "-d", "--no-show-raw-insn", "--disassemble="+symbol, dso])
                        math[symbol] = po.linked_instructions(asm, symbol)
                    product["reached_math_sha256"] = hashlib.sha256(json.dumps(math).encode()).hexdigest()
                    # objcopy only reads the original ELF. A separate section dump
                    # and disposable copy ensure it never rewrites a frozen host.
                    with tempfile.TemporaryDirectory(dir=output) as tmp:
                        dump = Path(tmp) / "host.text"
                        run(["objcopy", "--dump-section", ".text="+str(dump), exe, Path(tmp)/"copy"])
                        po.require(dump.stat().st_size > 0, "empty host text")
                        product["host_text_sha256"] = sha(dump)
            report["products"][label] = product
        if avx2:
            c, d = [Path(str(output/label)+".mdslc-private") for label in "CD"]
            for filename in ("region.control.ll", "region.executable.mlir"):
                if (c/filename).read_bytes() != (d/filename).read_bytes():
                    raise ValueError("candidate selection changed source control/structured graph")
        if private:
            po.bundles(output/"C.mdslc-private", output/"D.mdslc-private", sha, mkn=mkn)
            def check_private_inputs():
                po.require(all(sha(f) == digest for f, digest in snapshots.items()), "changed frozen contrast input")
                roots = {b["source"]: b["head"] for b in builds.values()}
                roots[str(repository)] = report["repository_head"]
                for root, head in roots.items():
                    po.require(run(["git", "-C", root, "rev-parse", "HEAD"]).strip() == head and
                               not run(["git", "-C", root, "status", "--porcelain"]), "producer/harness checkout changed")
            check_private_inputs()
            po.code_contrast(report["products"])
            po.require(old_text != new_text and sha(old_dso) != sha(new_dso), "unexplained unchanged stock object or DSO")
            if args.preflight_only:
                report["status"] = "PREFLIGHT_ONLY"
                return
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
        if args.avx2_preflight_only:
            if any(sha(path) != expected for path, expected in snapshots.items()):
                raise ValueError("frozen input changed during AVX2 preflight")
            verify_avx2_checkouts()
            report["status"] = "PREFLIGHT_ONLY"
            return
        for cell in (0, 1):
            rows = []
            report["cells"][str(cell)] = {"processes": rows}
            orders = tuple(order for a, b in (("T","U"),("V","W"),("T","V"),("U","W"),("C","U"))
                           for order in ((a,b,b,a),(b,a,a,b))) if args.phase == "schedules" else (
                     ("C", "E", "E", "C"), ("E", "C", "C", "E")) if args.phase == "shims" else (
                     ("A", "C", "C", "A"), ("C", "A", "A", "C"),
                      ("A", "B", "B", "A"), ("B", "A", "A", "B")) if args.phase == "baseline" else WILLIAMS
            for block in range(2):
                for group, order in enumerate(orders):
                    for label in order:
                        if any(sha(path) != expected for path, expected in snapshots.items()):
                            raise RuntimeError("frozen source/producer/artifact changed")
                        token = secrets.token_hex(16) if fusion else None
                        stdout = run(["taskset", "-c", args.cpu, output / label, cell, args.cpu, *([token] if token else [])])
                        records = [json.loads(line) for line in stdout.splitlines()]
                        calls = 256 if cell else 8192
                        if len(records) != 6 or any(r["sample"] != i or r["warmup"] != (i == 0)
                                or r["calls"] != calls or r["verified_calls"] != calls
                                or r["cpu"] != args.cpu or r["wall_ns"] <= 0 or (fusion and r.get("launch_token") != token)
                                for i, r in enumerate(records)):
                            raise RuntimeError("missing or invalid measured samples")
                        samples = records[1:]
                        rows.append({"label": label, "block": block,
                            **({"launch_token": token} if token else {}), **({"command_index":len(report["commands"])-1} if avx2 else {}),
                            "group": block * len(orders) + group, "warmup": records[0],
                            "samples": samples, "ns_per_call": sum(r["wall_ns"] for r in samples)/(5*calls)})
                        save()
            report["cells"][str(cell)]["analysis"] = analyze(rows, labels, fusion=fusion, avx2=avx2,
                commands=report["commands"], output=output, cell=cell, pinned_cpu=args.cpu)
        if any(sha(path) != expected for path, expected in snapshots.items()):
            raise RuntimeError("frozen identity changed after measurement")
        if avx2:
            verify_avx2_checkouts()
        if private:
            check_private_inputs()
        if (run(["git", "-C", repository, "rev-parse", "HEAD"]).strip() != report["repository_head"] or
                run(["git", "-C", repository, "status", "--porcelain"])):
            raise RuntimeError("source checkout changed during measurement")
        report["status"] = "complete"
    except po.NoCodeContrast as error:
        report.update(status="NO_MACHINE_CODE_CONTRAST", reason=str(error))
    except Exception as error:
        report["status"] = "INVALID"
        report["error"] = str(error)
        raise
    finally:
        save()
        print(receipt)


if __name__ == "__main__":
    main()
