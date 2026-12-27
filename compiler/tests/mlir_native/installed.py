#!/usr/bin/env python3
"""Exercise a physically relocated SDK, not relocation of already-linked executables."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("b1_owned_artifact_checks", Path(__file__).with_name("run.py"))
b1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b1)


def relpath(name):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"expected a relative package install directory: {name!r}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cmake", "build", "compiler-source", "avx2-probe"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("bindir", "libdir", "includedir"):
        parser.add_argument("--" + name, type=relpath, required=True)
    args = parser.parse_args()
    build = args.build.resolve(strict=True)
    source = (args.compiler_source / "examples/experimental/two_gemm.mdsl").resolve(strict=True)
    root = Path(tempfile.mkdtemp(prefix="mdslc-installed-b1-")).resolve()
    # No existing directory is adopted and nothing is recursively removed. A
    # private DESTDIR keeps even an absolute install destination out of the host.
    stage, sdk = root / "destdir", root / "relocated SDK"
    consumer, output, working = root / "consumer", root / "issued", root / "working"
    for directory in (stage, consumer, output, working):
        directory.mkdir()
    print("Installed MLIR-native evidence (retained):", root, flush=True)
    env = {k: v for k, v in b1.ENV.items() if not k.startswith("LD_") and k not in {
        "DESTDIR", "CMAKE_INSTALL_MODE", "CMAKE_INSTALL_PREFIX", "CMAKE_PREFIX_PATH",
        "CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH", "GCC_EXEC_PREFIX"}}

    def run(argv, *, changes=None, negative=False):
        result = subprocess.run([str(s) for s in argv], cwd=working, capture_output=True,
                                text=True, env={**env, **(changes or {})}, timeout=180)
        b1.sanitizer_clean(result.stderr)
        b1.require(result.returncode == 1 if negative else result.returncode == 0,
                   f"{argv}: exit {result.returncode}\n{result.stdout}\n{result.stderr}")
        return result

    run([args.cmake.resolve(strict=True), "--install", build, "--prefix", "/b1-sdk"],
        changes={"DESTDIR": str(stage)})
    original = stage / "b1-sdk"
    original.rename(sdk)
    b1.require(not original.exists(), "unrelocated prefix still present")
    driver = sdk / args.bindir / "mdslc-region"
    private = sdk / args.libdir / "mdslc/experimental-regions"
    runtime = sdk / args.libdir / "libmatcore_runtime.so.0"
    stock = private / b1.STOCK
    kit = private / "libmatcore_closed_candidates_source_pattern_v1.a"
    headers = sdk / args.includedir / "matcore"
    sdk_files = {"driver": driver, "stock_candidates_sha256": stock, "canonical_runtime_sha256": runtime,
                 "relink_kit_sha256": kit, "exports_sha256": private / "private_runtime_v2.exports",
                 "public_header_sha256": headers / "region.h", "storage_header_sha256": headers / "detail/region_storage.h",
                 "private_header_sha256": private / "include/closed_host_v1.h"}
    for f in sdk_files.values():
        b1.require(f.resolve(strict=True).is_relative_to(sdk), f"SDK input resolves outside relocated prefix: {f}")
    sdk_hashes = {key: b1.sha(path) for key, path in sdk_files.items()}
    fixture = consumer / "two_gemm.mdsl"
    shutil.copyfile(source, fixture)
    frozen = {source: b1.sha(source), fixture: b1.sha(fixture)}
    b1.require(frozen[source] == frozen[fixture], "consumer source copy differs from original")
    for name in ("forward.mdsl", "forward_oracle.h", "avx2_wide.mdsl", "avx2_case.h"):
        original_file = args.compiler_source / "tests/mlir_native" / name
        copy = consumer / name
        shutil.copyfile(original_file, copy)
        frozen[original_file], frozen[copy] = b1.sha(original_file), b1.sha(copy)
        b1.require(frozen[original_file] == frozen[copy], "forwarding consumer source copy differs")
    pair_source = consumer / "strict_fused_pair.mdsl"
    shutil.copyfile(args.compiler_source / "tests/closed_driver/strict_fused_pair.mdsl", pair_source)
    frozen[pair_source] = b1.sha(pair_source)
    sanitized = b1.producer_sanitized(run([driver, "--version"]).stdout)
    report = {"installed_driver": str(driver), "installed_sha256": sdk_hashes,
              "producer_sanitized": sanitized, "products": {}}
    evidence = root / "evidence.json"
    # An alias outside the relocated tree still selects the physical SDK.
    driver_alias = root / "sdk alias"
    driver_alias.symlink_to(driver)

    def compile_args(pipeline, exe, consumer_source=fixture, opt="none"):
        return [driver, consumer_source, "--region", "pipeline", "--pipeline", pipeline, "--candidate",
                "generated-strict", "--optimization", opt, "-o", exe]

    for label, pipeline, consumer_source, opt, flags, schedule in [
            ("hybrid","hybrid",fixture,"none",[],"scalar-mnk"),
            ("mlir-native","mlir-native",fixture,"none",[],"scalar-mnk"),
            ("mlir-native-forward","mlir-native",consumer / "forward.mdsl","publication-read-forwarding",[],"scalar-mnk"),
            ("native-tiled-shims","mlir-native",fixture,"none",
             ["--native-shims","optimized","--gemm-output-tiles","5,3"],"output-tiled-mkn"),
            ("native-peeled-forward-shims","mlir-native",consumer / "forward.mdsl","publication-read-forwarding",
             ["--native-shims","optimized","--gemm-output-tiles-peel-n","5,3"],"output-tiled-peel-n-mkn")]:
        exe = output / label
        argv = compile_args(pipeline, exe, consumer_source, opt)
        if label == "mlir-native":
            argv[0] = driver_alias
        run([*argv, *flags])
        bundle = Path(str(exe) + ".mdslc-private")
        if pipeline == "hybrid":
            b1.require(not bundle.exists() and b1.needed(exe).count(b1.STOCK) == 1 and not any(
                       n.startswith("libmdslc-pattern-") for n in b1.needed(exe)), "hybrid linked foreign instance")
            candidate = stock
        else:
            matched_llvm = matched_object = None
            if schedule != "scalar-mnk":
                control = output / (label + "-hybrid-control")
                run([*compile_args("hybrid", control, consumer_source, opt), *flags[2:]])
                b1.require(run([control]).stdout == run([exe]).stdout,
                           "relocated scheduled hybrid/native independent oracles differ")
                control_bundle = Path(str(control) + ".mdslc-private")
                matched_llvm, matched_object = control_bundle / "gemm.ll", control_bundle / "gemm.o"
                frozen[control] = b1.sha(control)
                for f in control_bundle.iterdir():
                    if f.is_file():
                        frozen[f] = b1.sha(f)
            result = b1.manifest_and_code(exe, "pipeline", matched_llvm, matched_object, sanitized, optimization=opt,
                                          guards=9 if opt == "none" else 10, schedule=schedule)
            if opt != "none":
                b1.require((bundle / "region.control.ll").read_text().count(
                    "call ptr @__mdsl_native_read_forwarded_v1(") == 1, "installed forward was not selected")
            manifest = result["record"]
            for key, digest in sdk_hashes.items():
                if key != "driver":
                    b1.require(manifest[key] == digest, f"issued candidate did not bind relocated SDK input: {key}")
            candidate = bundle / manifest["candidate_soname"]
            for f in bundle.iterdir():
                if f.is_file():
                    frozen[f] = b1.sha(f)
        frozen[exe] = b1.sha(exe)
        answers = []
        cases = ([], ["late-capacity"]) if opt == "none" else ([],)
        for i, argv in enumerate(cases):
            normal = run([exe, *argv])
            b1.require(not normal.stderr, "positive installed execution emitted diagnostics: " + normal.stderr)
            if opt == "none":
                b1.check_output("example", i, normal.stdout)
            else:
                b1.require(normal.stdout == "PASS forwarding: success, late shape, extent priority, subsequent capacity\n",
                           "relocated forward did not run all independent success/failure checks")
            answers.append(normal.stdout)
        # glibc's init records come from the loader actually running this
        # positive executable, not a simulated dependency list from readelf/ldd.
        traced = run([exe], changes={"LD_DEBUG": "libs"})
        b1.require(traced.stdout == answers[0], "loader-traced actual invocation changed source output")
        loaded = [Path(s).resolve(strict=True) for s in re.findall(
            r"^\s*\d+:\s+calling init:\s+(/[^\n]+?)\s*$", traced.stderr, re.M)]
        expected = {runtime.resolve(strict=True), candidate.resolve(strict=True)}
        matcore = [p for p in loaded if p.name.startswith(("libmatcore_runtime.so", "libmatcore_closed_candidates_",
                                                            "libmdslc-pattern-"))]
        b1.require(set(matcore) == expected and len(matcore) == 2,
                   f"wrong initialized runtime/candidate: observed {matcore}, expected {expected}")
        report["products"][label] = {"sha256": frozen[exe], "loader_initialized": sorted(map(str, matcore)),
                                     "success_and_failure": answers}
        evidence.write_text(json.dumps(report, indent=2) + "\n")
    b1.require(report["products"]["hybrid"]["success_and_failure"] ==
               report["products"]["mlir-native"]["success_and_failure"], "installed A/B traces differ")
    import fused
    pair_exe = output / "native-fused-pair"
    pair_flags = [driver, pair_source, "--region", "strict_fused_pipeline", "--pipeline", "mlir-native",
                  "--candidate", "generated-strict", "--optimization", "strict-fused-pair", "--native-shims", "optimized"]
    run([*pair_flags, "-o", pair_exe])
    b1.check_output("strict", 0, run([pair_exe]).stdout)
    pair_record = fused.check_pair(pair_exe)
    traced_pair = run([pair_exe], changes={"LD_DEBUG": "libs"})
    b1.check_output("strict", 0, traced_pair.stdout)
    loaded_pair = [Path(s).resolve(strict=True) for s in re.findall(
        r"^\s*\d+:\s+calling init:\s+(/[^\n]+?)\s*$", traced_pair.stderr, re.M)]
    pair_owners = [p for p in loaded_pair if p.name.startswith(("libmatcore_runtime.so",
                   "libmatcore_closed_candidates_", "libmdslc-pattern-"))]
    pair_dso = Path(str(pair_exe) + ".mdslc-private") / pair_record["candidate_soname"]
    b1.require(len(pair_owners) == 2 and set(pair_owners) ==
               {runtime.resolve(strict=True), pair_dso.resolve(strict=True)},
               "relocated native pair loaded the wrong actual runtime/leaf owners")
    pair_kit = private / "libmatcore_closed_candidates_source_pair_v1.a"
    b1.require(pair_record["relink_kit_sha256"] == b1.sha(pair_kit), "relocated pair did not bind its pair-only kit")
    frozen[pair_kit] = b1.sha(pair_kit)
    frozen[pair_exe] = b1.sha(pair_exe)
    for f in Path(str(pair_exe) + ".mdslc-private").iterdir():
        if f.is_file():
            frozen[f] = b1.sha(f)
    parked_pair = root / "temporarily-parked-pair-kit.a"
    pair_kit.rename(parked_pair)
    try:
        refusal = output / "refused-no-pair-kit"
        failed = run([*pair_flags, "-o", refusal], negative=True)
        b1.require(str(pair_kit) in failed.stderr and not refusal.exists() and
                   not Path(str(refusal) + ".mdslc-private").exists(), "missing pair kit did not fail closed")
        # Removing the pair-only slot must not break independent scalar issuance.
        scalar = output / "scalar-without-pair-kit"
        run(compile_args("mlir-native", scalar))
        b1.check_output("example", 0, run([scalar]).stdout)
    finally:
        parked_pair.rename(pair_kit)
    report["native_pair"] = pair_record
    report["native_pair_initialized_owners"] = sorted(map(str, pair_owners))
    report["missing_pair_kit_refused_scalar_preserved"] = True
    import avx2
    isa_kit = private / "libmatcore_closed_candidates_source_avx2_v1.a"
    isa_exe = output / "native-avx2"
    isa_args = [driver, consumer/"avx2_wide.mdsl", "--pipeline", "mlir-native", "--candidate",
                "generated-strict-avx2", "--region", "avx2_pipeline", "--optimization", "none"]
    run([*isa_args,"-o",isa_exe])
    isa_record = avx2.product(isa_exe,"avx2_pipeline",sanitized)
    for field, digest in sdk_hashes.items():
        if field not in ("driver","relink_kit_sha256"):
            b1.require(isa_record[field]==digest,"relocated AVX2 SDK owner differs: "+field)
    b1.require(isa_kit.resolve(strict=True).is_relative_to(sdk) and
               isa_record["relink_kit_sha256"]==b1.sha(isa_kit), "relocated AVX2 lost its own kit")
    capability = "available" if avx2.supported(args.avx2_probe) else "unavailable"
    isa_trace = run([isa_exe,capability],changes={"LD_DEBUG":"libs"})
    b1.require(isa_trace.stdout.startswith("AVX2 source "+capability+":"),"wrong installed AVX2 execution outcome")
    isa_bundle = Path(str(isa_exe)+".mdslc-private")
    owners = [Path(s).resolve(strict=True) for s in re.findall(
        r"^\s*\d+:\s+calling init:\s+(/[^\n]+?)\s*$", isa_trace.stderr, re.M)
        if Path(s).name.startswith(("libmatcore_runtime.so","libmatcore_closed_candidates_","libmdslc-pattern-"))]
    b1.require(len(owners)==2 and set(owners)=={runtime.resolve(),(isa_bundle/isa_record["candidate_soname"]).resolve()},
               "installed AVX2 loaded a different runtime/leaf owner")
    for f in [isa_kit,isa_exe,*isa_bundle.iterdir()]:
        if f.is_file():
            frozen[f]=b1.sha(f)
    parked_isa=root/"parked-avx2-kit.a"
    isa_kit.rename(parked_isa)
    try:
        refused=output/"refused-no-avx2-kit"
        failed=run([*isa_args,"-o",refused],negative=True)
        b1.require(str(isa_kit) in failed.stderr and not refused.exists() and
                   not Path(str(refused)+".mdslc-private").exists(),"missing installed AVX2 kit did not fail closed")
    finally:
        parked_isa.rename(isa_kit)
    report["native_avx2"]={"record":isa_record,"hardware":capability,"loader_initialized":sorted(map(str,owners)),
                           "missing_kit_refused":True}
    # The producer build remains on disk. A moved, scratch-package-only
    # relink kit must be diagnosed, not silently taken from the build tree.
    parked = root / "temporarily-parked-relink-kit.a"
    refused = output / "refused-no-kit"
    b1.require(not parked.exists(), "test-owned parking path already exists")
    kit.rename(parked)
    try:
        failed = run(compile_args("mlir-native", refused), negative=True)
        b1.require("invalid or oversized compiler artifact: " + str(kit) in failed.stderr and
                   not refused.exists() and not Path(str(refused) + ".mdslc-private").exists(),
                   "missing installed relink kit did not fail closed: " + failed.stderr)
    finally:
        parked.rename(kit)
    for key, f in sdk_files.items():
        b1.require(b1.sha(f) == sdk_hashes[key], f"relocated SDK artifact changed: {f}")
    for f, digest in frozen.items():
        b1.require(b1.sha(f) == digest, f"input or issued instance changed: {f}")
    report["missing_kit_refused"] = True
    report["consumer_source_sha256"] = frozen[fixture]
    evidence.write_text(json.dumps(report, indent=2) + "\n")
    print("Relocated SDK: A/B public success + late failure, initialized owners and missing-kit refusal verified")


if __name__ == "__main__":
    main()
