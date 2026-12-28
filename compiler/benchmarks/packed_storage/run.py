#!/usr/bin/env python3
"""Collect untimed allocation receipts from independent SDK consumers."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "examples/experimental/attention_residuals.mdsl"
PIN = "3288fc7dbb314bd7064ecb38d366247c4e064047690b619ad59521b5cc3b835b"
CLANG = Path("/usr/bin/clang++-21")
# (projected broadcasts, consumed lhs, folded maps)
SITES = {
    "none": ("", "", ""),
    "reuse-last-use": ("", "6,7,12,16,20,22", ""),
    "project-broadcast": ("9,15,19", "", ""),
    "project-then-reuse": ("9,15,19", "6,7,12,22", ""),
    "fuse-map-sum": ("", "", "4,22"),
}
RETIRE = {"none": 23, "project-then-reuse": 16}


def require(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fields(path):
    result = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        require(key and sep and key not in result, f"{path}: bad {key!r}")
        result[key] = value
    return result


def check(record, **expected):
    for key, value in expected.items():
        require(record[key] == value, f"{key}: expected {value}, got {record[key]}")


def inspect(lib, policy, retire, pins):
    bundle = lib.with_name(lib.name + ".mdslc-private")
    shared = fields(bundle / "shared-region.manifest")
    manifest = bundle / "source-pattern.manifest"
    m = fields(manifest)
    check(m, schema="matcore-source-mlir-native-general-tensor-v1",
          candidate="generated-strict", compiler_pipeline="mlir-native-v1",
          source_authority="authenticated_in_process_source_closure",
          manifest_authority="inspection_only_never_imported",
          optimization=policy, region_name_hex=b"pipeline".hex(),
          stage_count="52" if policy == "fuse-map-sum" else "51",
          target="x86_64-pc-linux-gnu", toolchain="21.1.8", address_sanitizer="off",
          unary_exp_profile="explicit_host_libm_f32", provider_sha256="none",
          accelerator_count="0", **pins)
    check(shared, schema="matcore-region-library-v1", soname=lib.name,
          library_sha256=sha(lib), source_candidate_sha256=m["dso_sha256"],
          authority="inspection_only_never_imported")
    keys = ("projected_broadcast_frontiers", "reuse_lhs_frontiers", "fused_map_frontiers")
    require(tuple(m.get(k, "") for k in keys) == SITES[policy], f"{lib}: sites")
    handles = m.get("retired_tensor_handles", "")
    count = len(handles.split(",")) if handles else 0
    require(count == (RETIRE[policy] if retire else 0), f"{lib}: retirement")
    calls = (bundle / "region.control.ll").read_text().count("call void @__mdsl_native_retire_v1(")
    require(calls == count, f"{lib}: retirement calls")
    check(m, object_sha256=sha(bundle / "math.o"), llvm_sha256=sha(bundle / "math.ll"),
          region_control_llvm_sha256=sha(bundle / "region.control.ll"),
          dso_sha256=sha(bundle / m["candidate_soname"]))
    stages = {m[f"stage_{i}_name"]: m[f"stage_{i}_sha256"] for i in range(int(m["stage_count"]))}
    other = {manifest.name, "shared-region.manifest", "math.o", m["candidate_soname"]}
    require(len(stages) == int(m["stage_count"]) and
            set(stages) == {p.name for p in bundle.iterdir() if p.is_file()} - other,
            f"{lib}: stage inventory")
    require(("tensor.ll.fused.mlir" in stages) == (policy == "fuse-map-sum"), "fusion stage")
    for name, digest in stages.items():
        require(sha(bundle / name) == digest, f"stage mismatch: {name}")
    return dict(source=m["source_context_sha256"], binding=m["binding_sha256"],
                manifest=sha(manifest), library=sha(lib), control=m["region_control_llvm_sha256"],
                math=m["object_sha256"], retired=count, entry=shared["entry"])


def verify_row(record):
    """Independently account for every request, return point and release."""
    events = [tuple(map(int, item.split(":"))) for item in record.pop("requests").split(";")]
    row = {k: int(v) for k, v in record.items()}
    life = {}
    for start, stop, size in events:
        require(0 < start < stop and size >= 0, "invalid lifetime")
        life[start] = size
        life[stop] = -size
    n = len(events)
    require(n == row["allocs"] and sorted(life) == list(range(1, 2 * n + 1)), "event inventory")
    require(0 < row["return_tick"] < 2 * n, "missing owning result")
    require(all(start <= row["return_tick"] for start, _, _ in events), "post-return allocation")
    live = [0]
    for tick in sorted(life):
        live.append(live[-1] + life[tick])
    require(live[-1] == 0 and min(live) == 0, "unbalanced releases")
    check(row, requested_B=sum(b for _, _, b in events), peak_live_B=max(live),
          result_live_B=live[row["return_tick"]],
          input_sized_requests=sum(b == row["input_elements"] * 4 for _, _, b in events))
    return row


def measure(run, policy, retire, out, unit, sdk, pins, objects):
    arm = policy + ("+retire" if retire else "")
    folder = out / arm
    folder.mkdir()
    lib = folder / "libaggregate.so"
    run([sdk / "bin/mdslc-region", unit, "--region", "pipeline", "--pipeline", "mlir-native",
         "--candidate", "generated-strict", "--native-shims", "baseline", "--optimization",
         policy, *(["--retire-temporaries"] if retire else []), "--shared-region", "-o", lib])
    record = inspect(lib, policy, retire, pins)
    for obj in objects:
        app = folder / obj.stem
        run([CLANG, "--no-default-config", "-fno-lto", obj, lib, "-Xlinker", "-rpath",
             "-Xlinker", folder, "-lm", "-o", app])
        deps = run(["/usr/bin/ldd", app])
        for dep in (lib, sdk / "lib/libmatcore_runtime.so.0"):
            paths = [l.split(" => ", 1)[1].rsplit(" (", 1)[0] for l in deps.splitlines()
                     if l.strip().startswith(dep.name + " => ")]
            require(len(paths) == 1 and dep.samefile(paths[0]), f"{app}: {dep} not loaded")
        text = run([app])
        record[obj.stem] = sha(app)
        if obj.stem == "ordinary":
            require(text == "packed attention residuals passed\n", "example oracle")
        else:
            rows = [verify_row(r) for r in csv.DictReader(io.StringIO(text))]
            require([r["input_elements"] for r in rows] == [1024, 32768], "shape drift")
            record["requests"] = rows
    return arm, record


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk", type=Path, required=True, help="experimental CPU SDK prefix")
    ap.add_argument("--driver-sha256", required=True, help="digest of installed mdslc-region")
    ap.add_argument("--out", type=Path, required=True, help="fresh output directory")
    args = ap.parse_args()
    require(platform.system() == "Linux" and platform.machine() == "x86_64", "Linux x86-64 only")
    sdk, out = args.sdk.resolve(strict=True), args.out.resolve()
    require(not any(c in str(out) for c in ":;$\n"), "invalid RUNPATH")
    driver = sdk / "bin/mdslc-region"
    require(sha(driver) == args.driver_sha256 and sha(SOURCE) == PIN, "driver or example drift")
    out.mkdir()
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": str(out)}

    def run(cmd):
        argv = list(map(str, cmd))
        p = subprocess.run(argv, cwd=out, env=env, text=True, capture_output=True, timeout=120)
        with (out / "log.jsonl").open("a") as f:
            print(json.dumps(dict(argv=argv, stdout=p.stdout, stderr=p.stderr, exit=p.returncode)), file=f)
        require(p.returncode == 0, f"{argv[0]}: {p.stderr}; see log.jsonl")
        return p.stdout

    require("21.1.8" in run([CLANG, "--version"]), "wrong Clang")
    kit = sdk / "lib/mdslc/experimental-regions/libmatcore_closed_candidates_source_general_v1.a"
    pins = dict(relink_kit_sha256=sha(kit), clang_sha256=sha(CLANG),
                public_header_sha256=sha(sdk / "include/matcore/region.h"),
                canonical_runtime_sha256=sha(sdk / "lib/libmatcore_runtime.so.0"))

    body, split, test = SOURCE.read_text().partition("\n\n#include <bit>")
    require(split and body.endswith("  return m::complete();\n}"), "producer boundary")
    src = out / "source"
    src.mkdir()
    unit = src / "aggregate.mdsl"
    unit.write_text(body + "\n")
    declaration = body.split(" noexcept {", 1)[0].replace("MATCORE_REGION ", "")
    (src / "packed.h").write_text(declaration + " noexcept;\n")
    (src / "ordinary.cpp").write_text('#include "packed.h"' + split + test)
    objects = []
    for cpp in (src / "ordinary.cpp", HERE / "probe.cpp"):
        obj = out / (cpp.stem + ".o")
        run([CLANG, "--no-default-config", "-std=c++20", "-O2", "-march=x86-64",
             "-ffp-model=strict", "-ffp-contract=off", "-fno-lto", "-I", sdk / "include",
             "-I", src, "-c", cpp, "-o", obj])
        objects.append(obj)

    records = {}
    for retire, policies in ((False, SITES), (True, RETIRE)):
        for policy in policies:
            arm, rec = measure(run, policy, retire, out, unit, sdk, pins, objects)
            records[arm] = rec
            if retire:
                ref = records[policy]
                require(ref["math"] == rec["math"] and ref["control"] != rec["control"],
                        f"{policy}: wrong retirement isolation")
            print(arm, rec["requests"], flush=True)
    for key in ("source", "entry"):
        require(len({record[key] for record in records.values()}) == 1, f"{key} changed")
    require(len({r["binding"] for r in records.values()}) == len(records), "repeated binding")
    report = dict(driver=sha(driver), example=PIN, region=sha(unit), sdk=pins, arms=records,
                  script=sha(Path(__file__)), probe=sha(HERE / "probe.cpp"), log=sha(out / "log.jsonl"))
    (out / "requests.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
