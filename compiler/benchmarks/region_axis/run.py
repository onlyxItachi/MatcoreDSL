#!/usr/bin/env python3
"""Build a checked four-policy MDSLC and C++ comparison with an installed SDK."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
from statistics import median
import subprocess

HERE = Path(__file__).resolve().parent
CXX = Path("/usr/bin/clang++-21")
CELLS = {"small-2x3x4x17": (32768, "1acb8502078a0d85"),
         "large-2x95x8x67": (128, "ed2b14424a02c8ce")}
ORDER = "STUVC STCUV TUSVC UVTCS VCUST CSVTU VUCTS CVSUT SCTVU TSUCV UTVSC".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt(path, **expected):
    fields = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        require(key and sep and key not in fields, f"{path}: invalid field {key!r}")
        fields[key] = value
    for key, value in expected.items():
        require(fields.get(key) == value, f"{path}: expected {key}={value}")
    return fields


def issue(tag, source, out, driver, hashes, run):
    chain = tag in "TU"
    ordered = tag in "UV"
    name = "sdkChain" + tag
    unit = out / "source" / f"chain{tag}.mdsl"
    unit.write_bytes(source.replace(b"sdkChainU", name.encode()))
    lib = out / f"lib{name}.so"
    policy = "fuse-map-chain" if chain else "fuse-map-sum"

    run([driver, unit, "--region", name, "--pipeline", "mlir-native",
         "--native-shims", "baseline", "--candidate", "generated-strict",
         "--optimization", policy, *(["--mapped-sum-input-order"] if ordered else []),
         "--shared-region", "-o", lib])

    bundle = Path(str(lib) + ".mdslc-private")
    m = receipt(bundle / "source-pattern.manifest",
                schema="matcore-source-mlir-native-general-tensor-v1",
                source_authority="authenticated_in_process_source_closure",
                manifest_authority="inspection_only_never_imported",
                compiler_pipeline="mlir-native-v1", candidate="generated-strict",
                realization="source-general-tensor-strict-f32",
                optimization=policy, fused_map_frontiers="3,4" if chain else "4",
                pattern_parameters="none;" + ("mapped-sum-input-order-v1" if ordered else "baseline-only"),
                region_name_hex=name.encode().hex(), target="x86_64-pc-linux-gnu",
                address_sanitizer="off", provider_sha256="none", accelerator_count="0",
                toolchain="21.1.8", stage_count="52", object_sha256=sha(bundle / "math.o"),
                **{k + "_sha256": value for k, value in hashes.items()})
    require(m.get("mapped_input_frontiers") == ("5" if ordered else None), "wrong schedule")
    unrelated = {"retired_tensor_handles", "projected_broadcast_frontiers",
                 "reuse_lhs_frontiers", "carried_reduction_frontiers"}
    require(unrelated.isdisjoint(m), "unexpected optimization in study arm")
    stages = {m[f"stage_{i}_name"]: m[f"stage_{i}_sha256"] for i in range(52)}
    require(len(stages) == 52, "duplicate stage")
    for filename, expected in stages.items():
        require(Path(filename).name == filename and sha(bundle / filename) == expected,
                f"{name}: wrong payload {filename}")

    adapter = "libmdslc-pattern-" + m["binding_sha256"] + ".so"
    require(m["candidate_soname"] == adapter and sha(bundle / adapter) == m["dso_sha256"],
            "wrong candidate")
    shared = receipt(bundle / "shared-region.manifest",
                     schema="matcore-region-library-v1", soname=lib.name,
                     authority="inspection_only_never_imported",
                     source_candidate_sha256=m["dso_sha256"], library_sha256=sha(lib))
    entry = shared["entry"]
    require(entry.startswith(f"_Z{len(name)}{name}"), "wrong entry")
    return lib, entry, stages, m["object_sha256"]


def validate(lines, owners, cpu, token, app, runtime, mode):
    host = lines.pop().split(",")
    require(len(host) == 10 and host[:3] == ["HOST", mode, token] and int(host[3]) > 0 and
            host[7:] == [cpu, cpu, "PASS"], "wrong host receipt")
    headings = [f"OWNER|{symbol}|{path}" for symbol, path in owners]
    require(lines[:4] == headings, "wrong symbol ownership")
    count = 4
    while count < len(lines) and lines[count].startswith("MAP|"):
        count += 1
    require(len(lines) > 2 * count and lines[-count:] == lines[:count], "loaded mappings changed")
    mapped = [Path(line[4:]) for line in lines[4:count]]
    sdk = {p for p in mapped if p.name.startswith(("libsdk", "libmatcore", "libmdslc"))}
    require(len(mapped) == len(set(mapped)) and app in mapped and
            sdk == {runtime.resolve(), *(lib for _, lib in owners)}, "unexpected libraries")
    rows = iter(lines[count:-count])
    summary = {}
    totals = list(map(int, host[4:7]))
    sums = [0, 0, 0]

    for name, (count, checksum) in CELLS.items():
        if mode == "check":
            require(next(rows, None) == f"ORACLE,{name},{checksum}", f"wrong reference for {name}")
            continue
        costs = {arm: [] for arm in ORDER[0]}
        for trial, order in enumerate(ORDER):
            reps = count if trial else count // 8
            for arm in order:
                row = next(rows, "").split(",")
                require(len(row) == 11 and row[:4] == [name, str(trial), arm, str(reps)] and
                        row[7:] == [cpu, cpu, checksum, "PASS"], f"bad batch: {row}")
                raw, mono, thread = map(int, row[4:7])
                require(min(raw, mono, thread) > 0 and abs(raw - mono) * 100 <= raw + 200000,
                        f"invalid clocks: {row}")
                for i, elapsed in enumerate((raw, mono, thread)):
                    sums[i] += elapsed
                if trial:
                    costs[arm].append(raw / reps)
        summary[name] = {arm: median(times) for arm, times in costs.items()}

    require(next(rows, None) is None, "extra data")
    if mode == "measure":
        require(all(s <= t for s, t in zip(sums, totals)) and
                abs(totals[0] - totals[1]) * 100 <= totals[0] + 200000, "inconsistent totals")
    else:
        require(totals == [0, 0, 0], "unexpected timing data")
    return {"mappings": {str(p): sha(p) for p in mapped}, "median_ns_per_call": summary}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--driver-sha256", required=True)
    ap.add_argument("--cpu", type=int, required=True, help="one allowed logical CPU")
    ap.add_argument("--out", type=Path, required=True, help="new disposable output directory")
    ap.add_argument("--measure", action="store_true", help="also time one warm call study")
    args = ap.parse_args()

    require(platform.system() == "Linux" and platform.machine() == "x86_64" and
            args.cpu in os.sched_getaffinity(0), "need Linux x86-64 and an available CPU")
    sdk = args.sdk.resolve(strict=True)
    require(not args.out.is_symlink(), "use a fresh output path")
    out = args.out.resolve()
    root = next((p for p in HERE.parents if (p / ".git").exists()), HERE)
    require(not out.is_relative_to(sdk) and not out.is_relative_to(root),
            "choose output outside the SDK and source tree")
    for path in (sdk, out, HERE):
        require(str(path).isprintable() and not set(":;$|").intersection(str(path)),
                f"unsupported path: {path!r}")

    private = sdk / "lib/mdslc/experimental-regions"
    driver = sdk / "bin/mdslc-region"
    linker = Path("/usr/bin/x86_64-linux-gnu-ld.bfd")
    inputs = dict(canonical_runtime=sdk / "lib/libmatcore_runtime.so.0", clang=CXX, linker=linker,
                  relink_kit=private / "libmatcore_closed_candidates_source_general_v1.a",
                  exports=private / "private_runtime_v2.exports",
                  private_header=private / "include/closed_host_v1.h",
                  stock_candidates=private / "libmatcore_closed_candidates_isolated_v1.so",
                  public_header=sdk / "include/matcore/region.h",
                  storage_header=sdk / "include/matcore/detail/region_storage.h")
    sources = [HERE / n for n in ("api.h", "client.h", "chainU.mdsl", "consumer.cpp",
                                  "direct.cpp", "checked.cpp", "run.py")]
    pins = {p: sha(p) for p in [driver, *sources, *inputs.values()]}
    require(pins[driver] == args.driver_sha256, "wrong mdslc-region digest")
    source = (HERE / "chainU.mdsl").read_bytes()
    require(source.count(b"sdkChainU") == 1 and
            hashlib.sha256(source.replace(b"sdkChainU", b"sdkChain")).hexdigest() ==
            "8d45565a3ff38acf09d24446b763f82286d2b8872962e0d4aa9049e7e6039dcb", "source drift")

    out.mkdir()
    (out / "source").mkdir()
    (out / "source/api.h").write_bytes((HERE / "api.h").read_bytes())
    env = dict(LC_ALL="C", PATH="/usr/bin:/bin", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", TMPDIR=str(out))

    def run(cmd):
        args = list(map(str, cmd))
        proc = subprocess.run(args, cwd=out, env=env, text=True, capture_output=True)
        with (out / "log.jsonl").open("a") as log:
            print(json.dumps(dict(argv=args, code=proc.returncode,
                                  stdout=proc.stdout, stderr=proc.stderr)), file=log)
        require(proc.returncode == 0, f"failed {args}: {proc.stderr[-2000:]}")
        return proc.stdout

    hashes = {k: pins[p] for k, p in inputs.items()}
    arms = {tag: issue(tag, source, out, driver, hashes, run) for tag in "STUV"}
    expected = {"tensor.ll.scheduled.mlir", "tensor.ll", "tensor.ll.manifest",
                "math.ll", "math.leaves.manifest"}
    for alt, base in ("UT", "VS"):
        _, _, a, x = arms[alt]
        _, _, b, y = arms[base]
        require(x != y and a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == expected,
                f"{alt}/{base}: unexpected schedule delta")
    owners = [(entry, lib) for lib, entry, _, _ in arms.values()]
    flags = [CXX, "--no-default-config", "-std=c++20", "-O3", "-march=x86-64",
             "-fno-fast-math", "-ffp-contract=off", "-fno-lto", "-I", sdk / "include"]
    objects = []
    for name in ("consumer", "direct", "checked"):
        obj = out / (name + ".o")
        run([*flags, "-c", HERE / (name + ".cpp"), "-o", obj])
        objects.append(obj)
    app = out / "compare"

    run([*flags, "--ld-path=" + str(linker), *objects, *(lib for _, lib in owners),
         "-ldl", "-Xlinker", "-rpath", "-Xlinker", out, "-o", app])
    pins.update({p: sha(p) for p in out.rglob("*") if p.is_file() and p != out / "log.jsonl"})

    cpu = str(args.cpu)
    report = dict(cpu=args.cpu, environment=env, files={str(p): val for p, val in pins.items()})
    for mode in (["check", "measure"] if args.measure else ["check"]):
        token = secrets.token_hex(16)
        require(all(sha(p) == val for p, val in pins.items()), "pre-run digest drift")
        stdout = run(["/usr/bin/taskset", "-c", cpu, app, mode, token,
                      *(arg for pair in owners for arg in pair)])
        (out / (mode + ".txt")).write_text(stdout)
        report[mode] = validate(stdout.splitlines(), owners, cpu, token, app,
                                inputs["canonical_runtime"], mode)
        require(all(sha(p) == val for p, val in pins.items()), "post-run digest drift")
        require(report["check"]["mappings"] == report[mode]["mappings"], "mapping drift")
    report["files"][str(out / "log.jsonl")] = sha(out / "log.jsonl")
    for mode in ("check", "measure"):
        if mode in report:
            path = out / (mode + ".txt")
            report["files"][str(path)] = sha(path)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.measure:
        print("Descriptive batch medians (ns/call), not a qualification:")
        print(json.dumps(report["measure"]["median_ns_per_call"], indent=2))
    print("PASS", out / "report.json")


if __name__ == "__main__":
    main()
