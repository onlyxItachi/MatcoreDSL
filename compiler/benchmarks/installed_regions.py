"""Shared installed-SDK and external-caller checks for four issued region libraries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import secrets
from statistics import median
import subprocess

CXX = Path("/usr/bin/clang++-21")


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


def issue(name, unit, source, out, driver, hashes, run, *, policy, count,
          fused=None, ordered=None, unrolled=None, vectorized=None, borrowed=None,
          carried=None, sliced=None, streamed=None):
    require((streamed is not None) == (policy == "stream-columns") and
            (streamed is None or (streamed and not any((fused, ordered, unrolled, vectorized,
                                                       borrowed, carried, sliced)))),
            "invalid stream request")
    require((sliced is not None) == (policy == "slice-iterate") and
            (sliced is None or (sliced and not any((fused, ordered, unrolled, vectorized, borrowed, carried)))),
            "invalid slice request")
    require((carried is not None) == (policy == "carry-reductions") and
            (carried is None or (carried and not any((fused, ordered, unrolled, vectorized, borrowed)))),
            "invalid carry request")
    unit = out / "source" / unit
    unit.write_bytes(source)
    lib = out / f"lib{name}.so"

    run([driver, unit, "--region", name, "--pipeline", "mlir-native",
         "--native-shims", "baseline", "--candidate", "generated-strict",
         "--optimization", policy, *(["--mapped-sum-input-order"] if ordered else []),
         *(["--borrow-inputs"] if borrowed else []), "--shared-region", "-o", lib])

    bundle = Path(str(lib) + ".mdslc-private")
    m = receipt(bundle / "source-pattern.manifest",
                schema="matcore-source-mlir-native-general-tensor-v1",
                source_authority="authenticated_in_process_source_closure",
                manifest_authority="inspection_only_never_imported",
                compiler_pipeline="mlir-native-v1", candidate="generated-strict",
                realization="source-general-tensor-strict-f32",
                optimization=policy,
                pattern_parameters="none;" + ("stream-columns-v1" if streamed else
                                              "slice-iterate-right-v1" if sliced else
                                              "strict-reduction-carry-v1" if carried else
                                              "vectorize-iterate-x4-v1" if vectorized else
                                              "unroll-iterate-v1" if unrolled else
                                              "mapped-sum-input-order-v1" if ordered else "baseline-only"),
                region_name_hex=name.encode().hex(), target="x86_64-pc-linux-gnu",
                address_sanitizer="off", accelerator_count="0",
                toolchain="21.1.8", stage_count=str(count), object_sha256=sha(bundle / "math.o"),
                **{k + "_sha256": value for k, value in {"provider": "none", **hashes}.items()})
    require(m.get("fused_map_frontiers") == fused, "wrong fusion coverage")
    require(m.get("mapped_input_frontiers") == ordered, "wrong schedule")
    require(m.get("unrolled_iteration_sites") == unrolled, "wrong iteration count binding")
    require(m.get("vectorized_iteration_sites") == vectorized, "wrong iteration lane binding")
    require(m.get("borrowed_tensor_reads") == borrowed, "wrong borrowed reads")
    require(m.get("carried_reduction_frontiers") == carried, "wrong carried reductions")
    require(m.get("sliced_iteration_sites") == sliced, "wrong row-local coverage")
    require(m.get("streamed_contract_sites") == streamed, "wrong streamed sites")
    unrelated = {"bridged_broadcast_frontiers", "retired_tensor_handles",
                 "projected_broadcast_frontiers", "reuse_lhs_frontiers"}
    require(unrelated.isdisjoint(m), "unexpected optimization in study arm")
    stages = {m[f"stage_{i}_name"]: m[f"stage_{i}_sha256"] for i in range(count)}
    require(len(stages) == count, "duplicate stage")
    for filename, expected in stages.items():
        require(Path(filename).name == filename and sha(bundle / filename) == expected,
                f"{name}: wrong payload {filename}")

    prefix, sep, suffix = (bundle / "source-pattern.manifest").read_bytes().partition(b"\nbinding_sha256=")
    parts = (b"matcore-source-mlir-native-general-tensor-binding-v1", prefix + b"\n")
    identity = hashlib.sha256(b"".join(str(len(s)).encode() + b":" + s for s in parts)).hexdigest()
    require(sep and m["binding_sha256"] == identity, "wrong source-pattern binding")
    # All plan fields, including the site ledger and stage identities, must
    # precede the digest. Only the derived DSO and inspection policy follow.
    require(suffix.splitlines() == [identity.encode(), *(f"{k}={m[k]}".encode() for k in (
        "candidate_soname", "dso_sha256", "manifest_authority"))], "unexpected unbound fields")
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


def validate(lines, owners, cpu, token, app, runtime, mode, cells, order, prefix):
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
    sdk = {p for p in mapped if p.name.startswith((prefix, "libmatcore", "libmdslc"))}
    require(len(mapped) == len(set(mapped)) and app in mapped and
            sdk == {runtime.resolve(), *(lib for _, lib in owners)}, "unexpected libraries")
    rows = iter(lines[count:-count])
    summary = {}
    totals = list(map(int, host[4:7]))
    sums = [0, 0, 0]

    for name, (count, checksum) in cells.items():
        if mode == "check":
            require(next(rows, None) == f"ORACLE,{name},{checksum}", f"wrong reference for {name}")
            continue
        costs = {arm: [] for arm in order[0]}
        for trial, sequence in enumerate(order):
            reps = count if trial else count // 8
            for arm in sequence:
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


def compare(description, here, sources, prepare, cells, order, prefix, *, runtime_arg=False,
            consumer_flags=(), allow_openblas=False):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--sdk", type=Path, required=True)
    ap.add_argument("--driver-sha256", required=True)
    ap.add_argument("--cpu", type=int, required=True, help="one allowed logical CPU")
    ap.add_argument("--out", type=Path, required=True, help="new disposable output directory")
    ap.add_argument("--measure", action="store_true", help="also time one warm call study")
    if allow_openblas:
        ap.add_argument("--openblas", type=Path, help="pin the provider of an OpenBLAS-enabled SDK")
    args = ap.parse_args()

    require(platform.system() == "Linux" and platform.machine() == "x86_64" and
            args.cpu in os.sched_getaffinity(0), "need Linux x86-64 and an available CPU")
    sdk = args.sdk.resolve(strict=True)
    require(not args.out.is_symlink(), "use a fresh output path")
    out = args.out.resolve()
    root = next((p for p in here.parents if (p / ".git").exists()), here)
    require(not out.is_relative_to(sdk) and not out.is_relative_to(root),
            "choose output outside the SDK and source tree")
    for path in (sdk, out, here):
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
    sources = [here / n for n in ("api.h", "client.h", "consumer.cpp", "direct.cpp",
                                  "checked.cpp", "run.py", *sources)]
    sources.append(Path(__file__).resolve())
    if runtime_arg:
        sources.append(Path(__file__).resolve().with_name("installed_trial.h"))
    if allow_openblas and args.openblas:
        provider = args.openblas.resolve(strict=True)
        require(provider.is_file() and provider.name.startswith("libopenblas"), "not an OpenBLAS library")
        inputs["provider"] = provider
    pins = {p: sha(p) for p in [driver, *sources, *inputs.values()]}
    require(pins[driver] == args.driver_sha256, "wrong mdslc-region digest")

    out.mkdir()
    (out / "source").mkdir()
    (out / "source/api.h").write_bytes((here / "api.h").read_bytes())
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
    arms = prepare(out, driver, hashes, run)
    require(len(arms) == 4, "expected four independent source issuances")
    owners = [(entry, lib) for lib, entry, _, _ in arms.values()]
    flags = [CXX, "--no-default-config", "-std=c++20", "-O3", "-march=x86-64",
             "-fno-fast-math", "-ffp-contract=off", "-fno-lto", "-I", sdk / "include"]
    objects = []
    for name in ("consumer", "direct", "checked"):
        obj = out / (name + ".o")
        extra = consumer_flags if name == "consumer" else ()
        run([*flags, *extra, "-c", here / (name + ".cpp"), "-o", obj])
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
                      *([inputs["canonical_runtime"]] if runtime_arg else []),
                      *(arg for pair in owners for arg in pair)])
        (out / (mode + ".txt")).write_text(stdout)
        report[mode] = validate(stdout.splitlines(), owners, cpu, token, app,
                                inputs["canonical_runtime"], mode, cells, order, prefix)
        if allow_openblas:
            loaded = {Path(p) for p in report[mode]["mappings"] if Path(p).name.startswith("libopenblas")}
            expected = {inputs["provider"]} if "provider" in inputs else set()
            require(loaded == expected, "wrong OpenBLAS mapping")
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
