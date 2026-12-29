#!/usr/bin/env python3
"""Read a retained local temporal study. Never launches the measured program.

Pass the report digest from your original receipt, not one inferred during
replay. All absolute paths (including the SDK and machine) must still match.
This checks self-consistency of a trusted run, not provenance of foreign files.
"""
import argparse
import csv
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import CELLS, ORDER, require
from installed_regions import receipt, sha, validate


def recover(root, digest, specialized, spatial=False, seeds=False):
    require(sum((specialized, spatial, seeds)) <= 1, "choose one study")
    report = root / "report.json"
    require(sha(report) == digest, "wrong report")
    data = json.loads(report.read_text())
    pins = data["files"]
    require(all(sha(Path(p)) == value for p, value in pins.items()), "input or artifact changed")
    log = root / "log.jsonl"
    logs = [json.loads(s) for s in log.read_text().splitlines()]
    require(pins[str(log)] == sha(log) and all(row["code"] == 0 for row in logs),
            "incomplete execution")
    order = ([row.translate(str.maketrans("NFL", "PVB")) for row in ORDER] if seeds else
             [row.translate(str.maketrans("NF", "UV")) for row in ORDER] if spatial else
             [row.replace("N", "U") for row in ORDER] if specialized else ORDER)
    owners = []
    for arm in order[0][:4]:
        lib = root / f"libadvance{arm}.so"
        bundle = Path(str(lib) + ".mdslc-private")
        opts = {"F": "fuse-map-chain", "U": "unroll-iterate", "V": "vectorize-iterate",
                "P": "vectorize-iterate"}
        pattern = receipt(bundle / "source-pattern.manifest",
                          optimization=opts.get(arm, "none"), region_name_hex=("advance" + arm).encode().hex())
        require(pattern.get("unrolled_iteration_sites") == ("2:4" if arm == "U" else None),
                "wrong specialization")
        require(pattern.get("vectorized_iteration_sites") == ("2" if arm in "PV" else None),
                "wrong coordinate schedule")
        require(pattern.get("borrowed_tensor_reads") == ("1:2" if arm in "PB" else None),
                "wrong seed loan")
        mapped = {p: v for p, v in data["check"]["mappings"].items()
                  if Path(p).name.startswith("libopenblas")}
        expected = {p: v for p, v in pins.items() if Path(p).name.startswith("libopenblas")}
        require((seeds or not expected) and len(expected) <= 1 and mapped == expected and
                pattern["provider_sha256"] == next(iter(expected.values()), "none"),
                "unexpected provider")
        owner = receipt(bundle / "shared-region.manifest",
                        source_candidate_sha256=pattern["dso_sha256"], library_sha256=pins[str(lib)])
        owners.append((owner["entry"], lib))

    cpu = str(data["cpu"])
    runtime = Path(logs[0]["argv"][0]).parents[1] / "lib/libmatcore_runtime.so.0"
    require(str(runtime) in pins and data["check"]["mappings"] == data["measure"]["mappings"],
            "runtime drift")
    tokens = set()
    for mode, row in zip(("check", "measure"), logs[-2:]):
        path = root / (mode + ".txt")
        require(pins[str(path)] == sha(path) and path.read_text() == row["stdout"], "output drift")
        token = row["argv"][5]
        require(re.fullmatch("[0-9a-f]{32}", token) and token not in tokens, "invalid run token")
        tokens.add(token)
        app = root / "compare"
        require(row["argv"] == ["/usr/bin/taskset", "-c", cpu, str(app), mode, token, str(runtime),
                                *(str(arg) for pair in owners for arg in pair)], "wrong launch")
        require(data[mode] == validate(row["stdout"].splitlines(), owners, cpu, token,
                                       app, runtime, mode, CELLS, order, "libadvance"),
                "changed clocks, medians or mappings")
    return data, order


def summarize(root, digest, specialized, spatial=False, seeds=False):
    data, order = recover(root, digest, specialized, spatial, seeds)
    raw = root / "measure.txt"
    summary = {}
    pairs = ("UL", "UF", "RL", "LF", "RF") if specialized else ("LF", "RL", "FN", "LN", "RN", "RF")
    if seeds:
        pairs = ("PV", "BR", "PB", "VR", "PR")
    if spatial:
        pairs = ("VR", "UL", "RL", "VU")
    for cell, (calls, _) in CELLS.items():
        # validate() already checks every arm, position, count and timing triplet.
        batches = {key: [] for key in order[0]}
        for row in csv.reader(raw.read_text().splitlines()):
            if row[0] == cell and row[1] != "0":
                batches[row[2]].append((int(row[4]), int(row[6])))
        arms, contrasts = {}, {}
        for tag, samples in batches.items():
            require(len(samples) == 12, "incomplete arm")
            wall = [elapsed for elapsed, _ in samples]
            rates = [thread / elapsed for elapsed, thread in samples]
            ok = (min(wall) >= 1_000_000 and 5 * max(wall) <= 6 * min(wall) and
                  all(90 * elapsed <= 100 * thread <= 101 * elapsed + 200_000
                      for elapsed, thread in samples))
            arms[tag] = dict(ns=median([v / calls for v in wall]), spread=max(wall) / min(wall),
                             min_ns=min(wall), cpu=[min(rates), max(rates)], ok=ok)
        for a, b in pairs:
            paired = [(x[0], y[0]) for x, y in zip(batches[a], batches[b])]
            ratios = [x / y for x, y in paired]
            verdict = "inconclusive"
            if arms[a]["ok"] and arms[b]["ok"]:
                if all(100 * x <= 95 * y for x, y in paired):
                    verdict = "lower"
                elif all(100 * x >= 105 * y for x, y in paired):
                    verdict = "higher"
            contrasts[a + b] = [median(ratios), min(ratios), max(ratios), verdict]
        summary[cell] = dict(arms=arms, contrasts=contrasts)
    return dict(cells=summary, report=digest, replay=sha(Path(__file__)), raw=sha(raw))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--report-sha256", required=True)
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--specialized", action="store_true")
    study.add_argument("--spatial", action="store_true")
    study.add_argument("--seeds", action="store_true")
    args = parser.parse_args()
    print(json.dumps(summarize(args.root.resolve(strict=True), args.report_sha256, args.specialized,
                               args.spatial, args.seeds),
                     indent=2))
