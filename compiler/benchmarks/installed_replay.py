"""Recheck trusted on-machine receipts and paired contrasts without executing artifacts."""
import csv
import json
from pathlib import Path
import re
from statistics import median

from installed_regions import receipt, require, sha, validate


def recover_trial(root, digest, cells, order, name, verify_arm):
    report = root / "report.json"
    require(sha(report) == digest, "wrong report")
    data = json.loads(report.read_text())
    pins = data["files"]
    require(all(sha(Path(p)) == value for p, value in pins.items()), "input or artifact changed")
    log = root / "log.jsonl"
    logs = [json.loads(s) for s in log.read_text().splitlines()]
    require(pins[str(log)] == sha(log) and all(row["code"] == 0 for row in logs),
            "incomplete execution")
    owners = []
    for arm in order[0][:4]:
        lib = root / f"lib{name}{arm}.so"
        bundle = Path(str(lib) + ".mdslc-private")
        pattern = receipt(bundle / "source-pattern.manifest",
                          region_name_hex=(name + arm).encode().hex())
        verify_arm(arm, lib, pattern, data)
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
                                       app, runtime, mode, cells, order, "lib" + name),
                "changed clocks, medians or mappings")
    return data, order


def paired(root, digest, cells, order, pairs, replay):
    raw = root / "measure.txt"
    summary = {}
    for cell, (calls, _) in cells.items():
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
    return dict(cells=summary, report=digest, replay=sha(replay),
                analysis=sha(Path(__file__)), raw=sha(raw))
