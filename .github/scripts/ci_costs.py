"""Summarize an offline mdslc.actions.v1 snapshot. Durations are seconds, not billed minutes."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import re


# Exact step names: never infer that e.g. "Build and test" is a pure build.
PHASES = {
    "setup_s": {
        "Set up job", "Run actions/checkout@v4", "Install system dependencies",
        "Add the official LLVM 21 repository", "Install the audited compiler tuple",
        "Update Noble package indexes",
        "Install the matching MLIR tuple", "Install the exact Clang tuple",
        "Install the exact Clang and MLIR tuple", "Install independent SPIR-V validation tools",
        "Authenticate native machine and task storage", "Install exact official LLVM, Clang and MLIR 21.1.8",
        "Restore the audited LLVM development archive", "Download and authenticate LLVM 21.1.8",
        "Authenticate and extract LLVM 21.1.8", "Verify coherent LLVM, Clang, Tooling and frontend surface",
        "Download and authenticate RapidJSON 1.1.0", "Locate Visual Studio Build Tools and Windows SDK",
        "Record compiler, linker, SDK and runner environment",
    },
    "configure_s": {
        "Configure", "Configure Release under a space-bearing path", "Configure standalone MDSLC",
        "Configure exact-MLIR Debug validation", "Configure exact-MLIR ASan+UBSan validation",
        "Configure focused TSan runtime validation", "Configure native strict-only production path",
    },
    "build_s": {
        "Build", "Build Release", "Build standalone MDSLC", "Build with bounded parallelism",
        "Build exact-MLIR Debug validation", "Build exact-MLIR ASan+UBSan validation",
        "Build focused TSan runtime validation",
    },
    "test_s": {
        "Test", "Test standalone MDSLC", "Test exact-MLIR Debug validation", "Test exact TSan runtime scope",
        "Run Release tests", "Execute complete closed-source qualification scope",
        "Qualify separate private full-N and tail realization",
        "Qualify separately requested source full-N and tail instances",
    },
    "mixed_s": {
        "Build the verified OpenBLAS 0.3.32 provider", "Prove opt-in production build without test targets",
        "Test focused in-process ASan+UBSan scope", "Re-run relocated external CMake consumer",
        "Configure and validate focused Debug runtime", "Configure and validate focused clang-cl AddressSanitizer",
        "Validate non-default relocated Windows install layout",
    },
}
PHASE = {name: phase for phase, names in PHASES.items() for name in names}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def stamp(value):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", value),
            f"expected whole-second UTC timestamp, got {value!r}")
    return int(datetime.fromisoformat(value[:-1]).replace(tzinfo=timezone.utc).timestamp())


def phases(steps, start, end):
    result = Counter()
    cursor, previous = start, 0
    partitionable = True
    for number, name, begin, finish, conclusion in steps:
        require(type(number) is int and number > previous and isinstance(name, str) and name,
                "invalid step identity/order")
        previous = number
        a, b = stamp(begin), stamp(finish)
        require(a <= b, "negative step interval")
        if conclusion == "skipped":
            continue
        partitionable &= cursor <= a and b <= end
        result[PHASE.get(name, "other_s")] += b - a
        cursor = b
    if not partitionable:
        # Clock skew or overlaps: keep the measured job, not a guessed split.
        return Counter(unallocated_s=end - start, unpartitioned_jobs=1)
    result["unallocated_s"] = end - start - sum(result.values())
    return result


def positive(value):
    return type(value) is int and value > 0


def measure(run, jobs, seen_jobs):
    origin = stamp(run["t"])
    latest = run["a"]
    require(positive(latest) and isinstance(jobs, list), "invalid attempt or job list")
    totals = Counter(runs=1, rows=len(jobs))
    attempts = defaultdict(set)
    earlier, measured, copies = {}, [], {}
    complete = run["c"] == "success"
    executed = set()
    last = origin
    for job in sorted(jobs, key=lambda row: row[3]):
        jid, name, sha, attempt, created, start, end, status, outcome, labels, steps = job
        require(positive(jid) and jid not in seen_jobs and sha == run["h"], f"duplicate or foreign job {jid}")
        seen_jobs.add(jid)
        require(positive(attempt) and attempt <= latest and isinstance(name, str) and name
                and name not in attempts[attempt], f"invalid or ambiguous job {jid}")
        attempts[attempt].add(name)
        require(isinstance(labels, list) and all(isinstance(label, str) for label in labels)
                and isinstance(steps, list), f"invalid job metadata {jid}")
        if attempt == latest:
            complete &= (outcome == "success" and any(s[4] == "success" for s in steps)
                         and all(s[4] in ("skipped", "success") for s in steps))
        created = stamp(created)
        require(created >= origin, f"job predates run: {jid}")
        # GitHub supplies start/end times even when no runner acquired
        # the job. Conditional reusable calls can end *before* creation.
        # Do not repair those timestamps or guess their runner/queue cost.
        if status == "completed" and not steps:
            require(outcome and outcome != "success", f"success without execution: {jid}")
            totals["skipped_jobs" if outcome == "skipped" else "unmeasured_jobs"] += 1
            complete = False
            continue
        if start is not None and stamp(start) < created:
            # filter=all can reissue a prior successful row under a fresh ID.
            prior = earlier.get(name)
            require(prior and prior[5:] == job[5:] and outcome == "success" and stamp(end) <= created,
                    f"negative queue without a proven earlier execution: {jid}")
            copies[jid] = prior[0]
            totals["copies"] += 1
            continue
        if status != "completed" or start is None or end is None:
            require(end is None, f"inconsistent completion: {jid}")
            totals["incomplete_jobs"] += 1
            complete = False
            continue
        start, end = stamp(start), stamp(end)
        require(start <= end, f"negative duration: {jid}")
        if name in earlier:
            require(created >= stamp(earlier[name][6]), f"overlapping attempts: {jid}")
        earlier[name] = job
        counts = phases(steps, start, end)
        counts.update(jobs=1, runner_s=end - start, queue_s=start - created)
        if attempt == 1:
            counts["first_dispatch_s"] = created - origin
        else:
            counts["retry_jobs"] = 1
        if outcome != "success":
            counts["unsuccessful_jobs"] = 1
        executed.add(attempt)
        totals.update(counts)
        measured.append(dict(id=jid, name=name, attempt=attempt, conclusion=outcome, labels=labels, **counts))
        last = max(last, end)
    complete &= len(executed) == latest and all(names == attempts[1] for names in attempts.values())
    return dict(run, totals=totals, jobs=measured, copies=copies,
                time_to_last_listed_success_s=last - origin if complete else None)


def aggregate(runs):
    totals = Counter()
    for run in runs:
        totals.update(run["totals"])
    return totals


def summarize(data):
    require(data["schema"] == "mdslc.actions.v1" and isinstance(data["runs"], list)
            and data["runs"], "expected a nonempty mdslc.actions.v1 snapshot")
    seen_jobs, runs, heads = set(), {}, defaultdict(list)
    for run, jobs in data["runs"]:
        rid = run["i"]
        require(positive(rid) and rid not in runs and positive(run["pr"])
                and re.fullmatch("[0-9a-f]{40}", run["h"])
                and all(isinstance(run[k], str) and run[k] for k in ("n", "e", "c")),
                f"invalid or duplicate run {rid}")
        runs[rid] = measure(run, jobs, seen_jobs)
        heads[run["pr"], run["h"]].append(runs[rid])
    prs = []
    for (pr, head), group in sorted(heads.items()):
        times = [r["time_to_last_listed_success_s"] for r in group]
        span = None
        if None not in times:
            starts = [stamp(r["t"]) for r in group]
            span = max(t + s for t, s in zip(times, starts)) - min(starts)
        prs.append(dict(pr=pr, head=head, totals=aggregate(group), time_to_last_listed_success_s=span))
    return dict(schema="mdslc.actions.costs.v1", observed=data.get("observed"),
                totals=aggregate(runs.values()), prs=prs, runs=list(runs.values()))


def unique_object(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON field")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=argparse.FileType("r", encoding="utf-8"))
    parser.add_argument("--summary", action="store_true", help="print only overall additive counters")
    args = parser.parse_args()
    try:
        with args.receipt:
            report = summarize(json.load(args.receipt, object_pairs_hook=unique_object))
    except (ValueError, TypeError, KeyError, IndexError) as error:
        parser.error(f"invalid receipt: {error}")
    print(json.dumps(report["totals"] if args.summary else report, sort_keys=True))


if __name__ == "__main__":
    main()
