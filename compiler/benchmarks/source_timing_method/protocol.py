"""Frozen P6 experiment; no native execution or filesystem I/O."""
from fractions import Fraction


PRODUCER = "344c254e98ab4b36744c262320c68857b2d5041f"
SEED = 0x4D44534C50310001
HASHES = (0xC39392CACA6A7325, 0x6B1AD7DE1EAAA725)
SCOPE = "source-region-call-return+Result-move;retained-ownership;release-excluded"
CPU = 2
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OMP_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
R, M, N, K = 512, 33, 37, (35, 140)
NS = 1_000_000_000
FLOOR = 1_000_000
PROBE = 20_000_000
LIVE, RAW, ARTIFACT = 64 << 20, 64 << 20, 256 << 20
COLLECT_SEC, PROCESS_SEC, PREP_SEC, AUDIT_SEC = 180, 20, 300, 180
CONTROLS = ["integer-rectangle", "non-fma", "increasing-k", "subnormal-input",
            "underflow-rne", "signed-zero", "overflow-order", "infinity", "nan",
            "zero-m", "zero-n", "zero-k", "input-output-alias",
            "owning-observation-survives-next-call", "shape-failure-before-publication",
            "capacity-failure-before-publication", "caller-fp-restore"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def integer(x, lo=0, hi=(1 << 64) - 1):
    require(type(x) is int and lo <= x <= hi, "invalid integer")
    return x


def exact(x, y):
    require(type(x) is type(y), "wrong type")
    if isinstance(y, dict):
        require(x.keys() == y.keys(), "wrong fields")
        for key in y:
            exact(x[key], y[key])
    elif isinstance(y, list):
        require(len(x) == len(y), "wrong length")
        for a, b in zip(x, y):
            exact(a, b)
    else:
        require(x == y, f"expected {y!r}")


def order():
    return [dict(block=block, pair=p, position=i, role=role, cell=int(role == "H"))
            for block, pairs in (("discovery", ("AB", "HA", "AH", "BA")),
                                 ("confirmation", ("BA", "AH", "HA", "AB")))
            for p, pair in enumerate(pairs) for i, role in enumerate(pair)]


def plan():
    return dict(schema="p6.plan.v1", producer=PRODUCER, cpu=CPU, order=order(),
                m=M, n=N, ks=list(K), repetitions=R, seed=SEED, warmups=1, samples=5,
                source_instances=2, measured_processes=16, endpoint_processes=2,
                scope=SCOPE, clock="CLOCK_MONOTONIC", floor_ns=FLOOR, probe_ns=PROBE,
                resolution_ns_max=1000, null_limit=[11, 10], work_floor=[3, 2],
                stability_limit=[6, 5], inclusion="all", estimator="arithmetic mean of 5 batch means",
                environment=ENV, process_seconds=PROCESS_SEC, collection_seconds=COLLECT_SEC,
                prep_seconds=PREP_SEC, audit_seconds=AUDIT_SEC, payload_cap=LIVE,
                raw_cap=RAW, artifact_cap=ARTIFACT, source_variant_claim=False)


def payload(cell, size):
    integer(size, 1, 1024)
    k = K[integer(cell, 0, 1)]
    return (5*M*k + 2*k*N + (R+8)*M*N)*4 + R*(size+128) + 4096


def judge(elapsed):
    exact(len(elapsed), 16)
    sums = []
    for walls in elapsed:
        require(type(walls) is list and len(walls) == 5, "incomplete measured aggregate inventory")
        sums.append(sum(integer(x, 1, PROCESS_SEC*NS) for x in walls))
    def ratio(x):
        return [x.numerator, x.denominator]
    contrasts = {"null": [], "work": []}
    base = []
    for i, entry in enumerate(order()):
        if entry["role"] != "H":
            base.append(sums[i])
        if i % 2:
            by_role = {r["role"]: s for r, s in zip(order()[i-1:i+1], sums[i-1:i+1])}
            key = "H" if "H" in by_role else "B"
            contrasts["work" if key == "H" else "null"].append(Fraction(by_role[key], by_role["A"]))
    failures = []
    if any(not Fraction(10, 11) <= v <= Fraction(11, 10) for v in contrasts["null"]):
        failures.append("null")
    if any(v < Fraction(3, 2) for v in contrasts["work"]):
        failures.append("work")
    for key, group in contrasts.items():
        if max(group)/min(group) > Fraction(6, 5):
            failures.append(key + "-order-or-block")
    if max(base)*5 > min(base)*6:
        failures.append("base-order-or-block")
    low = any(x < FLOOR for walls in elapsed for x in walls)
    return dict(status="INCONCLUSIVE" if low else "FAILED" if failures else "PASS",
                reason="resolution" if low else "method" if failures else "qualified-controls",
                failures=failures, process_mean_ns=[ratio(Fraction(s, 5*R)) for s in sums],
                contrasts={k: [ratio(v) for v in g] for k, g in contrasts.items()})


def check_process(lines, *, cell, cpu, pid, start_ns, end_ns, partial=False, interrupted=False):
    """Validate exact native NDJSON and return all five measured walls (or [] for control)."""
    require(type(lines) is list and (lines or partial), "missing native records")
    integer(start_ns, 1); integer(end_ns, start_ns+1)
    integer(pid, 1); exact(cpu, CPU)
    if interrupted:
        require(partial and cell is None and len(lines)==2, "missing interrupted sleep probe")
    if not lines:
        return []
    if cell is not None:
        integer(cell, 0, 1)
    header = lines[0]
    mods = header["modules"]
    require(type(mods) is list and mods and all(type(p) is str and p.startswith("/") for p in mods)
            and mods == sorted(set(mods)), "invalid loaded module list")
    res = integer(header["resolution_ns"], 1, 1000)
    size = integer(header["result_size"], 1, 1024)
    exact(header, dict(event="start", schema="p6.native.v1", pid=pid, cpu=cpu, tasks=1,
                       affinity=[cpu], cell=cell, scope=SCOPE, clock="CLOCK_MONOTONIC",
                       resolution_ns=res, seed=SEED, result_size=size, modules=mods))
    end = dict(event="end", pid=pid, cpu=cpu, tasks=1, affinity=[cpu], modules=mods)
    def bounds(record, prev):
        t0 = integer(record["begin_ns"], prev, end_ns)
        t1 = integer(record["end_ns"], t0+1, end_ns)
        exact(record["wall_ns"], t1-t0)
        return t1
    if cell is None:
        if partial and len(lines)==1:
            return []
        require(len(lines) in ((2,3) if partial else (3,)), "control record count")
        probe = lines[1]
        bounds(probe, start_ns)
        exact(probe, dict(event="probe", pid=pid, begin_ns=probe["begin_ns"],
                          end_ns=probe["end_ns"], wall_ns=probe["wall_ns"], requested_ns=PROBE,
                          sleep_rc=-1 if interrupted else 0,
                          sleep_errno=4 if interrupted else 0))  # Linux EINTR
        if interrupted:
            exact(len(lines),2)
            return []
        require(probe["wall_ns"] + res >= PROBE, "wall clock did not observe the blocking control")
        if len(lines)==2:
            return []
        end.update(controls=CONTROLS, checks=442)
        exact(lines[-1], end)
        return []
    require(1 <= len(lines) <= 8 if partial else len(lines)==8, "measurement record count")
    walls, prev = [], start_ns
    for i, rec in enumerate(lines[1:7]):
        prev = bounds(rec, prev)
        expected = dict(event="warmup" if i == 0 else "sample", ordinal=max(0, i-1), pid=pid,
                        cell=cell, m=M, k=K[cell], n=N, calls=R, verified_calls=R,
                        verified_elements=R*M*N, output_hash=HASHES[cell], payload_bytes=payload(cell, size),
                        retained_output_bytes=R*M*N*4, begin_ns=rec["begin_ns"], end_ns=prev,
                        wall_ns=rec["wall_ns"], tasks_before=1, tasks_after=1, cpu_before=cpu,
                        cpu_after=cpu, affinity_before=[cpu], affinity_after=[cpu])
        for key in ("thread_cpu_ns", "voluntary", "involuntary", "rss_before", "rss_after"):
            expected[key] = integer(rec[key])
        require(rec["rss_after"] >= rec["rss_before"], "invalid peak RSS diagnostic")
        exact(rec, expected)
        if i:
            walls.append(rec["wall_ns"])
    if len(lines)==8:
        exact(lines[-1], end)
    return walls
