"""P6 independent synthetic falsifiers. No compiler, native process or timing run."""

import copy
import hashlib
import json
from fractions import Fraction
from functools import lru_cache
from itertools import chain
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import evidence
import prepare
import protocol
import run as campaign
import source


# Protocol-review preregistration, not constructed from the controller's plan.
PAIRS = (("A", "B"), ("H", "A"), ("A", "H"), ("B", "A"),
         ("B", "A"), ("A", "H"), ("H", "A"), ("A", "B"))
ROLES = tuple(chain.from_iterable(PAIRS))
R = 512
S = 5
FLOOR = 1_000_000


def shots(a=2_000_000, b=2_000_000, h=4_000_000):
    return [[{"A": a, "B": b, "H": h}[role]] * S for role in ROLES]


def reconstruct(raw):
    """Independent integer reconstruction of the three engineering gates."""
    if len(raw) != 16 or any(len(row) != S for row in raw):
        raise ValueError("incomplete scheduled matrix")
    if any(type(x) is not int or x <= 0 for row in raw for x in row):
        raise ValueError("not a positive integer elapsed time")
    low = any(x < FLOOR for row in raw for x in row)
    means = [Fraction(sum(row), S * R) for row in raw]
    base = [m for m, role in zip(means, ROLES) if role != "H"]
    nulls, work = [], []
    for i, pair in enumerate(PAIRS):
        left, right = means[i * 2:i * 2 + 2]
        contrast = (right / left) if pair[0] == "A" else (left / right)
        (work if "H" in pair else nulls).append(contrast)
    span = lambda x: max(x) / min(x)
    ok = (all(Fraction(10, 11) <= x <= Fraction(11, 10) for x in nulls)
          and all(x >= Fraction(3, 2) for x in work)
          and all(span(xs) <= Fraction(6, 5) for xs in (base, nulls, work)))
    pack = lambda xs: [[q.numerator, q.denominator] for q in xs]
    return {"status": "INCONCLUSIVE" if low else "PASS" if ok else "FAILED",
            "process_mean_ns": pack(means), "contrasts": {"null": pack(nulls), "work": pack(work)}}


class EstimatorFalsifiers(unittest.TestCase):
    def status(self, raw, expected):
        derived = reconstruct(raw)
        self.assertEqual(derived["status"], expected, "independent test oracle/expectation disagree")
        actual = protocol.judge(copy.deepcopy(raw))
        self.assertEqual({k: actual[k] for k in derived}, derived)

    def test_preregistered_pairing_and_equal_child_commands(self):
        order = protocol.order()
        self.assertEqual(len(order), len(ROLES))
        self.assertEqual(tuple(r["role"] for r in order), ROLES)
        self.assertEqual([r["cell"] for r in order], [int(role == "H") for role in ROLES])
        self.assertEqual(len({r["block"] for r in order[:8]}), 1)
        self.assertEqual(len({r["block"] for r in order[8:]}), 1)
        self.assertNotEqual(order[0]["block"], order[8]["block"])
        self.assertEqual(len({(r["block"], r["pair"], r["position"]) for r in order}), 16)

    def test_null_and_work_are_both_necessary(self):
        self.status(shots(), "PASS")
        self.status(shots(h=2_000_000), "FAILED")   # constant wall observer
        self.status(shots(b=2_300_000), "FAILED")   # good work separation alone

    def test_exact_closed_null_and_work_thresholds(self):
        for a, b in ((10_000_000, 11_000_000), (11_000_000, 10_000_000)):
            with self.subTest(a=a, b=b):
                raw = shots(a=a, b=b, h=3 * a // 2)
                self.status(raw, "PASS")
                raw[1][3] += 1 if b > a else -1
                self.status(raw, "FAILED")
        raw = shots(h=3_000_000)
        self.status(raw, "PASS")
        raw[11][4] -= 1  # one nanosecond outside the confirmation work sum
        self.status(raw, "FAILED")

    def test_arithmetic_mean_keeps_scheduler_stall(self):
        raw = shots()
        raw[1][-1] = 4_000_000
        # The process median is unchanged; total elapsed per retained call is not.
        self.status(raw, "FAILED")

    def test_no_either_order_or_confirmation_rescue(self):
        for i, role in enumerate(ROLES):
            if role != "H":
                continue
            with self.subTest(i=i):
                raw = shots()
                raw[i] = [2_900_000] * S
                self.status(raw, "FAILED")

    def test_comparison_ranges_and_absolute_base_repeatability(self):
        raw = shots(a=11_000_000, b=10_000_000, h=22_000_000)
        # Nulls individually legal but reciprocal extremes are 1.21 apart.
        raw[0], raw[1] = [10_000_000] * S, [11_000_000] * S
        self.status(raw, "FAILED")
        raw = shots(h=3_000_000)
        raw[2] = [3_600_000] * S
        self.status(raw, "PASS")
        raw[2][0] += 1
        self.status(raw, "FAILED")
        raw = shots()
        raw[8:] = [[v * 6 // 5 for v in row] for row in raw[8:]]
        self.status(raw, "PASS")
        # All local contrasts stay fixed; block-wide absolute drift must not pass.
        raw[8:] = [[v + v // 100 for v in row] for row in raw[8:]]
        self.status(raw, "FAILED")

    def test_every_measured_floor_including_last_confirmation_row(self):
        raw = shots(a=FLOOR, b=FLOOR, h=2*FLOOR)
        self.status(raw, "PASS")
        for i in range(16):
            with self.subTest(i=i):
                changed = copy.deepcopy(raw)
                changed[i][-1] = FLOOR - 1
                self.status(changed, "INCONCLUSIVE")

    def test_malformed_or_incomplete_schedule(self):
        raw = shots()
        for bad in (raw[:-1], raw + [raw[-1]], [raw[0][:-1], *raw[1:]],
                    [raw[0] + [raw[0][0]], *raw[1:]],
                    *([([v] + raw[0][1:]), *raw[1:]] for v in (True, 0, -1, 1.0, "1", 21_000_000_000))):
            with self.subTest(bad_type=type(bad[0][0])):
                with self.assertRaises(ValueError):
                    protocol.judge(bad)


@lru_cache(maxsize=1)
def output_oracle():
    """Independent integer products/prefix bounds, IEEE encoding and ordered FNV."""
    seed = 0x4D44534C50310001
    words = {35: [], 140: []}
    omitted = set()
    truncated = set()
    for seq in range(4):
        for i in range(33):
            for j in range(37):
                prefixes = []
                partial = 0
                for p in range(140):
                    a = (17*i + 5*p + 3*seq + seed % 19) % 19 - 9
                    b = (7*p + 11*j + (seed >> 32) % 23) % 23 - 11
                    term = a*b
                    if p >= 35 and term:
                        omitted.add(p)
                    partial += term
                    if abs(partial) >= 2**24:
                        raise AssertionError("non-exact f32 prefix")
                    prefixes.append(partial)
                truncated.update(k for k in range(35, 140) if prefixes[k-1] != partial)
                for k in words:
                    words[k].append(prefixes[k-1])
    def digest(word_values):
        period = struct.pack("<" + "f" * len(word_values), *word_values)
        state = 0xcbf29ce484222325
        for _ in range(R // 4):
            for octet in period:
                state = ((state ^ octet) * 0x100000001b3) % 2**64
        return state
    return {k: digest(v) for k, v in words.items()}, omitted, truncated


CPU, PID, T0, SIZE = 2, 3291, 91_000_000_000, 80
SCOPE = "source-region-call-return+Result-move;retained-ownership;release-excluded"
MODS = ["/fixture/lib-real.so", "/fixture/timed"]


def receipt(cell, pid=PID, t0=T0):
    k = (35, 140)[cell] if cell is not None else None
    header = dict(event="start", schema="p6.native.v1", pid=pid, cpu=CPU, tasks=1,
                  affinity=[CPU], cell=cell, scope=SCOPE, clock="CLOCK_MONOTONIC",
                  resolution_ns=1, seed=0x4D44534C50310001, result_size=SIZE, modules=MODS.copy())
    end = dict(event="end", pid=pid, cpu=CPU, tasks=1, affinity=[CPU], modules=MODS.copy())
    if k is None:
        end.update(controls=["integer-rectangle", "non-fma", "increasing-k", "subnormal-input",
                             "underflow-rne", "signed-zero", "overflow-order", "infinity", "nan",
                             "zero-m", "zero-n", "zero-k", "input-output-alias", "owning-observation-survives-next-call",
                             "shape-failure-before-publication", "capacity-failure-before-publication", "caller-fp-restore"],
                   checks=442)
        return [header, dict(event="probe", pid=pid, begin_ns=t0+5, end_ns=t0+20_000_005,
                             wall_ns=20_000_000, requested_ns=20_000_000, sleep_rc=0, sleep_errno=0), end]
    output, _, _ = output_oracle()
    owned = (5*33*k + 2*k*37 + (R+8)*33*37)*4 + R*(SIZE+128) + 4096
    rows = []
    for i in range(6):
        start = t0 + 3_000_000*i + 10
        rows.append(dict(event="sample" if i else "warmup", ordinal=max(0, i-1),
                         pid=pid, cell=cell, m=33, k=k, n=37, calls=R, verified_calls=R,
                         verified_elements=R*33*37, output_hash=output[k], payload_bytes=owned,
                         retained_output_bytes=R*33*37*4, begin_ns=start, end_ns=start+2_000_000,
                         wall_ns=2_000_000, tasks_before=1, tasks_after=1, affinity_before=[2], affinity_after=[2],
                         cpu_before=2, cpu_after=2, voluntary=3, involuntary=7, thread_cpu_ns=1_200_000,
                         rss_before=5_000_000, rss_after=5_000_000))
    return [header, *rows, end]


def check_stream(rows, cell=0, pid=PID, t0=T0):
    return protocol.check_process(rows, cell=cell, cpu=CPU, pid=pid, start_ns=t0, end_ns=t0+25_000_000)


class NativeReceiptFalsifiers(unittest.TestCase):
    def test_independent_work_and_all_suffix_falsifiers(self):
        output, omitted, truncated = output_oracle()
        self.assertEqual(omitted, set(range(35, 140)))
        self.assertEqual(truncated, set(range(35, 140)))
        self.assertNotEqual(output[35], output[140])
        for cell in (0, 1):
            self.assertEqual(check_stream(receipt(cell), cell=cell), [2_000_000]*5)
        heavy = receipt(1)
        for row in heavy[1:-1]:
            row["output_hash"] = output[35]
        with self.assertRaises(ValueError):
            check_stream(heavy, cell=1)

    def test_bad_interval_ownership_identity_or_diagnostic_types(self):
        for idx, field, value in ((0, "scope", "source-call+release"), (0, "clock", "CLOCK_THREAD_CPUTIME_ID"),
                                  (0, "resolution_ns", 2_000_000), (0, "tasks", True),
                                  (0, "modules", MODS[::-1]), (1, "event", "sample"), (2, "ordinal", 1),
                                  (2, "wall_ns", 2000), (2, "wall_ns", 4_000_000), (3, "pid", PID+1),
                                  (4, "k", 140), (4, "cell", 1), (4, "verified_elements", 512),
                                  (4, "verified_calls", 511), (4, "retained_output_bytes", 0),
                                  (4, "payload_bytes", 0), (4, "thread_cpu_ns", False), (4, "voluntary", -1),
                                  (4, "tasks_after", 2), (4, "affinity_before", [1, 2]),
                                  (7, "modules", ["/another/artifact"])):
            with self.subTest(idx=idx, field=field):
                rows = receipt(0)
                rows[idx][field] = value
                with self.assertRaises(ValueError):
                    check_stream(rows)

    def test_whole_record_replay_and_parent_window(self):
        rows = receipt(0)
        for altered in (rows[:-1], rows[1:], [*rows, rows[-1]], [*rows[:3], *rows[4:]],
                        [*rows[:3], rows[2], *rows[4:]], [*rows[:2], rows[3], rows[2], *rows[4:]]):
            with self.assertRaises((ValueError, KeyError)):
                check_stream(altered)
        with self.assertRaises(ValueError):
            check_stream(rows, pid=PID+1)
        with self.assertRaises(ValueError):
            check_stream(rows, t0=T0+100_000_000)
        for start in (T0-10, T0+2_000_000, T0+27_000_000):
            changed = receipt(0)
            changed[2].update(begin_ns=start, end_ns=start+2_000_000)
            with self.assertRaises(ValueError):
                check_stream(changed)

    def test_probe_not_an_alternative_to_wall_work(self):
        self.assertEqual(check_stream(receipt(None), cell=None), [])
        for delta, rc, eno in ((2000, 0, 0), (20_000_000, -1, 4), (19_990_000, 0, 0)):
            with self.subTest(delta=delta, rc=rc):
                rows = receipt(None)
                rows[1].update(end_ns=rows[1]["begin_ns"]+delta, wall_ns=delta, sleep_rc=rc, sleep_errno=eno)
                with self.assertRaises(ValueError):
                    check_stream(rows, cell=None)
        measured = receipt(0)
        measured[1] = receipt(None)[1]
        with self.assertRaises((ValueError, KeyError)):
            check_stream(measured)

    def test_valid_warmup_below_measured_floor_is_not_in_estimand(self):
        raw = receipt(0)
        raw[1].update(end_ns=raw[1]["begin_ns"]+500, wall_ns=500)
        self.assertEqual(check_stream(raw), [2_000_000]*S)
        raw[1].update(end_ns=raw[1]["begin_ns"], wall_ns=0)
        with self.assertRaises(ValueError):
            check_stream(raw)

    def test_no_partial_or_exaggerated_numerical_control_count(self):
        for count in (100, 441, 443, 469, True):
            rows = receipt(None)
            rows[-1]["checks"] = count
            with self.assertRaises(ValueError):
                check_stream(rows, cell=None)


def file_id(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class EvidenceFalsifiers(unittest.TestCase):
    def test_prelaunch_deadline_race_is_evidenced_without_native_start(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(evidence, "now", return_value=T0+2), \
                patch("subprocess.Popen", side_effect=AssertionError("must not launch after deadline")):
            p = Path(tmp); (p/"raw").mkdir()
            args = (p, 3, ["/fixture/timed"], T0+1, 20)
            with self.assertRaisesRegex(evidence.Refused, "prelaunch-deadline"):
                evidence.run_command(*args, cpu=CPU)
            self.assertFalse((p/"raw/0003").exists())
            halt = p/"halt-03.json"
            self.assertEqual(jread(halt), {"tick": T0+2, "deadline_ns": T0+1})
            with self.assertRaisesRegex(evidence.Refused, "prelaunch-deadline"):
                evidence.run_command(*args, cpu=CPU, replay=True)
            js(halt, {"tick": T0, "deadline_ns": T0+1})
            with self.assertRaises(ValueError): evidence.run_command(*args, cpu=CPU, replay=True)
            js(halt, {"tick": T0+2, "deadline_ns": T0+1}); (p/"raw/0003").mkdir()
            with self.assertRaises(ValueError): evidence.run_command(*args, cpu=CPU, replay=True)

    def test_producer_tool_log_and_sdk_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, build, sdk = (root/n for n in ("checkout", "build", "sdk"))
            for p in (src, build, sdk): p.mkdir()
            log = root/"qualification.log"; log.write_bytes(b"synthetic log")
            (sdk/"component").write_bytes(b"synthetic component")
            cache = build/"CMakeCache.txt"
            contents = (f"CMAKE_HOME_DIRECTORY:INTERNAL={src}/compiler\nCMAKE_BUILD_TYPE:STRING=Release\n"
                        "CMAKE_CXX_COMPILER:FILEPATH=/usr/bin/clang++-21\n"
                        "MDSLC_CLANGXX_EXECUTABLE:FILEPATH=/usr/bin/clang++-21\n")
            cache.write_text(contents)
            record = dict(schema="mdslc.p6.producer.v1", source_commit="344c254e98ab4b36744c262320c68857b2d5041f",
                          compiler_tree="769aa13271479540f852201631d0604ead603c05", source_clean=True,
                          source_dir=str(src), build_dir=str(build), relocated_prefix=str(sdk),
                          inventory_sha256=digest(evidence.p1.inventory(sdk)), logs={str(log): fid(log)})
            path = root/"producer.json"; js(path, record)
            self.assertEqual(prepare.producer_record(path, sdk), record)
            for key, value in (("source_commit", "a"*40), ("compiler_tree", "b"*40),
                               ("source_clean", 1), ("inventory_sha256", "0"*64), ("logs", {})):
                js(path, {**record, key:value})
                with self.assertRaises(ValueError): prepare.producer_record(path, sdk)
            js(path, record)
            cache.write_text(contents.replace("clang++-21", "clang++-18"))
            with self.assertRaises(ValueError): prepare.producer_record(path, sdk)
            cache.write_text(contents)
            log.write_bytes(b"different log")
            with self.assertRaises(ValueError): prepare.producer_record(path, sdk)

    def test_prepared_work_witnesses_derived_independently(self):
        seed = 0x4D44534C50310001
        def chosen(k, s):
            i = 1 if not s else 0  # flat position 37 or 0 in the 33x37 publication
            return sum(((17*i + 5*p + 3*s + seed % 19) % 19 - 9) *
                       ((7*p + (seed >> 32) % 23) % 23 - 11) for p in range(k))
        got = [chosen(k, s) for k in (35, 139, 140) for s in range(4)]
        self.assertEqual(prepare.WITNESSES, got)
        for s in range(4):
            self.assertNotEqual(got[s], got[8+s])
            self.assertNotEqual(got[4+s], got[8+s])

    def test_partial_native_prefix_is_verified_not_invented(self):
        rows = receipt(0)
        kw = dict(cell=0, cpu=CPU, pid=PID, start_ns=T0, end_ns=T0+25_000_000)
        for n in range(8):
            with self.subTest(n=n):
                self.assertEqual(protocol.check_process(rows[:n], partial=True, **kw),
                                 [2_000_000]*max(0, n-2))
                with self.assertRaises(ValueError):
                    protocol.check_process(rows[:n], **kw)
        for i in range(2, 7):
            changed = copy.deepcopy(rows[:i+1])
            changed[-1]["output_hash"] ^= 1
            with self.assertRaises(ValueError):
                protocol.check_process(changed, partial=True, **kw)

    def test_binding_and_machine_evidence_cannot_be_blank_or_relabelled(self):
        domain = b"matcore-source-output-pattern-binding-v1"
        content = b"schema=fixed\nobject_sha256=aaaa\n"
        def lp(b): return str(len(b)).encode() + b":" + b
        signature = hashlib.sha256(lp(domain) + lp(content)).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"manifest"
            good = content + b"binding_sha256=" + signature.encode() + b"\n"
            path.write_bytes(good)
            self.assertEqual(prepare.binding(path), signature)
            for bad in (good.replace(b"aaaa", b"bbbb"), good + b"binding_sha256=other\n", good[:-66]):
                path.write_bytes(bad)
                with self.assertRaises((ValueError, IndexError)):
                    prepare.binding(path)
        for fake in ("", "0 <__matcore_strict_gemm_f32_v1>:\n 0: retq\n",
                     "0 <__matcore_strict_gemm_f32_v1>:\n 0: retq\n"
                     "10 <_mlir_ciface___matcore_strict_gemm_f32_v1>:\n 10: retq\n"):
            with self.assertRaises(ValueError):
                prepare.assembly(fake)

    def test_seal_rejects_modified_timer_and_work_source(self):
        fixed = source.render()
        self.assertEqual(hashlib.sha256(fixed).hexdigest(),
                         "4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d")
        header = (source.HERE / "host.inc").read_text()
        for anchor, replacement in (("clock_gettime(CLOCK_MONOTONIC", "clock_gettime(CLOCK_THREAD_CPUTIME_ID"),
                                    ("const auto end=wall_now();", "results.clear(); const auto end=wall_now();"),
                                    ("results.emplace_back(data.call(r%sequence_count))", "results.emplace_back(data.call(0))")):
            with self.subTest(anchor=anchor), tempfile.TemporaryDirectory() as tmp:
                self.assertIn(anchor, header)
                (Path(tmp)/"host.inc").write_text(header.replace(anchor, replacement, 1))
                with patch.object(source, "HERE", Path(tmp)), self.assertRaises(ValueError):
                    source.render()

    def test_command_replay_closed_env_argv_cwd_hashes(self):
        argv = ["/fixture/timed", "--measure", "0", "--cpu", "2"]
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
        with tempfile.TemporaryDirectory() as tmp, patch("subprocess.Popen", side_effect=AssertionError("no processes")):
            root = Path(tmp)
            directory = root / "raw/0000"
            directory.mkdir(parents=True)
            stdout = b'{"sample":0}\n'
            (directory/"stdout").write_bytes(stdout)
            (directory/"stderr").write_bytes(b"")
            rec = dict(index=0, argv=argv, cwd=tmp, environment=env, affinity=2, pid=PID,
                       start_ns=T0, end_ns=T0+25_000_000, deadline_ns=T0+20_000_000_000,
                       returncode=0, stdout=file_id(stdout), stderr=file_id(b""))
            cmd = directory/"command.json"
            def replay():
                return evidence.run_command(root, 0, argv, T0+40_000_000_000, 20, cpu=2, replay=True)[0]
            cmd.write_text(json.dumps(rec))
            self.assertEqual(replay(), rec)
            for key, val in (("environment", {**env, "ROLE": "B"}), ("environment", {**env, "LD_PRELOAD": "x"}),
                             ("argv", [*argv, "B"]), ("cwd", tmp+"/B"), ("affinity", 0), ("index", 1),
                             ("deadline_ns", rec["deadline_ns"]+1), ("returncode", False),
                             ("stdout", file_id(b"modified")), ("stderr", file_id(stdout))):
                with self.subTest(key=key, val=val):
                    cmd.write_text(json.dumps({**rec, key: val}))
                    with self.assertRaises(ValueError):
                        replay()
            cmd.write_text(json.dumps(rec))
            (directory/"stdout").write_bytes(b"modified and not sealed")
            with self.assertRaises(ValueError):
                replay()
            (directory/"stdout").write_bytes(stdout)
            (directory/"shadow").write_text("unregistered")
            with self.assertRaises(ValueError):
                replay()

    def test_inventory_and_ndjson_are_not_forgivable(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"raw").write_bytes(b"capture")
            self.assertEqual(evidence.inventory(p), {"raw": file_id(b"capture")})
            (p/"alias").symlink_to(p/"raw")
            with self.assertRaises(ValueError):
                evidence.inventory(p)
        for bad in ('{"pid":1,"pid":2}\n', '{"pid":1}', '{"pid":NaN}\n', '{"pid":1}\n\n'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evidence.ndjson(bad)


def js(path, obj):
    path.write_text(json.dumps(obj))


def jread(path):
    return json.loads(path.read_text())


def fid(path):
    return file_id(path.read_bytes())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class SavedCampaign(unittest.TestCase):
    """Real synthetic files; preparation proof/harness inventory are stand-ins."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        work = Path(td.name)
        self.root = work/"collection"
        self.root.mkdir()
        (self.root/"raw").mkdir()
        pr = work/"prepared"
        pr.mkdir()
        self.pr = pr
        harness = {"fixture": file_id(b"harness")}
        def scoped(target, name, **kwargs):
            pm = patch.object(target, name, **kwargs)
            pm.start()
            self.addCleanup(pm.stop)
        scoped(evidence, "harness", return_value=harness)
        pp = patch("subprocess.Popen", side_effect=AssertionError("offline audit spawned a process"))
        pp.start(); self.addCleanup(pp.stop)
        binary = pr/"timed"
        binary.write_bytes(b"not an executable: synthetic only")
        self.binary = binary
        prefix = work/"sdk"
        prefix.mkdir(); (prefix/"component").write_bytes(b"synthetic SDK")
        producer = work/"producer.json"
        js(producer, {"inventory_sha256": digest(evidence.p1.inventory(prefix))})
        self.instance = {"binary": str(binary), "modules": [str(binary)], "checks": {"result_size": SIZE}}
        self.prepared = {"prefix": str(prefix), "receipt": str(producer),
                         "data": {"harness": harness, "harness_commit": "1"*40,
                                  "instances": {"timed": self.instance}, "pins": {str(binary): fid(binary)}}}
        js(pr/"prepared.json", self.prepared)
        js(pr/"prepared-seal.json", {"prepared": fid(pr/"prepared.json")})
        scoped(prepare, "audit_prepared", return_value=self.prepared)
        self.gate = work/"gate.json"
        plan = protocol.plan()
        prep_id = fid(pr/"prepared.json")["sha256"]
        js(self.gate, dict(schema="mdslc.p6.gate.v1", plan_sha256=digest(plan), prepared_sha256=prep_id,
                           harness_sha256=digest(harness), reviewed_commit="1"*40, protocol_reviewed=True,
                           correctness_qualified=True, one_collection=True))
        claim = work/(".p6-collection-once-" + prep_id + ".json")
        js(claim, dict(schema="p6.once.v1", prepared=str(pr), collection=str(self.root), start_ns=T0))
        js(self.root/"begin.json", dict(schema="p6.collection.v1", prepared=str(pr), prepared_sha256=prep_id,
           gate=str(self.gate), gate_identity=fid(self.gate), start_ns=T0, claim=str(claim), plan=plan))
        js(self.root/"ready.json", {"tick": T0+1})

    def generate(self, refuse_before=None):
        root = self.root
        states = ["NOT_RUN"]*18
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OMP_NUM_THREADS": "1",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        for i, role in enumerate((None, *ROLES, None)):
            t = T0 + 100 + i*50_000_000
            host = dict(tick=t, cpu=2, affinity=[2], load1=0.1, logical=24, build_test=[],
                        temperatures={"fixture": 45000 if i != refuse_before else 90000},
                        kernel="fixture", machine="x86_64", siblings="2,14", governor="fixture", boost="1")
            js(root/f"host-{i:02d}-before.json", host)
            if i == refuse_before:
                states[i]="REFUSED_BEFORE_PROCESS"; last=t
                break
            js(root/f"launch-{i:02d}.json", {"tick": t+1})
            cell = None if role is None else int(role == "H")
            start, end, pid = t+2, t+40_000_000, PID+i
            lines = receipt(cell, pid, start)
            lines[0]["modules"] = lines[-1]["modules"] = [str(self.binary)]
            if cell is not None:
                for j, row in enumerate(lines[1:-1]):
                    tb, length = start+5+5_000_000*j, 4_000_000 if cell else 2_000_000
                    row.update(begin_ns=tb, end_ns=tb+length, wall_ns=length)
            raw = root/"raw"/f"{i:04d}"
            raw.mkdir()
            (raw/"stdout").write_text("".join(json.dumps(row)+"\n" for row in lines))
            (raw/"stderr").write_bytes(b"")
            args = [str(self.binary)] + (["--verify-only"] if role is None else ["--measure", str(cell), "--cpu", "2"])
            js(raw/"command.json", dict(index=i, argv=args, cwd=str(root), environment=env, affinity=2,
               pid=pid, start_ns=start, end_ns=end, deadline_ns=start+20_000_000_000, returncode=0,
               stdout=fid(raw/"stdout"), stderr=fid(raw/"stderr")))
            last = end+1
            js(root/f"host-{i:02d}-after.json", {**host, "tick": last})
            states[i]="RAN"
        self.last = last
        if refuse_before is None:
            decision = {**reconstruct(shots()), "failures": [], "reason": "qualified-controls"}
        else:
            decision = {"status": "INCONCLUSIVE", "reason": "host-guard"}
        self.decision = decision
        js(root/"result.json", {"trace": dict(states=states, last_ns=last, decision=decision), "raw_bytes": 0})
        self.reseal()

    def reseal(self):
        root = self.root
        # Refresh all interior byte hashes as well: test actual derivations, not only stale digests.
        for d in (root/"raw").iterdir():
            cpath = d/"command.json"
            if cpath.exists():
                cmd = jread(cpath)
                js(cpath, {**cmd, "stdout": fid(d/"stdout"), "stderr": fid(d/"stderr")})
        result = jread(root/"result.json")
        result["raw_bytes"] = sum(p.stat().st_size for p in (root/"raw").rglob("*") if p.is_file())
        js(root/"result.json", result)
        files = {str(p.relative_to(root)): fid(p) for p in root.rglob("*") if p.is_file()
                 and p not in (root/"seal.json", root/"closed.json")}
        js(root/"seal.json", dict(files=files, result=fid(root/"result.json")))
        js(root/"closed.json", dict(end_ns=self.last+1, seal=fid(root/"seal.json"),
            status=self.decision["status"], reason=self.decision["reason"]))

    def test_complete_synthetic_campaign_and_resealed_attacks(self):
        self.generate()
        self.assertEqual(campaign.audit_collection(self.root)["status"], "PASS")
        raw = self.root/"raw/0002"
        cmdfile, stdout = raw/"command.json", raw/"stdout"
        oldcmd = jread(cmdfile)
        for field, val in (("environment", {**oldcmd["environment"], "ROLE": "B"}),
                           ("cwd", str(self.root)+"/B"), ("argv", oldcmd["argv"]+["B"])):
            js(cmdfile, {**oldcmd, field: val}); self.reseal()
            with self.subTest(field=field), self.assertRaises(ValueError):
                campaign.audit_collection(self.root)
        js(cmdfile, oldcmd)
        original = stdout.read_text()
        # Replay old (also baseline) stream into B using B's PID, but A's absolute ticks.
        replayed = [json.loads(r) for r in (self.root/"raw/0001/stdout").read_text().splitlines()]
        for row in replayed: row["pid"] = oldcmd["pid"]
        stdout.write_text("".join(json.dumps(r)+"\n" for r in replayed)); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)
        stdout.write_text(original); self.reseal()
        changed = [json.loads(r) for r in original.splitlines()]
        changed[0]["result_size"] += 1
        for row in changed[1:-1]: row["payload_bytes"] += R
        stdout.write_text("".join(json.dumps(r)+"\n" for r in changed)); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)
        stdout.write_text(original); self.reseal()
        # Recorded backend pin changed even though the role argv/path remained identical.
        self.binary.write_bytes(b"different executable bytes")
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)

    def test_refusal_preserves_exact_prefix_no_later_slot(self):
        self.generate(refuse_before=3)
        self.assertEqual(campaign.audit_collection(self.root)["status"], "INCONCLUSIVE")
        # A forged shorter or more favorable prefix cannot produce a qualified decision.
        result = jread(self.root/"result.json")
        result["trace"]["states"][2] = "NOT_RUN"
        js(self.root/"result.json", result); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)
        result["trace"]["states"][2] = "RAN"
        js(self.root/"result.json", result)
        (self.root/"raw/0004").mkdir(); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)

    def test_gate_and_closed_file_inventory(self):
        self.generate()
        extra = self.root/"unknown-artifact"
        extra.write_bytes(b"reseal me"); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)
        extra.unlink()
        gate = jread(self.gate)
        js(self.gate, {**gate, "reviewed_commit": "2"*40})
        meta = jread(self.root/"begin.json")
        js(self.root/"begin.json", {**meta, "gate_identity": fid(self.gate)}); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)

    def test_probe_refusal_needs_interrupted_syscall_receipt(self):
        rows = receipt(None)
        rows[0]["modules"] = [str(self.binary)]
        rows[1].update(sleep_rc=-1, sleep_errno=4, end_ns=rows[1]["begin_ns"]+300, wall_ns=300)
        rec = dict(returncode=78, pid=PID, start_ns=T0, end_ns=T0+1_000_000, deadline_ns=T0+20_000_000_000)
        def evaluate(prefix):
            return campaign.check_rows(rec, "".join(json.dumps(r)+"\n" for r in prefix), "",
                                       {"endpoint": "initial"}, self.instance)
        with self.assertRaises(evidence.Refused): evaluate(rows[:2])
        with self.assertRaises(ValueError): evaluate(rows[:1])
        rows[1]["sleep_errno"] = 22
        with self.assertRaises(ValueError): evaluate(rows[:2])

    def test_precheck_refusal_refutes_hidden_launch_or_late_ready(self):
        self.last = T0+180_000_000_000+2
        self.decision = dict(status="INCONCLUSIVE", reason="collection-deadline")
        js(self.root/"ready.json", dict(tick=self.last))
        trace = dict(states=["NOT_RUN"]*18, last_ns=T0,
                     decision=dict(status="INCONCLUSIVE", reason="precheck-deadline"))
        js(self.root/"result.json", dict(trace=trace, raw_bytes=0)); self.reseal()
        self.assertEqual(campaign.audit_collection(self.root)["status"], "INCONCLUSIVE")
        invented = self.root/"launch-07.json"
        js(invented, dict(tick=T0+123)); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)
        invented.unlink()
        js(self.root/"ready.json", dict(tick=self.last+1000)); self.reseal()
        with self.assertRaises(ValueError): campaign.audit_collection(self.root)


if __name__ == "__main__":
    unittest.main()
