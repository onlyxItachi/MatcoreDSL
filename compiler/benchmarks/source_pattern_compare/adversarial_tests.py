"""Independent P7 design/receipt falsifiers. Synthetic data only, never issue or time a binary."""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from itertools import chain
from pathlib import Path
import hashlib
import importlib.abc
import importlib.util
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unittest


HERE = Path(__file__).resolve().parent
if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    raise SystemExit("use python3 -I -S -B")

class TestSubjectFinder(importlib.abc.MetaPathFinder):
    """A test may import only these P7 subjects, not unknown sibling modules."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("p7_plan", "p7_support", "p7_prepare", "p7_elf"):
            return importlib.util.spec_from_file_location(fullname, HERE/(fullname+".py"))
        return None


sys.meta_path.append(TestSubjectFinder())
import p7_plan as target

if Path(target.__file__).resolve() != HERE / "p7_plan.py":
    raise SystemExit("untrusted P7 controller")

# External preregistration, not obtained by invoking the implementation under test.
DISC = ("O1:O2", "O1:Q1", "O2:O1", "Q1:O1", "Q2:Q1", "Q2:O2", "Q1:Q2", "O2:Q2")
CONF = ("O1:Q1", "Q2:Q1", "O2:Q2", "O2:O1", "Q2:O2", "O1:O2", "Q1:O1", "Q1:Q2")
PAIRS = tuple(tuple(x.split(":")) for x in (*DISC, *CONF))
ROLES = tuple(chain.from_iterable(PAIRS))
NAMES = ("O1", "O2", "Q1", "Q2")
FLOOR = 1_000_000


def span(values):
    return max(values) / min(values)


def compare(raw):
    """Independent integer oracle; ratio sign never follows run order."""
    if len(raw) != 32 or any(len(x) != 5 for x in raw):
        raise ValueError("expected 32 complete observation vectors")
    if any(type(ns) is not int or not 0 < ns <= 20_000_000_000 for row in raw for ns in row):
        raise ValueError("invalid positive bounded nanoseconds")
    means = tuple(Fraction(sum(row), 5*512) for row in raw)
    ratios = {"O": [], "Q": [], "primary": []}
    for i, (left, right) in enumerate(PAIRS):
        pair = dict(zip((left, right), means[2*i:2*i+2]))
        if left[0] == right[0]:
            ratios[left[0]].append(pair[left[0]+"2"]/pair[left[0]+"1"])
        else:
            ratios["primary"].append(pair["Q"+left[1]]/pair["O"+left[1]])
    bins = {"MATERIALLY_LOWER" if r <= Fraction(2, 3) else
            "MATERIALLY_HIGHER" if r >= Fraction(3, 2) else
            "NO_COARSE_SEPARATION" for r in ratios["primary"]}
    adequate = all(ns >= FLOOR for row in raw for ns in row)
    adequate &= all(Fraction(10, 11) <= r <= Fraction(11, 10)
                    for key in ("O", "Q") for r in ratios[key])
    for ident in (*NAMES, "O", "Q"):
        adequate &= span([v for role, v in zip(ROLES, means) if role.startswith(ident)]) <= Fraction(6, 5)
    adequate &= all(span(group) <= Fraction(6, 5) for group in ratios.values())
    valid = adequate and len(bins) == 1
    return ("QUALIFIED" if valid else "INCONCLUSIVE", bins.pop() if valid else None,
            means, ratios)


def flat(o1=6_000_000, q1=6_000_000, o2=None, q2=None):
    levels = dict(O1=o1, O2=o1 if o2 is None else o2,
                  Q1=q1, Q2=q1 if q2 is None else q2)
    return [[levels[r]] * 5 for r in ROLES]


class PlanTests(unittest.TestCase):
    def test_exact_frozen_order_and_role_positions(self):
        order = target.order()
        self.assertEqual(len(order), 32)
        for i, slot in enumerate(order):
            self.assertEqual((slot["block"], slot["pair"], slot["position"], slot["role"], slot["cell"]),
                             (("discovery", "confirmation")[i//16], i//2 % 8, i%2, ROLES[i], 0))
        slots = target.slots()
        self.assertEqual(slots[1:-1], order)
        self.assertEqual((slots[0]["role"], slots[-1]["role"]), ("O1", "Q1"))
        self.assertEqual((slots[0]["endpoint"], slots[-1]["endpoint"]), ("initial", "final"))
        self.assertEqual(Counter(ROLES), {k: 8 for k in NAMES})
        self.assertTrue(all(a != b for a, b in zip(ROLES, ROLES[1:])))
        self.assertTrue(all(a != b for a, b in zip(PAIRS[:8], PAIRS[8:])))
        def transitions(roles):
            return Counter(zip(roles, roles[1:]))
        self.assertEqual(transitions(ROLES[:16]), transitions(ROLES[16:]))
        for pairs in (PAIRS[:8], PAIRS[8:]):
            self.assertEqual(set(pairs), {tuple(reversed(pair)) for pair in pairs})

    def check(self, raw, status, category=None):
        expected = compare(raw)
        self.assertEqual(expected[:2], (status, category))
        got = target.judge(raw)
        self.assertEqual((got["status"], got["category"]), (status, category))
        self.assertEqual(bool(got["failures"]), status != "QUALIFIED")
        self.assertEqual(tuple(Fraction(*r) for r in got["process_mean_ns"]), expected[2])
        vals = {k: list(map(lambda r: Fraction(*r), group)) for k, group in got["contrasts"].items()}
        primary_keys = [next(r for r in p if r.startswith("Q")) for p in PAIRS if p[0][0] != p[1][0]]
        self.assertEqual(vals, {"O2_O1": expected[3]["O"], "Q2_Q1": expected[3]["Q"],
            **{q+"_"+o: [r for k,r in zip(primary_keys, expected[3]["primary"]) if k == q]
               for q,o in (("Q1","O1"), ("Q2","O2"))}})
        return got, expected

    def test_coarse_categories_are_not_cross_kind_absolute_stability(self):
        for old, peeled, label in [(3, 2, "MATERIALLY_LOWER"), (2, 3, "MATERIALLY_HIGHER"),
                                    (24, 1, "MATERIALLY_LOWER"), (1, 24, "MATERIALLY_HIGHER"),
                                    (3, 3, "NO_COARSE_SEPARATION")]:
            with self.subTest(old=old, peeled=peeled):
                self.check(flat(old*FLOOR, peeled*FLOOR), "QUALIFIED", label)

    def test_one_nanosecond_in_any_primary_pair_changes_inclusive_edge(self):
        for old, peeled, step in ((3*FLOOR, 2*FLOOR, 1), (2*FLOOR, 3*FLOOR, -1)):
            primary = [i for i,role in enumerate(ROLES)
                       if role.startswith("Q") and PAIRS[i//2][0][0] != PAIRS[i//2][1][0]]
            self.assertEqual(len(primary), 8)
            for i in primary:
                with self.subTest(old=old, i=i):
                    rows = flat(old, peeled); rows[i][-1] += step
                    self.check(rows, "INCONCLUSIVE")
            rows = flat(old, peeled)
            for i in primary:
                rows[i][-1] += step
            self.check(rows, "QUALIFIED", "NO_COARSE_SEPARATION")

    def test_all_eight_nulls_required_and_edges_are_closed(self):
        for first, second, step in ((10*FLOOR, 11*FLOOR, 1), (11*FLOOR, 10*FLOOR, -1)):
            nulls = [i for i,r in enumerate(ROLES)
                     if r.endswith("2") and PAIRS[i//2][0][0] == PAIRS[i//2][1][0]]
            self.assertEqual(len(nulls), 8)
            self.check(flat(first, first, second, second), "QUALIFIED", "NO_COARSE_SEPARATION")
            for i in nulls:
                with self.subTest(first=first, i=i):
                    rows = flat(first, first, second, second); rows[i][3] += step
                    self.check(rows, "INCONCLUSIVE")

    def test_each_observation_and_scheduler_stall_remain_in_estimator(self):
        for i in range(32):
            with self.subTest(i=i):
                rows = flat(FLOOR, FLOOR)
                rows[i][i%5] = FLOOR-1
                self.check(rows, "INCONCLUSIVE")
        rows = flat(); rows[1][2] *= 2
        self.check(rows, "INCONCLUSIVE")  # median would hide this stall

    def test_absolute_stability_kind_not_just_publication(self):
        # Publication spans <=1.2, and every O2/O1, Q2/Q1 null is legal.
        # Combining publications *within* each kind reveals >1.2 absolute span.
        rows = flat(10*FLOOR, 20*FLOOR, 11*FLOOR, 22*FLOOR)
        for i in range(16,32):
            rows[i] = [ns*11//10 for ns in rows[i]]
        self.check(rows, "INCONCLUSIVE")
        # An exact common 1.2 drift crosses no threshold until a single
        # process exceeds the bound; pair ratios need not fail here.
        rows = flat()
        for i in range(16,32):
            rows[i] = [ns*6//5 for ns in rows[i]]
        self.check(rows, "QUALIFIED", "NO_COARSE_SEPARATION")
        rows[31][-1] += 1
        self.check(rows, "INCONCLUSIVE")

    def test_each_contrast_range_independently_enforced(self):
        for key in ("O", "Q", "primary"):
            rows = flat(11*FLOOR, 11*FLOOR)
            selected = []
            for i, (a,b) in enumerate(PAIRS):
                family = a[0] if a[0] == b[0] else "primary"
                if key == family:
                    selected.append((i,a,b))
            for (i,a,b), invert in zip(selected[:2], (False,True)):
                # Ratio 1.1 in one direction and reciprocal in the other:
                # each is individually inside the null band; spread=1.21.
                numerator = (key + "2") if key != "primary" else "Q"+a[1]
                pos = 2*i + (b == numerator)
                rows[pos if invert else (2*i + (pos == 2*i))] = [10*FLOOR]*5
            with self.subTest(key=key):
                self.check(rows, "INCONCLUSIVE")

    def test_separate_primary_spreads_cannot_hide_discordant_publications(self):
        # Within each of Q1/O1 and Q2/O2 every contrast is identical; all
        # nulls are legal. The combined primary spread is 1.21, not <=1.2.
        got,_ = self.check(flat(10*FLOOR,11*FLOOR,11*FLOOR,10*FLOOR),"INCONCLUSIVE")
        self.assertEqual(got["failures"],["primary-stability"])

    def test_no_pair_order_alias_or_median_on_irregular_unique_observations(self):
        rows = [[3_000_000+97*i*i+11*j*j+i*j for j in range(5)] for i in range(32)]
        self.assertEqual(len({sum(r) for r in rows}),32)
        self.check(rows,"QUALIFIED","NO_COARSE_SEPARATION")

    def test_cannot_discard_or_append_process_sample_or_change_numeric_type(self):
        rows = flat()
        for bad in (rows[:-1], rows+[rows[-1]], [rows[0][:-1], *rows[1:]], [rows[0]+[FLOOR], *rows[1:]],
                    *([[v,*rows[0][1:]], *rows[1:]] for v in (True, 0, -1, 1.0, "2000000", 20_000_000_001))):
            with self.subTest(value=bad[0][0]), self.assertRaises((ValueError, TypeError)):
                target.judge(bad)


SEED = 0x4D44534C50310001
T0 = 1_000_000_000_000
CPU = 2
SIZE = 80
SCOPE = "source-region-call-return+Result-move;retained-ownership;release-excluded"
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OMP_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
CONTROL_NAMES = ("integer-rectangle non-fma increasing-k subnormal-input underflow-rne signed-zero "
                 "overflow-order infinity nan zero-m zero-n zero-k input-output-alias "
                 "owning-observation-survives-next-call shape-failure-before-publication "
                 "capacity-failure-before-publication caller-fp-restore").split()


@lru_cache(maxsize=1)
def outputs():
    """Exact signed integer prefixes -> IEEE binary32 output bytes, separate from P6 fixture code."""
    values = []
    witnesses = {k: [] for k in (35,139,140)}
    for seq in range(4):
        for row in range(33):
            for col in range(37):
                accum = 0
                for k in range(1,141):
                    p = k - 1
                    lhs = (17*row + 5*p + 3*seq + SEED%19)%19 - 9
                    rhs = (7*p + 11*col + (SEED>>32)%23)%23 - 11
                    accum += lhs * rhs
                    if abs(accum) >= 2**24:
                        raise ValueError("f32 no longer exact")
                    if k == 35:
                        values.append(accum)
                    if k in witnesses and col == 0 and row == int(seq == 0):
                        witnesses[k].append(accum)
    batch = struct.pack("<" + "f"*len(values), *values)
    fnv = 0xcbf29ce484222325
    for octet in batch*128:
        fnv = ((fnv ^ octet) * 0x100000001b3) & ((1 << 64)-1)
    return fnv, list(chain.from_iterable(witnesses.values()))


def lines_for(role, cell, pid, start, modules, walls):
    header = dict(event="start", schema="p6.native.v1", pid=pid, cpu=2, tasks=1,
                  affinity=[2], cell=cell, scope=SCOPE, clock="CLOCK_MONOTONIC",
                  resolution_ns=1, seed=SEED, result_size=SIZE, modules=modules)
    end = dict(event="end", pid=pid, cpu=2, tasks=1, affinity=[2], modules=modules)
    if cell is None:
        end.update(controls=CONTROL_NAMES, checks=442)
        return [header, dict(event="probe", pid=pid, begin_ns=start+10, end_ns=start+20_000_010,
                    wall_ns=20_000_000, requested_ns=20_000_000, sleep_rc=0, sleep_errno=0), end]
    prev = start + 20
    body = []
    for j,delta in enumerate([12345,*walls]):  # warmup intentionally below measured floor
        row = dict(event="sample" if j else "warmup", ordinal=max(0,j-1), pid=pid, cell=cell,
                   m=33, k=35, n=37, calls=512, verified_calls=512, verified_elements=512*33*37,
                   output_hash=outputs()[0], retained_output_bytes=512*33*37*4,
                   payload_bytes=(5*33*35+2*35*37+520*33*37)*4+512*(SIZE+128)+4096,
                   begin_ns=prev, end_ns=prev+delta, wall_ns=delta, cpu_before=2, cpu_after=2,
                   tasks_before=1, tasks_after=1, affinity_before=[2], affinity_after=[2],
                   voluntary=3, involuntary=5, thread_cpu_ns=delta//2,
                   rss_before=6_000_000, rss_after=6_010_000)
        body.append(row); prev += delta + 20
    return [header,*body,end]


def writej(path, value):
    path.write_text(json.dumps(value))


def readj(path):
    return json.loads(path.read_text())


def identity(path):
    data = path.read_bytes()
    return {"bytes":len(data), "sha256":hashlib.sha256(data).hexdigest()}


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def saved_host(tick):
    return dict(tick=tick, cpu=2, affinity=[2], load1=0.1, logical=24, build_test=[],
                temperatures={"fixture":45000}, kernel="fixture", machine="x86_64",
                siblings="2,14", governor="fixture", boost="1")


def p7_run():
    # P6 also has a bare run.py; never trust ambient import order for the subject.
    spec = importlib.util.spec_from_file_location("p7_controller_under_test", HERE/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def emit_lines(path, rows):
    path.write_text("".join(json.dumps(row)+"\n" for row in rows))


class SavedTrace(unittest.TestCase):
    """Real files containing only synthetic data; trace accepts a stand-in prepared fixture."""

    def setUp(self):
        self.runner = p7_run()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        folder = Path(td.name)
        self.root = folder/"collection"
        (self.root/"raw").mkdir(parents=True)
        self.pr = folder/"prepared"
        self.pr.mkdir()
        self.instances = {}
        self.pins = {}
        ownership = {}
        for root_id in ("1","2"):
            (self.pr/("source"+root_id)).write_bytes(b"identical matched source")
        for name in NAMES:
            pub = self.pr/name
            pub.mkdir()
            binary, dso, obj = pub/"binary", pub/"private.so", pub/"primitive.o"
            # Four independent normal files, intentionally equal contents per kind.
            for path, data in ((binary,b"synthetic-binary"+name[0].encode()),
                               (dso,b"synthetic-dso"+name[0].encode()),(obj,b"object"+name[0].encode())):
                path.write_bytes(data)
            src=self.pr/("source"+name[1])
            for path in (binary,dso,obj,src):
                st=path.stat()
                ownership[str(path)]={**identity(path),"inode":st.st_ino,"device":st.st_dev,"mtime_ns":st.st_mtime_ns}
            for path in (binary,dso):
                self.pins[str(path)] = identity(path)
            self.instances[name] = dict(binary=str(binary),dso=str(dso),object=str(obj),source=str(src),
                          modules=sorted([str(binary), str(dso)]), checks={"result_size":SIZE})
        self.prepared = {"data":{"instances":self.instances, "pins":self.pins,"ownership":ownership}}

    def build(self, refus=None):
        for i,(role,cell) in enumerate(zip(("O1",*ROLES,"Q1"), (None,*([0]*32),None))):
            t = T0 + 10 + i*100_000_000
            before = saved_host(t)
            if refus == i:
                before["temperatures"]["fixture"] = 90000
            writej(self.root/f"host-{i:02d}-before.json",before)
            if refus == i:
                return
            writej(self.root/f"launch-{i:02d}.json", {"tick":t+1})
            pid,start,end = 4000+i,t+2,t+70_000_000
            unit = self.instances[role]
            rows = lines_for(role, cell, pid, start, unit["modules"],
                             [] if cell is None else [6_000_000 if role[0]=="O" else 3_000_000]*5)
            raw = self.root/"raw"/f"{i:04d}"
            raw.mkdir()
            emit_lines(raw/"stdout",rows)
            (raw/"stderr").write_bytes(b"")
            args = [unit["binary"], *(["--verify-only"] if cell is None else ["--measure","0","--cpu","2"])]
            writej(raw/"command.json", dict(index=i, argv=args, cwd=str(self.root), environment=ENV,
                   affinity=2, pid=pid, start_ns=start, end_ns=end, deadline_ns=start+20_000_000_000,
                   returncode=0, stdout=identity(raw/"stdout"), stderr=identity(raw/"stderr")))
            writej(self.root/f"host-{i:02d}-after.json",saved_host(end+1))

    def trace(self):
        # Replay mode only: all paths above are non-executable synthetic regular files.
        return self.runner.trace(self.root,self.prepared,T0,T0+180_000_000_000,True,
                                 time.monotonic_ns()+180_000_000_000)

    def change(self, ix, transform, stream="stdout"):
        raw = self.root/"raw"/f"{ix:04d}"
        cmdfile = raw/"command.json"; cmd=readj(cmdfile); original=cmd.copy()
        old = (raw/stream).read_bytes()
        if stream=="stdout":
            rows=[json.loads(s) for s in old.splitlines()]; transform(rows)
            emit_lines(raw/"stdout",rows); cmd["stdout"]=identity(raw/"stdout")
        else:
            transform(cmd)
        writej(cmdfile,cmd)
        try:
            with self.assertRaises((ValueError,KeyError)):
                self.trace()
        finally:
            (raw/stream).write_bytes(old); writej(cmdfile,original)

    def test_34_slots_require_their_own_publication_paths_even_at_equal_digests(self):
        self.build()
        survey=self.trace()
        self.assertEqual(survey["states"],["RAN"]*34)
        self.assertEqual(survey["decision"]["category"],"MATERIALLY_LOWER")
        for i,role in enumerate(("O1",*ROLES,"Q1")):
            if i not in (0,1,2,4,5,16,17,32,33):
                continue
            clone=role[0]+("2" if role[1]=="1" else "1")
            with self.subTest(ix=i,role=role):
                self.change(i,lambda rows: [r.update(modules=self.instances[clone]["modules"])
                                          for r in (rows[0],rows[-1])])
                self.change(i,lambda cmd: cmd.update(argv=[self.instances[clone]["binary"],*cmd["argv"][1:]]),
                            "command.json")
        self.change(17,lambda cmd: cmd.update(environment={**ENV,"ROLE":"Q1"}),"command.json")
        self.change(17,lambda cmd: cmd.update(cwd=str(self.pr)),"command.json")

    def test_resealed_identity_clock_work_and_refused_suffix(self):
        self.build()
        self.assertEqual(self.trace()["decision"]["category"],"MATERIALLY_LOWER")
        for key,value in (("verified_calls",511),("verified_elements",512*33),("output_hash",0),
                          ("cell",1),("k",139),("pid",4001),("wall_ns",3),
                          ("end_ns",T0+1),("retained_output_bytes",0),("affinity_after",[3])):
            with self.subTest(key=key):
                self.change(17,lambda rows,k=key,v=value: rows[5].update({k:v}))
        self.change(33,lambda rows: rows[1].update(wall_ns=20_000, end_ns=rows[1]["begin_ns"]+20_000))
        self.change(0,lambda rows: rows[-1].update(checks=441))
        self.change(32,lambda rows: rows.pop(-2))
        self.change(14,lambda rows: rows.insert(-1,rows[-2].copy()))
        self.change(1,lambda rows: rows[0].update(scope="including-release"))

    def test_unrun_tail_cannot_gain_a_later_launch(self):
        self.build(refus=12)
        trace=self.trace()
        self.assertEqual(trace["states"], ["RAN"]*12+["REFUSED_BEFORE_PROCESS"]+["NOT_RUN"]*21)
        self.assertEqual(trace["decision"]["status"],"INCONCLUSIVE")
        writej(self.root/"launch-19.json",{"tick":T0+100_000})
        with self.assertRaises(ValueError):
            self.trace()

    def test_observed_deadline_and_partial_prefix_do_not_invent_a_result(self):
        self.build(refus=17)
        h=self.root/"host-17-before.json"; row=readj(h)
        row.update(tick=T0+180_000_000_000, temperatures={"fixture":45000}); writej(h,row)
        t=self.trace()
        self.assertEqual(t["decision"]["reason"],"deadline")
        self.assertEqual(t["states"],["RAN"]*17+["REFUSED_BEFORE_PROCESS"]+["NOT_RUN"]*16)

    def envelope(self):
        # Prepare an outer gate and all ordinary raw data. Public audit does NOT
        # accept this stand-in or any caller-selected preparation verifier.
        self.build()
        data=self.prepared["data"]
        data.update(harness={"demonstration":identity(Path(self.instances["O1"]["source"]))},harness_commit="a"*40)
        writej(self.pr/"prepared.json",self.prepared)
        prep_id=identity(self.pr/"prepared.json")["sha256"]
        self.gate=self.pr.parent/"gate.json"
        plan=target.plan()
        writej(self.gate,dict(schema="mdslc.p7.gate.v1",plan_sha256=digest(plan),
                   prepared_sha256=prep_id,harness_sha256=digest(data["harness"]),
                   reviewed_commit="a"*40,protocol_reviewed=True,correctness_qualified=True,
                   independent_artifacts_qualified=True,independent_oracle_qualified=True,one_collection=True))
        self.claim=self.pr.parent/(".p7-collection-once-"+prep_id+".json")
        writej(self.claim,dict(schema="p7.once.v1",prepared=str(self.pr),collection=str(self.root),start_ns=T0))
        writej(self.root/"begin.json",dict(schema="p7.collection.v1",prepared=str(self.pr),prepared_sha256=prep_id,
              gate=str(self.gate),gate_identity=identity(self.gate),start_ns=T0,claim=str(self.claim),plan=plan))
        writej(self.root/"ready.json",{"tick":T0+1})
        last=readj(self.root/"host-33-after.json")["tick"]
        by_role={role:Fraction(ns,512) for role,ns in (("O1",6*FLOOR),("O2",6*FLOOR),
                                                       ("Q1",3*FLOOR),("Q2",3*FLOOR))}
        means=[[by_role[r].numerator,by_role[r].denominator] for r in ROLES]
        self.good=dict(trace=dict(states=["RAN"]*34,last_ns=last,decision=dict(
                 status="QUALIFIED",category="MATERIALLY_LOWER",failures=[],process_mean_ns=means,
                 contrasts={"O2_O1":[[1,1]]*4,"Q2_Q1":[[1,1]]*4,"Q1_O1":[[1,2]]*4,"Q2_O2":[[1,2]]*4})))
        self.reseal(self.good)

    def reseal(self,res,reason="MATERIALLY_LOWER",status="QUALIFIED",finish=None):
        raw=self.root/"raw"
        for d in raw.iterdir():
            if (d/"command.json").exists():
                p=d/"command.json";cmd=readj(p)
                writej(p,{**cmd,"stdout":identity(d/"stdout"),"stderr":identity(d/"stderr")})
        num=sum(p.stat().st_size for p in raw.rglob("*") if p.is_file())
        writej(self.root/"result.json",{**res,"raw_bytes":num})
        files={str(p.relative_to(self.root)):identity(p) for p in self.root.rglob("*")
               if p.is_file() and p not in (self.root/"seal.json",self.root/"closed.json")}
        writej(self.root/"seal.json",{"files":files,"result":identity(self.root/"result.json")})
        end=res["trace"]["last_ns"]+1 if finish is None else finish
        writej(self.root/"closed.json",dict(end_ns=end,seal=identity(self.root/"seal.json"),status=status,reason=reason))

    def audit_raw(self):
        return self.runner.audit_validated(self.root,self.pr,self.prepared,time.monotonic_ns()+180_000_000_000)

    def test_closed_aggregate_resealed_catalog_cannot_forge_decision_or_states(self):
        self.envelope()
        self.assertEqual(self.audit_raw()["status"],"QUALIFIED")
        for field in ("category","contrasts","states","process_mean_ns","last_ns"):
            bad=deepcopy(self.good); t=bad["trace"]
            if field=="category":
                t["decision"][field]="NO_COARSE_SEPARATION"
            elif field=="contrasts":
                t["decision"][field]["Q2_O2"][3]=[3,2]
            elif field=="states":
                t[field][-2]="NOT_RUN"
            elif field=="process_mean_ns":
                t["decision"][field][0][1]*=2
            else:
                t[field]+=1
            self.reseal(bad)
            with self.subTest(field=field),self.assertRaises(ValueError):
                self.audit_raw()
        self.reseal(self.good,finish=T0+180_000_000_001)
        with self.assertRaises(ValueError):
            self.audit_raw()
        self.reseal(self.good,"collection-deadline","INCONCLUSIVE",T0+180_000_000_001)
        self.assertEqual(self.audit_raw()["status"],"INCONCLUSIVE")

    def test_catalog_resealed_extras_gate_and_counterfeit_source_path(self):
        self.envelope(); self.assertEqual(self.audit_raw()["status"],"QUALIFIED")
        p=self.root/"unregistered.txt";p.write_text("hash me anyway"); self.reseal(self.good)
        with self.assertRaises(ValueError):
            self.audit_raw()
        p.unlink()
        for where in ("unregistered-empty","raw/9999","raw/0010/extra-empty"):
            folder=self.root/where;folder.mkdir();self.reseal(self.good)
            with self.subTest(extra=where),self.assertRaises(ValueError):
                self.audit_raw()
            folder.rmdir()
        flag="independent_artifacts_qualified"; g=readj(self.gate); writej(self.gate,{**g,flag:False})
        meta=readj(self.root/"begin.json"); writej(self.root/"begin.json",{**meta,"gate_identity":identity(self.gate)})
        self.reseal(self.good)
        with self.assertRaises(ValueError):
            self.audit_raw()
        writej(self.gate,g); writej(self.root/"begin.json",meta); self.reseal(self.good)
        self.assertEqual(self.audit_raw()["status"],"QUALIFIED")
        # Equal bytes at same path ≠ same prepared inode. The original is
        # renamed, not modified, so inode reuse can't accidentally pass.
        p=Path(self.instances["Q2"]["source"]); p.rename(p.with_suffix(".old")); p.write_bytes(p.with_suffix(".old").read_bytes())
        with self.assertRaises(ValueError):
            self.audit_raw()

    def test_refused_probe_requires_actual_interruption(self):
        self.build(refus=1)
        raw=self.root/"raw/0000";cmd=readj(raw/"command.json");out=raw/"stdout"
        rows=[json.loads(s) for s in out.read_text().splitlines()]
        for invalid in ([],rows[:1],rows[:2]):
            emit_lines(out,invalid); cmd.update(returncode=78,stdout=identity(out));writej(raw/"command.json",cmd)
            with self.subTest(prefix=len(invalid)),self.assertRaises(ValueError):
                self.trace()
        rows[1].update(sleep_rc=-1,sleep_errno=4)
        emit_lines(out,rows[:2]);cmd.update(stdout=identity(out));writej(raw/"command.json",cmd)
        # No after-guard or following precheck exists for an interrupted child.
        (self.root/"host-00-after.json").unlink();(self.root/"host-01-before.json").unlink()
        observed=self.trace()
        self.assertEqual(observed["states"],["STOPPED"]+["NOT_RUN"]*33)
        self.assertEqual(observed["decision"],{"status":"INCONCLUSIVE","reason":"sleep-refusal"})

    def test_prelaunch_deadline_needs_clock_witness_and_no_owned_child(self):
        self.build(refus=11)
        host=self.root/"host-11-before.json"; data=readj(host); data["temperatures"]={"fixture":45000}
        writej(host,data); deadline=T0+180_000_000_000
        writej(self.root/"launch-11.json",{"tick":deadline-1})
        halt=self.root/"halt-11.json";writej(halt,{"tick":deadline+1,"deadline_ns":deadline})
        observation=self.trace()
        self.assertEqual(observation["decision"],dict(status="INCONCLUSIVE",reason="prelaunch-deadline"))
        self.assertEqual(observation["states"],["RAN"]*11+["REFUSED_BEFORE_PROCESS"]+["NOT_RUN"]*22)
        writej(halt,{"tick":deadline-1,"deadline_ns":deadline})
        with self.assertRaises(ValueError):
            self.trace()
        writej(halt,{"tick":deadline+1,"deadline_ns":deadline});(self.root/"raw/0011").mkdir()
        with self.assertRaises(ValueError):
            self.trace()

    def test_same_role_replay_false_pid_and_swapped_physical_joins(self):
        self.build()
        self.assertEqual(self.trace()["decision"]["status"],"QUALIFIED")
        # Replay an earlier O1's entire NDJSON into a later O1, updating
        # *all* child PIDs and stream hashes but retaining the old wall ticks.
        later,earlier=3,1
        c=readj(self.root/"raw/0003/command.json")
        orig=[json.loads(x) for x in (self.root/"raw/0001/stdout").read_text().splitlines()]
        self.change(later,lambda rows: rows.__setitem__(slice(None),[{**r,"pid":c["pid"]} for r in orig]))
        self.change(later,lambda cmd:cmd.update(pid=4000+earlier),"command.json")
        # Role/instance information is authenticated by preparation. Replaying
        # a swapped already-prepared instance into the raw verifier cannot
        # convert matching hashes into proof that its executable was run.
        self.instances["O1"],self.instances["O2"]=self.instances["O2"],self.instances["O1"]
        with self.assertRaises(ValueError):
            self.trace()

    def test_file_budget_does_not_excuse_stderr_or_unexplained_exit(self):
        self.build(refus=1)
        d=self.root/"raw/0000"; rc=readj(d/"command.json")
        rows=(d/"stdout").read_text()
        unit=self.instances["O1"]; slot={"endpoint":"initial","role":"O1"}
        for bad in (-9,-25,7):
            with self.subTest(rc=bad),self.assertRaises(ValueError):
                self.runner.check_rows({**rc,"returncode":bad},rows,"",slot,unit)
        seen={**rc,"returncode":-25,"stderr":{"bytes":1<<19,"sha256":"0"*64}}
        with self.assertRaises(ValueError):
            self.runner.check_rows(seen,rows,"diagnostic",slot,unit)


class SemanticTests(unittest.TestCase):
    def test_all_timed_roles_join_actual_own_kind_controls_and_matched_source_context(self):
        import p7_prepare as prep
        stage = {"O":("f367c78707e4dd67d72537bf5354a1913fdcdd320aaffa2f3d0fa77c81cca012",
                      "70a5c9396f73b7351a7bc22dbcbdf276038ae27ab4225d7761535edce0560770"),
                 "Q":("7864ea0110a3567ad29c0f27d8a64369f05fb4f440625d457a4712b8021d3496",
                      "646175b20550acccf4c871209a31f57ad8108adac49d3fb5591c6e5449721384")}
        which = (*NAMES,"OC","QC","QE")
        what=("semantic_sha256","structured_sha256","bufferized_sha256")
        how=("transform_sha256","scheduled_sha256","issuer_manifest_sha256")
        h=lambda s: hashlib.sha256(s.encode()).hexdigest()
        instances = {r:{"manifest":{**{k:h(k) for k in what}, **{k:h(k+r[0]) for k in how},
                        "llvm_sha256":stage[r[0]][0],"object_sha256":stage[r[0]][1],
                        "source_context_sha256":h("root"+r[1])}} for r in which}
        prep.verify_instance_joins(instances)
        # Ordinary separate source roots MAY hash alike. Matching same-root
        # contexts are required without imposing any false cross-root inequality.
        identical=deepcopy(instances)
        for row in identical.values():
            row["manifest"]["source_context_sha256"]=h("no-synthetic-entropy")
        prep.verify_instance_joins(identical)
        for role in which:
            absent={r:v for r,v in instances.items() if r!=role}
            with self.subTest(missing=role), self.assertRaises((ValueError,KeyError)):
                prep.verify_instance_joins(absent)
            for key in (*what,*how,"llvm_sha256","object_sha256"):
                bad=deepcopy(instances); bad[role]["manifest"][key]=h("corrupted")
                with self.subTest(role=role,key=key), self.assertRaises(ValueError):
                    prep.verify_instance_joins(bad)
        for role in ("Q1","Q2","QC"):
            bad=deepcopy(instances); bad[role]["manifest"]["source_context_sha256"]=h("different-root")
            with self.subTest(role=role),self.assertRaises(ValueError):
                prep.verify_instance_joins(bad)
        for role in ("Q1","Q2","QC","QE"):
            bad=deepcopy(instances);bad[role]["manifest"]=instances["O1"]["manifest"].copy()
            with self.subTest(swapped=role),self.assertRaises(ValueError):
                prep.verify_instance_joins(bad)
        for key in what:
            bad=deepcopy(instances)
            for r in ("Q1","Q2","QC","QE"):
                bad[r]["manifest"][key]=h("internally-consistent-but-different-WHAT")
            with self.subTest(cross_kind=key), self.assertRaises(ValueError):
                prep.verify_instance_joins(bad)

    def test_root_pairings_issued_graph_and_control_coverage(self):
        import p7_prepare as prep
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            expected_names=("O1","O2","Q1","Q2","OC","QC","QE")
            expected_graph=["ldd:"+x for x in ("driver","cxx","linker","objdump","git","nm","readelf")]
            expected_graph += ["harness-head","harness-blobs","producer-id","producer-fixtures","version"]
            units=[prep.publication(root,n) for n in expected_names]
            self.assertEqual([u[0] for u in units], [root/"bin"/("u"+str(i)) for i in range(7)])
            src=[u[1] for u in units]
            self.assertEqual(src[:4],[root/"inputs"/r/"call_return.mdsl" for r in ("r1","r2","r1","r2")])
            self.assertEqual(src[4:],[root/"inputs"/p for p in ("source_pattern/connected.mdsl",
                "source_pattern/connected.mdsl","source_pattern_peel/end_k.mdsl")])
            self.assertEqual([u[2] for u in units],["p1_pipeline"]*4+["source_pattern_pipeline"]*2+["source_peel_end_k"])
            for n in expected_names:
                steps=["issue","bin-needed","dso-needed","dso-local","dso-export","bin-ldd","leaf-asm"]
                if n in NAMES:
                    steps.extend(("host-local","host-asm"))
                steps.append("correctness")
                expected_graph.extend(n+":"+s for s in steps)
            self.assertEqual(prep.graph(),expected_graph)
            self.assertEqual(len(set(expected_graph)),76)
            self.assertEqual([target.plan()[key] for key in ("prepare_directory_queries",
                              "collection_directory_queries","audit_children")],[1,1,0])
            (root/"inputs").mkdir()
            files=prep.fixtures(root,False)
            self.assertEqual(set(files),set(src)|{root/"inputs"/"source_pattern"/"math_helper.h"})
            self.assertEqual(src[0].read_bytes(),src[1].read_bytes())
            self.assertNotEqual(src[0].stat().st_ino,src[1].stat().st_ino)
            self.assertEqual(prep.fixtures(root,True),files)
            src[1].unlink(); os.link(src[0],src[1])
            with self.assertRaises(ValueError):
                prep.fixtures(root,True)

    def test_consistent_but_wrong_historical_producer_cannot_authenticate(self):
        import p7_prepare as prep
        self.assertEqual(prep.RECEIPT,"f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387")
        self.assertEqual(prep.INVENTORY,"310765004f113ca850025d05a9618733b4e6528b2df81b210f4d84ffb0022ee3")
        self.assertEqual(prep.HISTORIC,"23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813")
        self.assertEqual(target.plan()["producer"],"344c254e98ab4b36744c262320c68857b2d5041f")
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); sdk=root/"sdk"; sdk.mkdir()
            receipt=root/"producer.json"
            for ident in (target.plan()["producer"], target.plan()["canonical_method"]):
                writej(receipt,{"source_commit":ident,"source_clean":True,"inventory_sha256":prep.INVENTORY})
                with self.assertRaises(ValueError):
                    prep.retained_producer(receipt,sdk)

    def test_distinct_publications_may_have_equal_bytes_but_not_alias_paths(self):
        from p7_support import physical
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            a,b = p/"u0",p/"u1"
            a.write_bytes(b"same issued bytes"); b.write_bytes(a.read_bytes())
            x,y = physical(a),physical(b)
            self.assertEqual(x["sha256"],y["sha256"])
            self.assertNotEqual((x["device"],x["inode"]),(y["device"],y["inode"]))
            (p/"sym").symlink_to(a)
            with self.assertRaises(ValueError):
                physical(p/"sym")
            os.link(a,p/"hard")
            for target_path in (a,p/"hard"):
                with self.assertRaises(ValueError):
                    physical(target_path)

    def test_noncall_clock_immediate_and_branch_bytes_cannot_be_relabelled(self):
        from p7_elf import host_instructions
        # A small contiguous byte fixture; neither disassembly nor bytes run.
        start = 0x8100
        instr = [(start,"bf 01 00 00 00 movl $0x1, %edi"),(start+5,"75 f9 jne 0x8100 <loop>")]
        actual = bytes.fromhex("bf0100000075f9")
        _, encoding = host_instructions(None,start,actual,instr)
        for offset,val in ((1,3),(5,0x74),(6,0xfe)):
            changed=bytearray(actual); changed[offset]=val
            with self.subTest(offset=offset):
                with self.assertRaises(ValueError):
                    host_instructions(None,start,bytes(changed),instr)
                # Rewriting the byte *and* receipt produces a different
                # independently pinned encoding even with identical mnemonics.
                i=0 if offset<5 else 1
                forged=instr.copy()
                forged[i]=(instr[i][0], (changed[:5] if not i else changed[5:]).hex(" ")
                           +" "+("movl $0x1, %edi" if not i else "jne 0x8100 <loop>"))
                self.assertNotEqual(host_instructions(None,start,bytes(changed),forged)[1],encoding)
        for incomplete in (instr[:1], [instr[0],(start+6,instr[1][1])]):
            with self.assertRaises(ValueError):
                host_instructions(None,start,actual,incomplete)

    def test_isolated_process_cannot_import_unbound_checkout_file(self):
        # An actual clean interpreter matters: unittest already imported stdlib
        # modules here. Explicitly query a fresh, never-before-imported sentinel
        # too, so success cannot depend on incidental preloading of subprocess.
        source_root = HERE.parents[2]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name in ("compiler/benchmarks/source_timing_method", "compiler/benchmarks/source_pattern",
                         "compiler/benchmarks/source_pattern_compare", "compiler/tests/source_pattern",
                         "compiler/tests/source_pattern_peel"):
                dest = root/name; dest.mkdir(parents=True)
                for original in (source_root/name).glob("*.py"):
                    if original.name != "adversarial_tests.py":
                        shutil.copyfile(original,dest/original.name)
            p7 = root/"compiler/benchmarks/source_pattern_compare"
            # The entrypoint bootstrap itself, not our test finder, supplies
            # the P7 dependencies. run_path under a non-main name never reaches
            # a prepare/collect subcommand. No compiler, binary, or SDK exists
            # in the miniature tree. Rejecting the mini checkout is also safe
            # if a closed inventory checker clearly reports the extra module.
            code = ("import runpy,sys,importlib.util; "
                    "runpy.run_path(sys.argv[1],run_name='p7_bootstrap_probe'); "
                    "assert importlib.util.find_spec('p7_unreviewed_sentinel') is None, "
                    "'unbound checkout file is importable'; print('ISOLATED')")
            for tree in (None, p7, p7.parent/"source_timing_method"):
                decoys = [] if tree is None else [tree/(name+".py") for name in ("p7_unreviewed_sentinel","subprocess")]
                for path in decoys:
                    path.write_text("raise AssertionError('unbound module executed')\n")
                with self.subTest(extra_dir=tree):
                    proc = subprocess.run([sys.executable,"-I","-S","-B","-c",code,str(p7/"run.py")],
                                          cwd=root, capture_output=True, text=True, timeout=10, check=False)
                    self.assertNotIn("unbound module executed",proc.stderr)
                    if tree is not None and proc.returncode:
                        self.assertRegex(proc.stderr,r"(?i)(unexpected|unregistered|untrusted) (checkout |helper |python )?module")
                    else:
                        self.assertEqual((proc.returncode,proc.stdout.strip()),(0,"ISOLATED"),proc.stderr)
                    cli=subprocess.run([sys.executable,"-I","-S","-B",str(p7/"run.py"),"plan"],
                                       cwd=root,capture_output=True,text=True,timeout=10,check=False)
                    self.assertEqual(cli.returncode,0,cli.stderr)
                    self.assertEqual(json.loads(cli.stdout),target.plan())
                for path in decoys:
                    path.unlink()

    def test_fixture_and_independent_output_signatures(self):
        import p7_support as s
        self.assertEqual(hashlib.sha256(s.source.render()).hexdigest(),
                         "4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d")
        value, witnesses = outputs()
        self.assertEqual(value, 0xc39392caca6a7325)
        self.assertEqual(witnesses, s.p6prep.WITNESSES)
        for i in range(4):
            self.assertNotEqual(witnesses[i], witnesses[8+i])
            self.assertNotEqual(witnesses[4+i], witnesses[8+i])
        body = s.source.render().decode()
        self.assertIn("clock_gettime(CLOCK_MONOTONIC",body)
        left = body.index("const auto begin=wall_now();")
        right = body.index("const auto end=wall_now();", left)
        interval = "".join(body[left:right].split())
        self.assertIn("results.emplace_back(data.call(r%sequence_count))", interval)
        self.assertNotIn("clear()", interval)


if __name__ == "__main__":
    unittest.main()
