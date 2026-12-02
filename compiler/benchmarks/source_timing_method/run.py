#!/usr/bin/env python3
"""P6: prepare (untimed), collect (one coordinated attempt), or audit (no children)."""
import argparse
from pathlib import Path
import sys

import evidence as e
import prepare as prep
import protocol as c


def slots():
    return [dict(endpoint="initial")] + c.order() + [dict(endpoint="final")]


def gate(path, prepared, root):
    g = e.read(path)
    c.exact(g,dict(schema="mdslc.p6.gate.v1", plan_sha256=e.base.digest(c.plan()),
                   prepared_sha256=e.ident(root/"prepared.json")["sha256"],
                   harness_sha256=e.base.digest(prepared["data"]["harness"]),
                   reviewed_commit=prepared["data"]["harness_commit"], protocol_reviewed=True,
                   correctness_qualified=True, one_collection=True))
    return g


def command_for(instance, slot):
    return ([instance["binary"],"--verify-only"] if "endpoint" in slot else
            [instance["binary"],"--measure",str(slot["cell"]),"--cpu",str(c.CPU)])


def live_pins(instance, pins):
    for path in instance["modules"]:
        c.exact(e.ident(path),pins[path])


def check_rows(rec, out, err, slot, instance):
    c.exact(err,"")
    limited = None
    try:
        e.check_window(rec)
    except e.Refused as refusal:
        limited = str(refusal)
    if limited:
        # A killed writer may have an uncommitted final fragment. Preserve its
        # bytes in stdout, validate every complete line, never invent a sample.
        lines = [e.base.strict_json(x) for x in out.split("\n")[:-1]]
    else:
        lines = e.ndjson(out)
    if lines:
        c.exact(lines[0].get("modules"),instance["modules"])
        c.exact(lines[0].get("result_size"),instance["checks"]["result_size"])
    interrupted = "endpoint" in slot and rec["returncode"]==78 and limited is None
    if not limited and not interrupted:
        c.exact(rec["returncode"],0)
    walls = c.check_process(lines,cell=slot.get("cell"),cpu=c.CPU,pid=rec["pid"],
                            start_ns=rec["start_ns"],end_ns=rec["end_ns"],
                            partial=bool(limited or interrupted),interrupted=interrupted)
    if limited or interrupted:
        raise e.Refused(limited or "sleep-refusal")
    return walls


def trace(root, prepared, start, deadline, replay, audit_deadline=None):
    seq = slots(); elapsed = []; states = ["NOT_RUN"]*len(seq); prev=start; active=-1
    observed=set(); processes=set(); pids=set(); failure=None; reason=None
    instance=prepared["data"]["instances"]["timed"]; pins=prepared["data"]["pins"]
    def observed_host(i, suffix):
        nonlocal prev
        name=f"host-{i:02d}-{suffix}.json"
        if not replay:
            e.write(root/name,e.host())
        h=e.read(root/name); observed.add(name)
        c.require(prev <= h["tick"], "host/command chronology"); prev=h["tick"]
        if h["tick"]>=deadline:
            raise e.Refused("deadline")
        if not e.host_ok(h):
            raise e.Refused("host-guard")
    try:
        for i,slot in enumerate(seq):
            active=i
            if replay:
                e.time_left(audit_deadline)
            observed_host(i,"before")
            live_pins(instance,pins)
            if not replay:
                # Retain a clock witness even when the budget expires hashing.
                e.write(root/f"launch-{i:02d}.json",dict(tick=e.now()))
            launch_name=f"launch-{i:02d}.json"; stamp=e.read(root/launch_name)
            observed.add(launch_name); c.exact(stamp,dict(tick=c.integer(stamp["tick"],prev)))
            prev=stamp["tick"]
            if prev>=deadline:
                raise e.Refused("deadline")
            rec,out,err=e.run_command(root,i,command_for(instance,slot),deadline,c.PROCESS_SEC,c.CPU,replay)
            c.require(rec["pid"] not in pids,"duplicate process identity"); pids.add(rec["pid"])
            c.require(prev<=rec["start_ns"]<rec["end_ns"] and rec["start_ns"]<deadline,"process chronology")
            processes.add(f"{i:04d}"); prev=rec["end_ns"]; states[i]="RAN"
            walls=check_rows(rec,out,err,slot,instance)
            if "endpoint" not in slot:
                elapsed.append(walls)
            live_pins(instance,pins)
            observed_host(i,"after")
    except e.Refused as err:
        reason=str(err)
        if reason=="prelaunch-deadline":
            name=f"halt-{active:02d}.json"; observed.add(name)
            prev=c.integer(e.read(root/name)["tick"],prev)
        if states[active]=="RAN":
            states[active]="STOPPED"
        else:
            states[active]="REFUSED_BEFORE_PROCESS"
        failure=dict(status="INCONCLUSIVE",reason=reason)
    files={p.name for pattern in ("host-*.json","launch-*.json","halt-*.json") for p in root.glob(pattern)}
    c.exact(files,observed)
    c.exact({d.name for d in (root/"raw").iterdir()},processes)
    return dict(states=states, last_ns=prev, decision=failure or c.judge(elapsed))


def endpoint_identity(prepared, prepared_root):
    p=prepared
    for path,wanted in p["data"]["pins"].items():
        c.exact(e.ident(path),wanted)
    c.exact(e.harness(),p["data"]["harness"])
    c.exact(e.base.digest(e.p1.inventory(Path(p["prefix"]))),e.read(Path(p["receipt"]))["inventory_sha256"])
    c.exact(e.ident(prepared_root/"prepared.json"),e.read(prepared_root/"prepared-seal.json")["prepared"])


def collect(args):
    c.require(args.observed_host_checks_only,"explicit observed-host acknowledgement required")
    start=e.now(); deadline=start+c.COLLECT_SEC*c.NS
    root=e.p1.new_external_directory(args.output)
    (root/"raw").mkdir()
    pr=args.prepared.resolve(strict=True); gp=args.gate.resolve(strict=True)
    claim=pr.parent/(".p6-collection-once-"+e.ident(pr/"prepared.json")["sha256"]+".json")
    # A refusal consumes this named capsule. No deletion/resume/alternate output.
    e.write(claim,dict(schema="p6.once.v1",prepared=str(pr),collection=str(root),start_ns=start))
    meta=dict(schema="p6.collection.v1",prepared=str(pr),prepared_sha256=e.ident(pr/"prepared.json")["sha256"],
              gate=str(gp),gate_identity=e.ident(gp),start_ns=start,claim=str(claim),plan=c.plan())
    e.write(root/"begin.json",meta)
    try:
        p=prep.audit_prepared(pr,deadline); gate(gp,p,pr)
        e.write(root/"ready.json",dict(tick=e.now()))
        ready=e.read(root/"ready.json")["tick"]
        if ready>=deadline:
            raise e.Refused("precheck-deadline")
        result=trace(root,p,ready,deadline,False)
        endpoint_identity(p,pr)
    except e.Refused as error:
        # This path is reserved for a precheck deadline. In-process/host
        # refusals already have their exact raw prefix and states in trace().
        result=dict(states=["NOT_RUN"]*18,last_ns=start,decision=dict(status="INCONCLUSIVE",reason=str(error)))
    except Exception as error:
        e.write(root/"integrity-failure.json",dict(status="FAILED",reason="integrity",detail=str(error)))
        raise
    budget = e.p1.tree_bytes(root/"raw")
    c.require(budget<=c.RAW,"raw budget")
    e.write(root/"result.json",dict(trace=result,raw_bytes=budget))
    files=e.inventory(root)
    c.require(sum(v["bytes"] for v in files.values())<=c.RAW,"whole collection retained bytes")
    e.write(root/"seal.json",dict(files=files,result=e.ident(root/"result.json")))
    # External closing observation is written only AFTER the complete payload
    # and seal have been closed; marker's self-write is not part of the estimand.
    finish=e.now(); status=result["decision"]["status"] if finish<=deadline else "INCONCLUSIVE"
    e.write(root/"closed.json",dict(end_ns=finish,seal=e.ident(root/"seal.json"),status=status,
                                   reason="collection-deadline" if finish>deadline else result["decision"]["reason"]))
    return status


def audit_collection(root):
    limit=e.now()+c.AUDIT_SEC*c.NS
    root=Path(root).resolve(strict=True); meta=e.read(root/"begin.json")
    pr=Path(meta["prepared"]); gp=Path(meta["gate"]); start=c.integer(meta["start_ns"],1)
    deadline=start+c.COLLECT_SEC*c.NS
    p=prep.audit_prepared(pr,limit); gate(gp,p,pr)
    claim=pr.parent/(".p6-collection-once-"+e.ident(pr/"prepared.json")["sha256"]+".json")
    c.exact(e.read(claim),dict(schema="p6.once.v1",prepared=str(pr),collection=str(root),start_ns=start))
    c.exact(meta,dict(schema="p6.collection.v1",prepared=str(pr),prepared_sha256=e.ident(pr/"prepared.json")["sha256"],
                      gate=str(gp),gate_identity=e.ident(gp),start_ns=start,claim=str(claim),plan=c.plan()))
    sealed=e.read(root/"seal.json"); closed=e.read(root/"closed.json")
    files=e.inventory(root)
    for key in ("closed.json","seal.json"):
        del files[key]
    c.exact(sealed,dict(files=files,result=e.ident(root/"result.json")))
    finish=c.integer(closed["end_ns"],start+1)
    fixed={"raw","begin.json","result.json","seal.json","closed.json"}
    for path in root.iterdir():
        c.require(path.name in fixed or path.name=="ready.json" or
                  (path.name.startswith(("host-","launch-","halt-")) and path.name.endswith(".json")),
                  "unexpected collection entry")
    ready=root/"ready.json"
    if ready.exists():
        h=e.read(ready)
        c.exact(h,dict(tick=c.integer(h["tick"],start,finish)))
    if not ready.exists() or e.read(ready)["tick"]>=deadline:
        c.require(finish>=deadline, "unexplained missing readiness")
        expected=dict(states=["NOT_RUN"]*18,last_ns=start,decision=dict(status="INCONCLUSIVE",
                       reason="precheck-deadline" if ready.exists() else "deadline"))
        c.exact(list((root/"raw").iterdir()),[])
        c.require(not any(list(root.glob(pat)) for pat in ("host-*.json","launch-*.json","halt-*.json")),
                  "unrun precheck unexpectedly has host/launch rows")
    else:
        ready_ns=c.integer(e.read(ready)["tick"],start,finish)
        expected=trace(root,p,ready_ns,deadline,True,limit)
    c.require(expected["last_ns"]<=finish,"terminal seal precedes observation")
    endpoint_identity(p,pr)
    budget=e.p1.tree_bytes(root/"raw")
    c.require(budget<=c.RAW and e.p1.tree_bytes(root)<=c.RAW,"actual bytes exceed cap")
    c.exact(e.read(root/"result.json"),dict(trace=expected,raw_bytes=budget))
    status=expected["decision"]["status"] if finish<=deadline else "INCONCLUSIVE"
    c.exact(closed,dict(end_ns=finish,seal=e.ident(root/"seal.json"),status=status,
                        reason="collection-deadline" if finish>deadline else expected["decision"]["reason"]))
    e.time_left(limit)
    return closed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_subparsers(dest="mode",required=True)
    p=modes.add_parser("prepare")
    for flag in ("prefix","output","producer-receipt"):
        p.add_argument("--"+flag,type=Path,required=True)
    p=modes.add_parser("collect")
    for flag in ("prepared","output","gate"):
        p.add_argument("--"+flag,type=Path,required=True)
    p.add_argument("--observed-host-checks-only",action="store_true")
    for mode,arg in (("audit-prepared","prepared"),("audit","collection")):
        modes.add_parser(mode).add_argument("--"+arg,type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.mode=="prepare":
            prep.prep(args); print("PREPARED (untimed)"); return 0
        if args.mode=="audit-prepared":
            prep.audit_prepared(args.prepared,e.now()+c.AUDIT_SEC*c.NS); print("PREPARED AUDIT OK"); return 0
        status=collect(args) if args.mode=="collect" else audit_collection(args.collection)["status"]
        print(status); return {"PASS":0,"INCONCLUSIVE":78,"FAILED":1}[status]
    except Exception as error:
        print("FAILED / evidence not qualified:",error,file=sys.stderr); return 1


if __name__=="__main__":
    raise SystemExit(main())
