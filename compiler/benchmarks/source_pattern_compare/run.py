#!/usr/bin/env python3
"""P7: fixed old/peeled 5x3 comparison. Prepare, collect once, or replay without children."""
import argparse
import importlib.util
import json
from pathlib import Path
import signal
import sys

# Isolated Python omits the script directory. Bootstrap *one named file*;
# its closed finder exposes only an explicit list of checkout modules.
if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    raise SystemExit("use python3 -I -S -B")
location=Path(__file__).resolve().with_name("p7_support.py")
if "p7_support" in sys.modules:
    if Path(sys.modules["p7_support"].__file__).resolve()!=location:
        raise RuntimeError("unexpected module p7_support")
else:
    spec=importlib.util.spec_from_file_location("p7_support",location)
    module=importlib.util.module_from_spec(spec); sys.modules[spec.name]=module; spec.loader.exec_module(module)
from p7_support import c,e,harness,physical,external_directory
import p7_plan as plan
import p7_prepare as prep


def gate(path,prepared,root):
    g=e.read(path)
    c.exact(g,dict(schema="mdslc.p7.gate.v1",plan_sha256=e.base.digest(plan.plan()),
                   prepared_sha256=e.ident(root/"prepared.json")["sha256"],
                   harness_sha256=e.base.digest(prepared["data"]["harness"]),
                   reviewed_commit=prepared["data"]["harness_commit"],protocol_reviewed=True,
                   correctness_qualified=True,independent_artifacts_qualified=True,
                   independent_oracle_qualified=True,one_collection=True))
    return g


def command_for(instance,slot):
    return ([instance["binary"],"--verify-only"] if "endpoint" in slot else
            [instance["binary"],"--measure","0","--cpu",str(c.CPU)])


def live_pins(instance,pins,ownership):
    for field in ("binary","dso","object","source"):
        path=instance[field]; c.exact(physical(Path(path)),ownership[path])
    for path in instance["modules"]:
        c.exact(e.ident(path),pins[path])


def check_rows(rec,out,err,slot,instance):
    rc=rec["returncode"]; late=rec["end_ns"]>rec["deadline_ns"]
    killed=rc==-signal.SIGKILL and rec["end_ns"]>=rec["deadline_ns"]
    fsize=rc==-signal.SIGXFSZ and max(rec["stdout"]["bytes"],rec["stderr"]["bytes"])==(1<<19)
    interrupted="endpoint" in slot and rc==78
    # Late success still needs complete, correct NDJSON, never a free pass for
    # missing data. Only an evidenced killed writer can leave a final fragment.
    c.require(rc==0 or killed or fsize or interrupted,"invalid native exit")
    c.exact(err,"")
    partial=killed or fsize
    rows=([e.base.strict_json(s) for s in out.split("\n")[:-1]] if partial else e.ndjson(out))
    if rows:
        c.exact(rows[0].get("modules"),instance["modules"])
        c.exact(rows[0].get("result_size"),instance["checks"]["result_size"])
    walls=c.check_process(rows,cell=slot.get("cell"),cpu=c.CPU,pid=rec["pid"],start_ns=rec["start_ns"],
                          end_ns=rec["end_ns"],partial=bool(partial or interrupted),interrupted=interrupted)
    if interrupted or killed or late or fsize:
        raise e.Refused("sleep-refusal" if interrupted else "child-file-budget" if fsize else "child-deadline")
    return walls


def trace(root,prepared,start,deadline,replay,audit_deadline=None):
    seq=plan.slots(); elapsed=[]; states=["NOT_RUN"]*len(seq); prev=start
    names=set(); processes=set(); pids=set(); reason=None
    data=prepared["data"]
    def host(i,suffix):
        nonlocal prev
        key=f"host-{i:02d}-{suffix}.json"
        if not replay:
            e.write(root/key,e.host())
        h=e.read(root/key); names.add(key)
        ok=e.host_ok(h); prev=c.integer(h["tick"],prev)
        if prev>=deadline:
            raise e.Refused("deadline")
        if not ok:
            raise e.Refused("host-guard")
    try:
        for i,slot in enumerate(seq):
            instance=data["instances"][slot["role"]]
            if replay:
                e.time_left(audit_deadline)
            host(i,"before")
            live_pins(instance,data["pins"],data["ownership"])
            key=f"launch-{i:02d}.json"
            if not replay:
                e.write(root/key,dict(tick=e.now()))
            stamp=e.read(root/key); names.add(key); c.exact(stamp,dict(tick=c.integer(stamp["tick"],prev)))
            prev=stamp["tick"]
            if prev>=deadline:
                raise e.Refused("deadline")
            rec,out,err=e.run_command(root,i,command_for(instance,slot),deadline,plan.PROCESS_SECONDS,c.CPU,replay)
            c.require(rec["pid"] not in pids and prev<=rec["start_ns"]<deadline,"duplicate PID or bad interval")
            pids.add(rec["pid"]); processes.add(f"{i:04d}"); prev=rec["end_ns"]; states[i]="RAN"
            walls=check_rows(rec,out,err,slot,instance)
            if "endpoint" not in slot:
                elapsed.append(walls)
            live_pins(instance,data["pins"],data["ownership"])
            host(i,"after")
    except e.Refused as error:
        reason=str(error)
        if reason=="prelaunch-deadline":
            key=f"halt-{i:02d}.json"; names.add(key); prev=c.integer(e.read(root/key)["tick"],prev)
        states[i]="STOPPED" if states[i]=="RAN" else "REFUSED_BEFORE_PROCESS"
    except Exception as error:
        if not replay:
            states[i]="INVALID"
            e.write(root/"invalid-trace.json",dict(states=states,slot=i,reason=str(error)))
        raise
    c.exact({p.name for pat in ("host-*.json","launch-*.json","halt-*.json") for p in root.glob(pat)},names)
    prep.named(root/"raw",processes)
    return dict(states=states,last_ns=prev,decision=(dict(status="INCONCLUSIVE",reason=reason) if reason
                                                     else plan.judge(elapsed)))


def endpoint_identity(p,pr):
    for path,wanted in p["data"]["pins"].items():
        c.exact(e.ident(path),wanted)
    for path,wanted in p["data"]["ownership"].items():
        c.exact(physical(Path(path)),wanted)
    c.exact(harness(),p["data"]["harness"])
    c.exact(e.base.digest(e.p1.inventory(Path(p["prefix"]))),prep.INVENTORY)
    c.exact(e.ident(pr/"prepared.json"),e.read(pr/"prepared-seal.json")["prepared"])


def claim_path(pr):
    return pr.parent/(".p7-collection-once-"+e.ident(pr/"prepared.json")["sha256"]+".json")


def meta_record(pr,gp,start):
    return dict(schema="p7.collection.v1",prepared=str(pr),prepared_sha256=e.ident(pr/"prepared.json")["sha256"],
                gate=str(gp),gate_identity=e.ident(gp),start_ns=start,claim=str(claim_path(pr)),plan=plan.plan())


def no_rows(start,reason):
    return dict(states=["NOT_RUN"]*len(plan.slots()),last_ns=start,decision=dict(status="INCONCLUSIVE",reason=reason))


def terminal(root,result,finish,deadline):
    late=finish>deadline
    d=result["decision"]
    return dict(end_ns=finish,seal=e.ident(root/"seal.json"),status="INCONCLUSIVE" if late else d["status"],
                reason="collection-deadline" if late else d.get("reason",d.get("category") or "qualification-gates"))


def collect(args):
    c.require(args.observed_host_checks_only,"explicit observed-host acknowledgement required")
    start=e.now(); deadline=start+plan.COLLECTION_SECONDS*c.NS
    root=external_directory(args.output); (root/"raw").mkdir()
    pr=args.prepared.resolve(strict=True); gp=args.gate.resolve(strict=True)
    e.write(claim_path(pr),dict(schema="p7.once.v1",prepared=str(pr),collection=str(root),start_ns=start))
    e.write(root/"begin.json",meta_record(pr,gp,start))
    try:
        try:
            p=prep.audit_prepared(pr,deadline); gate(gp,p,pr)
        except e.Refused:
            result=no_rows(start,"deadline")
        else:
            ready=e.now(); e.write(root/"ready.json",dict(tick=ready))
            if ready>=deadline:
                result=no_rows(start,"precheck-deadline")
            else:
                result=trace(root,p,ready,deadline,False)
                endpoint_identity(p,pr)
        raw=e.p1.tree_bytes(root/"raw")
        e.write(root/"result.json",dict(trace=result,raw_bytes=raw))
        files=e.inventory(root)
        c.require(sum(v["bytes"] for v in files.values())<=plan.RAW_CAP,"collection byte limit")
        e.write(root/"seal.json",dict(files=files,result=e.ident(root/"result.json")))
        finish=e.now(); closed=terminal(root,result,finish,deadline); e.write(root/"closed.json",closed)
        c.require(e.p1.tree_bytes(root)<=plan.RAW_CAP,"actual retained collection over cap")
        return closed["status"]
    except Exception as error:
        e.write(root/"integrity-failure.json",dict(status="INVALID",reason="integrity",detail=str(error)))
        raise


def audit_validated(root,pr,p,limit):
    """Internal raw replay after mandatory preparation qualification; never a CLI entry."""
    meta=e.read(root/"begin.json"); gp=Path(meta["gate"]); start=c.integer(meta["start_ns"],1)
    deadline=start+plan.COLLECTION_SECONDS*c.NS
    gate(gp,p,pr); c.exact(meta,meta_record(pr,gp,start))
    c.exact(e.read(claim_path(pr)),dict(schema="p7.once.v1",prepared=str(pr),collection=str(root),start_ns=start))
    seal=e.read(root/"seal.json"); closed=e.read(root/"closed.json")
    files=e.inventory(root)
    for key in ("closed.json","seal.json"):
        del files[key]
    c.exact(seal,dict(files=files,result=e.ident(root/"result.json")))
    finish=c.integer(closed["end_ns"],start+1)
    for child in root.iterdir():
        c.require(child.name in ("raw","begin.json","result.json","seal.json","closed.json","ready.json") or
                  (child.name.startswith(("host-","launch-","halt-")) and child.name.endswith(".json")),
                  "unregistered collection entry")
    ready=root/"ready.json"
    if ready.exists():
        stamp=e.read(ready); c.exact(stamp,dict(tick=c.integer(stamp["tick"],start,finish)))
    if not ready.exists() or stamp["tick"]>=deadline:
        c.require(finish>=deadline,"unexplained missing readiness")
        expected=no_rows(start,"precheck-deadline" if ready.exists() else "deadline")
        prep.named(root/"raw",[])
        c.require(not any(list(root.glob(pat)) for pat in ("host-*.json","launch-*.json","halt-*.json")),
                  "unrun precheck includes host/launch rows")
    else:
        expected=trace(root,p,stamp["tick"],deadline,True,limit)
    c.require(expected["last_ns"]<=finish,"terminal time precedes observation")
    c.require(e.p1.tree_bytes(root)<=plan.RAW_CAP,"actual retained collection over cap")
    c.exact(e.read(root/"result.json"),dict(trace=expected,raw_bytes=e.p1.tree_bytes(root/"raw")))
    c.exact(closed,terminal(root,expected,finish,deadline)); e.time_left(limit)
    return closed


def audit_collection(root):
    limit=e.now()+plan.AUDIT_SECONDS*c.NS; root=Path(root).resolve(strict=True)
    pr=Path(e.read(root/"begin.json")["prepared"])
    p=prep.audit_prepared(pr,limit)
    closed=audit_validated(root,pr,p,limit)
    endpoint_identity(p,pr); e.time_left(limit)
    return closed


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_subparsers(dest="mode",required=True)
    for mode,flags in (("prepare",("prefix","output","producer-receipt")),("collect",("prepared","output","gate")),
                       ("audit-prepared",("prepared",)),("audit",("collection",)),("plan",())):
        sub=modes.add_parser(mode)
        for flag in flags:
            sub.add_argument("--"+flag,type=Path,required=True)
        if mode=="collect":
            sub.add_argument("--observed-host-checks-only",action="store_true")
    args=parser.parse_args(argv)
    try:
        if args.mode=="plan":
            print(json.dumps(plan.plan(),sort_keys=True,indent=2)); return 0
        if args.mode=="prepare":
            prep.prep(args); print("PREPARED (untimed)"); return 0
        if args.mode=="audit-prepared":
            prep.audit_prepared(args.prepared,e.now()+plan.AUDIT_SECONDS*c.NS); print("PREPARED AUDIT OK"); return 0
        status=collect(args) if args.mode=="collect" else audit_collection(args.collection)["status"]
        print(status); return {"QUALIFIED":0,"INCONCLUSIVE":78,"INVALID":1}[status]
    except Exception as error:
        print("INVALID / evidence not qualified:",error,file=sys.stderr); return 1


if __name__=="__main__":
    raise SystemExit(main())
