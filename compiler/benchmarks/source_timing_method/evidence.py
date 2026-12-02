"""Small Linux-only receipt primitives for the one frozen experiment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

import protocol as c
import source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P1 = HERE.parent / "source_pattern"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if name in sys.modules:
        module = sys.modules[name]
        c.exact(Path(module.__file__).resolve(), path.resolve())
        return module
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load("contract", P1 / "contract.py")
p1 = load("p6_original_p1_helpers", P1 / "run.py")
inspector = load("p6_original_tile_inspector", ROOT / "compiler/tests/source_pattern/run.py")
now = lambda: time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ident(path):
    a = p1.file_identity(path)
    return {k: a[k] for k in ("sha256", "bytes")}


def harness():
    paths = [HERE / f for f in ("run.py", "protocol.py", "evidence.py", "prepare.py", "source.py",
                                 "host.inc", "README.md")]
    paths += [P1 / f for f in ("call_return.mdsl", "run.py", "contract.py")]
    paths += [ROOT / "compiler/tests/source_pattern" / f for f in ("run.py", "connected.mdsl", "math_helper.h")]
    return {str(p.relative_to(ROOT)): ident(p) for p in paths}


def inventory(root):
    """Exactly these regular files, with paths relative to this real root."""
    c.require(root.is_dir() and not root.is_symlink(), "not a real capsule directory")
    result = {}
    for path in sorted(root.rglob("*")):
        c.require(not path.is_symlink() and (path.is_file() or path.is_dir()), "unexpected capsule entry")
        if path.is_file():
            result[str(path.relative_to(root))] = ident(path)
    return result


def read(path):
    return base.strict_json(path.read_text())


def write(path, value):
    p1.write_json(path, value)


def ndjson(raw):
    c.require(raw.endswith("\n"), "incomplete NDJSON line")
    return [base.strict_json(line) for line in raw.splitlines()]


class Refused(Exception):
    """An explicit operational limit, not permission to skip a sample."""


def time_left(deadline):
    left = deadline - now()
    if left <= 0:
        raise Refused("deadline")
    return left


def run_command(root, index, argv, deadline, timeout_sec, cpu=None, replay=False):
    """Exactly one command / child / append-only directory. Never retries."""
    d = root / "raw" / f"{index:04d}"
    argv = list(map(str, argv))
    cap = 1 << 19
    # Preparatory compilers also write ELF products; use the larger artifact
    # bound there. All measurement children are capped at 512 KiB per stream.
    fcap = cap if cpu is not None else (16 << 20)
    halt = root/f"halt-{index:02d}.json"
    if not replay:
        t0 = now()
        if t0 >= deadline:
            write(halt, dict(tick=t0,deadline_ns=deadline))
            raise Refused("prelaunch-deadline")
        # Bound the total regular-file output of even an unexpectedly verbose
        # preparation child. Leave room for raw command metadata and catalogs.
        remain = c.RAW - p1.tree_bytes(root/"raw") - (1 << 20)
        fcap = min(fcap, max(1,remain//2))
        d.mkdir()
        def setup():
            if cpu is not None:
                os.sched_setaffinity(0, {cpu})
            hard = resource.getrlimit(resource.RLIMIT_FSIZE)[1]
            resource.setrlimit(resource.RLIMIT_FSIZE, (fcap if hard == -1 else min(fcap, hard), hard))
        with (d/"stdout").open("xb") as out, (d/"stderr").open("xb") as err:
            # A prelaunch tick plus one common deadline, not a new timeout after Popen.
            stop = min(deadline, t0 + timeout_sec*c.NS)
            with subprocess.Popen(argv, cwd=root, env=c.ENV, stdin=subprocess.DEVNULL,
                                  stdout=out, stderr=err, preexec_fn=setup, start_new_session=True) as child:
                pid = child.pid
                try:
                    child.wait(timeout=max(0, stop-now())/c.NS)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                rc = child.returncode
            t1 = now()
        command = dict(index=index, argv=argv, cwd=str(root), environment=c.ENV, affinity=cpu,
                       pid=pid, start_ns=t0, end_ns=t1, deadline_ns=stop, returncode=rc,
                       stdout=ident(d/"stdout"), stderr=ident(d/"stderr"))
        write(d/"command.json", command)
    if replay and halt.exists():
        witness=read(halt)
        c.exact(witness,dict(tick=c.integer(witness["tick"],deadline),deadline_ns=deadline))
        c.require(not d.exists(),"deadline-refused child has raw process")
        raise Refused("prelaunch-deadline")
    rec = read(d/"command.json")
    pid = c.integer(rec["pid"], 1)
    t0 = c.integer(rec["start_ns"], 1)
    t1 = c.integer(rec["end_ns"], t0+1)
    stop = min(deadline, t0+timeout_sec*c.NS)
    c.require(type(rec["returncode"]) is int, "invalid child exit")
    c.exact(rec, dict(index=index, argv=argv, cwd=str(root), environment=c.ENV, affinity=cpu,
                      pid=pid, start_ns=t0, end_ns=t1, deadline_ns=stop,
                      returncode=rec["returncode"], stdout=ident(d/"stdout"), stderr=ident(d/"stderr")))
    c.exact(sorted(x.name for x in d.iterdir()), ["command.json", "stderr", "stdout"])
    return rec, (d/"stdout").read_text(), (d/"stderr").read_text()


def check_window(rec):
    if rec["end_ns"] > rec["deadline_ns"]:
        raise Refused("child-deadline")
    if rec["returncode"] == -signal.SIGXFSZ:
        raise Refused("child-file-budget")


def host():
    """Record the actual observation even when the guard refuses."""
    names = []
    for path in Path("/proc").iterdir():
        if path.name.isdecimal():
            try:
                name = (path/"comm").read_text().strip()
            except (OSError, UnicodeError):
                continue
            if p1.BUILD_NAMES.fullmatch(name):
                names.append(name)
    temps = {}
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")):
        name = (d/"name").read_text().strip() if (d/"name").is_file() else ""
        if name in ("k10temp", "coretemp", "zenpower"):
            for p in sorted(d.glob("temp*_input")):
                temps[str(p)] = int(p.read_text())
    core = Path(f"/sys/devices/system/cpu/cpu{c.CPU}")
    def field(path):
        return path.read_text().strip() if path.is_file() else "unavailable"
    return dict(tick=now(), cpu=c.CPU, affinity=sorted(os.sched_getaffinity(0)),
                load1=os.getloadavg()[0], logical=os.cpu_count(), build_test=sorted(names),
                temperatures=temps, kernel=os.uname().release, machine=os.uname().machine,
                siblings=field(core/"topology/thread_siblings_list"),
                governor=field(core/"cpufreq/scaling_governor"),
                boost=field(Path("/sys/devices/system/cpu/cpufreq/boost")))


def host_ok(h):
    import math
    c.exact(set(h), set(("tick", "cpu", "affinity", "load1", "logical", "build_test", "temperatures",
                         "kernel", "machine", "siblings", "governor", "boost")))
    c.integer(h["tick"], 1); c.exact(h["cpu"], c.CPU); c.integer(h["logical"], 1)
    c.require(type(h["affinity"]) is list and h["affinity"] == sorted(set(h["affinity"])) and
              all(type(i) is int and i >= 0 for i in h["affinity"]), "bad observed affinity")
    c.require(type(h["build_test"]) is list and all(type(s) is str and p1.BUILD_NAMES.fullmatch(s)
              for s in h["build_test"]), "bad observed process inventory")
    c.require(type(h["load1"]) in (int, float) and math.isfinite(h["load1"]) and h["load1"] >= 0,
              "invalid observed load")
    c.require(isinstance(h["temperatures"], dict) and all(type(t) is int for t in h["temperatures"].values()),
              "invalid observed temperatures")
    for k in ("kernel", "machine", "siblings", "governor", "boost"):
        c.require(type(h[k]) is str and h[k], "missing host field")
    return (h["machine"] == "x86_64" and c.CPU in h["affinity"] and not h["build_test"] and
            h["load1"] <= h["logical"]/4 and all(t < 85000 for t in h["temperatures"].values()))
