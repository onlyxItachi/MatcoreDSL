"""Fixed checkout-only dependencies. No search path or module name comes from a capsule."""
import hashlib
import importlib
import importlib.abc
import importlib.util
from pathlib import Path
import sys
import subprocess

if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
    raise RuntimeError("use python3 -I -S -B (isolated, no site hooks, no bytecode)")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
P6 = HERE.parent / "source_timing_method"
P1 = HERE.parent / "source_pattern"
FIX = ROOT / "compiler/tests/source_pattern"
PEEL = ROOT / "compiler/tests/source_pattern_peel"

# Frozen standalone P6 modules use bare sibling names. Only these specific
# checkout paths are importable; don't add either benchmark directory to sys.path.
PATHS = {n:P6/(n+".py") for n in ("protocol","source","evidence","prepare")}
PATHS.update({n:HERE/(n+".py") for n in ("p7_plan","p7_prepare","p7_elf")})
class CheckoutHelpers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in PATHS:
            return importlib.util.spec_from_file_location(fullname, PATHS[fullname])
        return None

for name, location in PATHS.items():
    if name in sys.modules and Path(getattr(sys.modules[name],"__file__","") or "").resolve()!=location:
        raise RuntimeError("unexpected pre-existing module: "+name)
sys.meta_path.append(CheckoutHelpers())
def frozen(name):
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != (P6/(name+".py")).resolve():
        raise RuntimeError("wrong checkout helper: " + name)
    return module

c = frozen("protocol")
source = frozen("source")
e = frozen("evidence")
p6prep = frozen("prepare")
peel = e.load("mdslc_p7_frozen_peel_inspector", PEEL/"run.py")


def helper_paths():
    files = [HERE/n for n in ("README.md","run.py","p7_plan.py","p7_support.py",
                             "p7_prepare.py","p7_elf.py","tests.py","adversarial_tests.py")]
    files += [P6/n for n in ("protocol.py","source.py","host.inc","evidence.py","prepare.py")]
    files += [P1/n for n in ("run.py","contract.py","call_return.mdsl")]
    files += [FIX/n for n in ("run.py","connected.mdsl","math_helper.h")]
    return [*files, PEEL/"run.py", PEEL/"end_k.mdsl"]


def historical_paths():
    return [FIX/"run.py", FIX/"connected.mdsl", FIX/"math_helper.h",
            PEEL/"run.py", PEEL/"end_k.mdsl", P1/"call_return.mdsl"]


def git_blobs(paths):
    out = {}
    for path in paths:
        c.require(not path.is_symlink() and path.is_relative_to(ROOT), "unexpected helper provenance")
        data = path.read_bytes()
        out[str(path.relative_to(ROOT))] = hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
    return out


def harness():
    return {str(p.relative_to(ROOT)):e.ident(p) for p in helper_paths()}


def physical(path):
    c.require(path.is_file() and not path.is_symlink() and path.stat().st_nlink==1,
              "not an individually owned regular artifact: "+str(path))
    return e.p1.file_identity(path)


def external_directory(path):
    """The one separately counted local Git safety query, same secret-free environment."""
    path=path.absolute(); parent=path.parent.resolve(strict=True)
    c.require(path.parent==parent and not path.exists() and not path.is_symlink(),"use new canonical external path")
    c.require(not any((a/".git").exists() or (a/".git").is_symlink() for a in (parent,*parent.parents)),
              "refuse output in Git worktree")
    result=subprocess.run(["/usr/bin/git","-C",str(parent),"rev-parse","--is-inside-work-tree"],
                          env=c.ENV,stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=5)
    c.require(result.returncode==128 and "not a git repository" in result.stderr,"external directory safety query")
    path.mkdir(mode=0o700)
    return path
