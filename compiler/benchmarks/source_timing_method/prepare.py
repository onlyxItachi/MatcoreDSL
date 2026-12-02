"""Two source instances, untimed preparation, exact raw replay. Never collect here."""
import re
import hashlib
from pathlib import Path
from types import SimpleNamespace

import evidence as e
import protocol as c
import source

OLD_TREE = "769aa13271479540f852201631d0604ead603c05"
LEAVES = ("__matcore_strict_gemm_f32_v1", "_mlir_ciface___matcore_strict_gemm_f32_v1")
# Reviewed x64 21.1.8 3x5 artifact: K comes from A's dimension 1 (%75);
# %99 starts at zero and advances by 1 until %75; A[i,%99],B[%99,j]
# feed the separate multiply/add/store. Both final local functions also
# inline that recurrence. These pins identify arithmetic, never latency.
LLVM = "74917868812d7759e441d419bec9b17085ce5ac0ffd70cb4e5ee33cc91f36c68"
OBJ = "a96ba49a478b7b26be49544bd04b6b43109f66953519eaa492ddf19c99c697dd"
ASM = ["4b9d3aa17edb0223aa2abb063750290aa0f241cfca8a63eb456952c3f8676c33",
       "bd0338954fa4e158630188508ac4fe86b7a3cac2bac7fb11a801996007c47fae"]
WITNESSES = [-20,-106,306,338,301,14,85,-148,303,11,79,-157]


def binding(path):
    raw = path.read_bytes()
    chunks = raw.split(b"\nbinding_sha256=")
    c.exact(len(chunks), 2)
    prefix = chunks[0] + b"\n"
    fields = (b"matcore-source-output-pattern-binding-v1", prefix)
    calculated = e.sha(b"".join(str(len(s)).encode()+b":"+s for s in fields))
    c.exact(chunks[1].splitlines()[0].decode(), calculated)
    return calculated


def assembly(raw):
    matches = re.findall(r"(?m)^[0-9a-f]+ <([^>]+)>:$", raw)
    c.exact(matches, list(LEAVES))
    blocks = re.split(r"(?m)^[0-9a-f]+ <[^>]+>:$", raw)[1:]
    body = []
    for block in blocks:
        ops = [re.sub(r"0x[0-9a-f]+ (?=<)", "", line.split(":", 1)[1].strip())
               for line in block.splitlines() if re.match(r"^\s*[0-9a-f]+:", line)]
        body.append(e.sha("\n".join(ops).encode()))
    c.exact(body, ASM)
    return body


def producer_record(receipt, prefix):
    p = e.read(receipt)
    for k,v in dict(schema="mdslc.p6.producer.v1", source_commit=c.PRODUCER, compiler_tree=OLD_TREE,
                    source_clean=True, relocated_prefix=str(prefix)).items():
        c.exact(p[k], v)
    c.require(Path(p["source_dir"]).is_dir() and Path(p["build_dir"]).is_dir(), "producer roots missing")
    cache=Path(p["build_dir"])/"CMakeCache.txt"
    fields={}
    for line in cache.read_text().splitlines():
        if re.match(r"^[A-Za-z_0-9]+:[A-Z_]+=",line):
            left,val=line.split("=",1); fields[left.split(":")[0]]=val
    c.exact(fields.get("CMAKE_HOME_DIRECTORY"),str(Path(p["source_dir"])/"compiler"))
    c.exact(fields.get("CMAKE_BUILD_TYPE"),"Release")
    for key in ("CMAKE_CXX_COMPILER","MDSLC_CLANGXX_EXECUTABLE"):
        c.exact(Path(fields[key]).resolve(),Path("/usr/bin/clang++-21").resolve())
    c.require(type(p["logs"]) is dict and p["logs"], "no producer evidence logs")
    for path, identity in p["logs"].items():
        c.require(Path(path).is_absolute(), "producer log path")
        c.exact(e.ident(path), identity)
    inv = e.p1.inventory(prefix)
    c.exact(e.base.digest(inv), p["inventory_sha256"])
    return p


def derive(root, prefix, receipt, start, deadline, replay=False, checked_until=None):
    """One algorithm for issuance, and independent byte/structure joins on offline replay."""
    count, previous = 0, start
    wall_limit = deadline if checked_until is None else checked_until
    tools = {name:str(Path(path).resolve(strict=True)) for name,path in {
        "git":"/usr/bin/git", "nm":"/usr/bin/nm", "readelf":"/usr/bin/readelf", "ldd":"/usr/bin/ldd",
        "objdump":"/usr/bin/llvm-objdump-21", "cxx":"/usr/bin/clang++-21",
        "linker":"/usr/bin/x86_64-linux-gnu-ld.bfd"}.items()}
    driver = prefix/"bin/mdslc-region"
    c.require(driver.is_file() and not (prefix/"CMakeCache.txt").exists() and
              driver.resolve().is_relative_to(prefix), "not a relocated installed SDK")
    pins = {str(path):e.ident(path) for path in (driver, receipt, *tools.values())}
    def command(argv, expected=0, cpu=None):
        nonlocal count, previous
        e.time_left(wall_limit)
        c.require(count < 48, "preparation process cap")
        executable = tools.get(str(argv[0]), argv[0])
        rec,stdout,stderr = e.run_command(root,count,[executable,*argv[1:]],deadline,60,cpu,replay)
        count += 1
        c.require(previous <= rec["start_ns"] < rec["end_ns"] <= deadline, "prep chronology/deadline")
        previous = rec["end_ns"]
        e.check_window(rec); c.exact(rec["returncode"], expected); c.exact(stderr, "")
        return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=rec["returncode"])
    p = producer_record(receipt, prefix)
    tool_modules={}
    for tool in (driver,tools["cxx"],tools["linker"],tools["objdump"],tools["git"],tools["nm"],tools["readelf"]):
        deps=e.p1.loaded_paths(command(["ldd",tool]).stdout)
        tool_modules[str(tool)]=deps
        for dep in deps:
            if dep not in pins:
                pins[dep]=e.ident(dep)
    harness = e.harness()
    commit = command(["git","-C",e.ROOT,"rev-parse","HEAD"]).stdout.strip()
    c.require(re.fullmatch("[0-9a-f]{40}",commit), "missing harness commit")
    object_rows = command(["git","-C",e.ROOT,"ls-tree","-r",commit,"--",*harness]).stdout.splitlines()
    git_blobs = {}
    for row in object_rows:
        meta,path = row.split("\t")
        mode,kind,obj = meta.split()
        c.require(kind == "blob" and mode in ("100644","100755"),"unexpected harness Git entry")
        git_blobs[path] = obj
    expected = {}
    for name in harness:
        raw = (e.ROOT/name).read_bytes()
        expected[name] = hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
    c.exact(git_blobs, expected)
    c.exact(command(["git","-C",p["source_dir"],"rev-parse","HEAD","HEAD:compiler"]).stdout.splitlines(),
            [c.PRODUCER, OLD_TREE])
    c.exact(command(["git","-C",p["source_dir"],"status","--porcelain=v1"]).stdout, "")
    c.exact(command([driver,"--version"]).stdout,
            "MDSLC experimental regions: native Linux x86-64, Clang/MLIR 21.1.8, uninstrumented; API/ABI not frozen\n")
    inputs = root/"inputs"
    files = {inputs/"call_return.mdsl":source.render()}
    for name in ("connected.mdsl","math_helper.h"):
        files[inputs/name] = (e.ROOT/"compiler/tests/source_pattern"/name).read_bytes()
    for path,data in files.items():
        if not replay:
            with path.open("xb") as f:
                f.write(data)
        c.exact(path.read_bytes(),data)
    result = {}
    for name,src,region in (("timed","call_return.mdsl","p1_pipeline"),
                            ("control","connected.mdsl","source_pattern_pipeline")):
        binary = root/"bin"/name
        args = [driver,inputs/src,"--region",region,"--candidate","generated-strict","--optimization","none",
                "-o",binary,"--gemm-output-tiles","3,5"]
        c.exact(command(args).stdout, "")
        info, bundle_files = e.inspector.validate_bundle(binary,(3,5),region,"none",False,command)
        bundle = Path(str(binary)+".mdslc-private")
        c.exact(info["binding_sha256"],binding(bundle/"source-pattern.manifest"))
        wanted_files=set(e.inspector.HASH_FILES.values())|{"source-pattern.manifest",info["candidate_soname"]}
        c.exact(set(bundle_files),wanted_files)
        c.exact({p.name for p in bundle.iterdir()},wanted_files|{"tool-tmp"})
        c.require((bundle/"tool-tmp").is_dir() and not list((bundle/"tool-tmp").iterdir()),"unexpected private scratch")
        c.exact(info["llvm_sha256"],LLVM); c.exact(info["object_sha256"],OBJ)
        c.exact(info["clang_sha256"],pins[tools["cxx"]]["sha256"])
        c.exact(info["linker_sha256"],pins[tools["linker"]]["sha256"])
        private=prefix/"lib/mdslc/experimental-regions"
        for field, path in (("public_header",prefix/"include/matcore/region.h"),
                            ("storage_header",prefix/"include/matcore/detail/region_storage.h"),
                            ("private_header",private/"include/closed_host_v1.h"),
                            ("relink_kit",private/"libmatcore_closed_candidates_source_pattern_v1.a"),
                            ("exports",private/"private_runtime_v2.exports"),
                            ("stock_candidates",private/"libmatcore_closed_candidates_isolated_v1.so")):
            c.exact(info[field+"_sha256"],e.ident(path)["sha256"])
        c.exact(info["provider_sha256"],"none"); c.exact(info["accelerator_count"],"0")
        dso = bundle/info["candidate_soname"]
        deps = sorted({str(binary),*e.p1.loaded_paths(command(["ldd",binary]).stdout)})
        c.require(str(dso) in deps, "actual requested DSO dependency missing")
        runtime = [d for d in deps if Path(d).name.startswith("libmatcore_runtime.so")]
        c.require(len(runtime)==1 and Path(runtime[0]).is_relative_to(prefix) and
                  e.ident(runtime[0])["sha256"]==info["canonical_runtime_sha256"], "canonical runtime join")
        for path in deps:
            pins[path] = e.ident(path)
        asm = command([tools["objdump"],"-d","--no-show-raw-insn","--disassemble-symbols="+",".join(LEAVES),dso]).stdout
        assembly(asm)
        if name == "timed":
            symbols = command(["nm","--defined-only","--format=posix",binary]).stdout.splitlines()
            def local(needle):
                found = [line.split()[0] for line in symbols if len(line.split())>2 and
                         line.split()[1]=="t" and needle in line.split()[0] and ".cold" not in line.split()[0]]
                c.exact(len(found),1)
                return found[0]
            ag, wall, call = (local(x) for x in ("p6_aggregate","wall_now","4Data4call"))
            hostasm = command([tools["objdump"],"-d","--no-show-raw-insn","--disassemble-symbols="+ag,binary]).stdout
            calls = re.findall(r"\bcallq?\s+(?:0x)?[0-9a-f]+ <([^>]+)>",hostasm)
            relevant = [s for s in calls if s in (wall,call)]
            c.exact(relevant,[wall,call,wall])
            answer = e.base.strict_json(command([binary,"--preflight"],cpu=c.CPU).stdout)
            c.exact(answer,dict(event="preflight",checks=442,witnesses=WITNESSES,modules=answer["modules"],
                                result_size=c.integer(answer["result_size"],1,1024)))
            e.p1.modules_match({"loaded_modules":answer["modules"]},deps)
        else:
            answer = e.inspector.semantic_summary(command([binary],cpu=c.CPU).stdout,False)
        result[name] = dict(binary=str(binary), modules=deps, manifest=info, private_files=bundle_files,
                            checks=answer, recurrence_asm=ASM)
    e.p1.join_issued(result["timed"]["manifest"],result["control"]["manifest"])
    c.exact({p.name for p in (root/"raw").iterdir()},{f"{i:04d}" for i in range(count)})
    c.exact({p.name for p in (root/"inputs").iterdir()},{p.name for p in files})
    c.exact({p.name for p in (root/"bin").iterdir()},{"timed","control","timed.mdslc-private","control.mdslc-private"})
    c.exact({p.name for p in root.iterdir()},{"raw","inputs","bin"}|
            ({"prepared.json","prepared-seal.json"} if replay else set()))
    c.exact(p["inventory_sha256"],e.base.digest(e.p1.inventory(prefix)))
    for path,pin in pins.items():
        e.time_left(wall_limit); c.exact(e.ident(path),pin)
    return dict(instances=result, pins=pins, producer=e.ident(receipt), harness=harness, harness_commit=commit,
                tool_modules=tool_modules, plan_sha256=e.base.digest(c.plan()), process_count=count,
                last_process_end=previous)


def budget(root):
    raw = e.p1.tree_bytes(root/"raw")
    gen = sum(e.p1.tree_bytes(root/n) for n in ("bin","inputs"))
    c.require(raw <= c.RAW and gen <= c.ARTIFACT,"preparation byte cap exceeded")
    return dict(raw=raw,generated=gen)


def prep(args):
    start = e.now(); deadline = start+c.PREP_SEC*c.NS
    root = e.p1.new_external_directory(args.output)
    for n in ("bin","inputs","raw"):
        (root/n).mkdir()
    prefix = args.prefix.resolve(strict=True); receipt = args.producer_receipt.resolve(strict=True)
    data = derive(root,prefix,receipt,start,deadline)
    content = e.inventory(root)
    rec = dict(schema="p6.prepared.v1",root=str(root),prefix=str(prefix),receipt=str(receipt),
               start_ns=start,budget=budget(root),data=data,files=content)
    e.write(root/"prepared.json",rec)
    finish = e.now()
    e.write(root/"prepared-seal.json",dict(ended_ns=finish,prepared=e.ident(root/"prepared.json")))
    c.require(finish<=deadline,"preparation exceeded deadline; no timing allowed")
    return rec


def audit_prepared(root, audit_deadline):
    root = Path(root).resolve(strict=True)
    p = e.read(root/"prepared.json"); seal = e.read(root/"prepared-seal.json")
    start = c.integer(p["start_ns"],1); deadline = start+c.PREP_SEC*c.NS
    c.exact(seal,dict(ended_ns=c.integer(seal["ended_ns"],start,deadline),prepared=e.ident(root/"prepared.json")))
    files = e.inventory(root)
    for k in ("prepared.json","prepared-seal.json"):
        del files[k]
    c.exact(files,p["files"])
    data = derive(root,Path(p["prefix"]),Path(p["receipt"]),start,deadline,True,audit_deadline)
    c.require(data["last_process_end"] <= seal["ended_ns"],"incomplete prep time envelope")
    c.exact(p,dict(schema="p6.prepared.v1",root=str(root),prefix=p["prefix"],receipt=p["receipt"],
                   start_ns=start,budget=budget(root),data=data,files=files))
    e.time_left(audit_deadline)
    return p
