"""One fixed seven-output graph. Preparation executes; offline derivation reads only."""
from pathlib import Path
import re
from types import SimpleNamespace

import p7_plan as plan
import p7_elf as elf
from p7_support import c,e,p6prep,peel,source,physical,ROOT,FIX,PEEL,harness,helper_paths,historical_paths,git_blobs,external_directory

RECEIPT = "f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387"
INVENTORY = "310765004f113ca850025d05a9618733b4e6528b2df81b210f4d84ffb0022ee3"
HISTORIC = "23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813"
TOOL_FILES = dict(git="/usr/bin/git",nm="/usr/bin/nm",readelf="/usr/bin/readelf",ldd="/usr/bin/ldd",
                  objdump="/usr/bin/llvm-objdump-21",cxx="/usr/bin/clang++-21",linker="/usr/bin/x86_64-linux-gnu-ld.bfd")
TOOL_DEPS = ("driver","cxx","linker","objdump","git","nm","readelf")


def graph():
    labels=["ldd:"+n for n in TOOL_DEPS]+["harness-head","harness-blobs","producer-id","producer-fixtures","version"]
    for role in plan.PRODUCTS:
        labels += [role+":"+s for s in ("issue","bin-needed","dso-needed","dso-local","dso-export","bin-ldd","leaf-asm")]
        if role in plan.ROLES:
            labels += [role+":host-local",role+":host-asm"]
        labels += [role+":correctness"]
    c.exact(len(labels),plan.PREP_COMMANDS)
    return labels


def tree_rows(stdout, expected):
    actual={}
    for row in stdout.splitlines():
        meta,path=row.split("\t"); mode,kind,obj=meta.split()
        c.require(path not in actual and mode in ("100644","100755") and kind=="blob","bad Git inventory")
        actual[path]=obj
    c.exact(actual,expected)


def named(dirpath, names):
    c.require(dirpath.is_dir() and not dirpath.is_symlink(),"not a real capsule directory")
    c.exact({p.name for p in dirpath.iterdir()},set(names))


def distinct(paths):
    items={str(p):physical(p) for p in paths}
    c.exact(len({(r["device"],r["inode"]) for r in items.values()}),len(paths))
    return items


def retained_producer(receipt,prefix):
    c.exact(e.ident(receipt)["sha256"],RECEIPT)
    record=p6prep.producer_record(receipt,prefix)
    c.exact(record["inventory_sha256"],INVENTORY)
    history=receipt.parent/"prepared-v1"/"prepared.json"
    c.exact(e.ident(history)["sha256"],HISTORIC)
    old=e.read(history); c.exact((old["prefix"],old["receipt"]),(str(prefix),str(receipt)))
    c.exact(old["data"]["producer"],e.ident(receipt))
    # Prior observed clean repository at the canonical build, not a claim that
    # mutable main must remain at that historical revision forever.
    for i,args,output in ((9,["rev-parse","HEAD","HEAD:compiler"],plan.PRODUCER+"\n"+p6prep.OLD_TREE+"\n"),
                           (10,["status","--porcelain=v1"],"")):
        d=history.parent/"raw"/f"{i:04d}"
        for name in ("command.json","stdout","stderr"):
            c.exact(e.ident(d/name),old["files"][str((d/name).relative_to(history.parent))])
        meta=e.read(d/"command.json")
        c.exact(meta["argv"],["/usr/bin/git","-C",record["source_dir"],*args])
        c.exact((meta["returncode"],(d/"stdout").read_text(),(d/"stderr").read_text()),(0,output,""))
    return record, old


def fixtures(root,replay):
    inputs=root/"inputs"
    files={inputs/r/"call_return.mdsl":source.render() for r in ("r1","r2")}
    for dest,src in (("source_pattern/connected.mdsl",FIX/"connected.mdsl"),
                     ("source_pattern/math_helper.h",FIX/"math_helper.h"),
                     ("source_pattern_peel/end_k.mdsl",PEEL/"end_k.mdsl")):
        files[inputs/dest]=src.read_bytes()
    for path,data in files.items():
        if not replay:
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as f:
                f.write(data)
        c.exact(path.read_bytes(),data)
    named(inputs,{p.parent.name for p in files})
    for parent in {p.parent for p in files}:
        named(parent,[p.name for p in files if p.parent==parent])
    c.exact(e.sha(files[inputs/"r1"/"call_return.mdsl"]),plan.SOURCE_SHA)
    distinct(list(files))
    return list(files)


def publication(root,role):
    binary=root/"bin"/("u"+str(plan.PRODUCTS.index(role)))
    if role in plan.ROLES:
        src,entry="r"+role[1]+"/call_return.mdsl","p1_pipeline"
    elif role in ("OC","QC"):
        src,entry="source_pattern/connected.mdsl","source_pattern_pipeline"
    else:
        c.exact(role,"QE")
        src,entry="source_pattern_peel/end_k.mdsl","source_peel_end_k"
    return binary,root/"inputs"/src,entry


def sdk_join(info,prefix,pins,tools):
    private=prefix/"lib/mdslc/experimental-regions"
    paths={"public_header":prefix/"include/matcore/region.h",
           "storage_header":prefix/"include/matcore/detail/region_storage.h",
           "private_header":private/"include/closed_host_v1.h",
           "relink_kit":private/"libmatcore_closed_candidates_source_pattern_v1.a",
           "exports":private/"private_runtime_v2.exports",
           "stock_candidates":private/"libmatcore_closed_candidates_isolated_v1.so"}
    for k,path in paths.items():
        c.exact(info[k+"_sha256"],e.ident(path)["sha256"])
    for key,tool in (("clang","cxx"),("linker","linker")):
        c.exact(info[key+"_sha256"],pins[tools[tool]]["sha256"])
    c.exact((info["provider_sha256"],info["accelerator_count"],info["toolchain"]),("none","0","21.1.8"))


def verify_instance_joins(instances):
    c.exact(set(instances),set(plan.PRODUCTS))
    for role,row in instances.items():
        info=row["manifest"]
        c.exact((info["llvm_sha256"],info["object_sha256"]),elf.STAGES[role[0]])
        e.p1.join_issued(info,instances[role[0]+"C"]["manifest"])
        for k in ("semantic_sha256","structured_sha256","bufferized_sha256"):
            c.exact(info[k],instances["O1"]["manifest"][k])
    for a,b in (("O1","Q1"),("O2","Q2"),("OC","QC")):
        c.exact(instances[a]["manifest"]["source_context_sha256"],instances[b]["manifest"]["source_context_sha256"])


def derive(root,prefix,receipt,start,deadline,replay=False,audit_limit=None):
    limit=audit_limit if replay else deadline
    todo=graph(); count=0; previous=start; pids=set()
    driver=prefix/"bin/mdslc-region"
    c.require(driver.is_file() and driver.resolve().is_relative_to(prefix) and not (prefix/"CMakeCache.txt").exists(),
              "not a relocated installed SDK")
    tools={k:str(Path(v).resolve(strict=True)) for k,v in TOOL_FILES.items()}; tools["driver"]=str(driver)
    def command(label,argv,cpu=None):
        nonlocal count,previous
        e.time_left(limit); c.exact(todo[count],label)
        argv=[tools.get(str(argv[0]),str(argv[0])),*argv[1:]]
        rec,out,err=e.run_command(root,count,argv,deadline,60,cpu,replay)
        c.require(previous<=rec["start_ns"]<rec["end_ns"]<=deadline and rec["pid"] not in pids,"bad prep chronology/PID")
        count+=1; previous=rec["end_ns"]; pids.add(rec["pid"])
        e.check_window(rec); c.exact((rec["returncode"],err),(0,""))
        budget(root)
        return out
    prod,old=retained_producer(receipt,prefix)
    pins={str(path):e.ident(path) for path in (receipt,*tools.values())}; tool_modules={}
    for name in TOOL_DEPS:
        deps=e.p1.loaded_paths(command("ldd:"+name,["ldd",tools[name]]))
        c.exact(deps,old["data"]["tool_modules"][tools[name]])
        tool_modules[tools[name]]=deps
        for dep in deps:
            if dep not in pins:
                pins[dep]=e.ident(dep)
    for path,pin in pins.items():
        c.exact(pin,old["data"]["pins"][path])
    h=harness()
    commit=command("harness-head",["git","-C",ROOT,"rev-parse","HEAD"]).strip()
    c.require(re.fullmatch("[0-9a-f]{40}",commit),"invalid harness commit")
    tree_rows(command("harness-blobs",["git","-C",ROOT,"ls-tree","-r",commit,"--",*h]),
              git_blobs(helper_paths()))
    c.exact(command("producer-id",["git","-C",prod["source_dir"],"rev-parse",plan.PRODUCER+"^{commit}",
                                   plan.PRODUCER+":compiler"]).splitlines(),[plan.PRODUCER,p6prep.OLD_TREE])
    hist=git_blobs(historical_paths())
    tree_rows(command("producer-fixtures",["git","-C",prod["source_dir"],"ls-tree","-r",plan.PRODUCER,"--",*hist]),hist)
    c.exact(command("version",[driver,"--version"]),
            "MDSLC experimental regions: native Linux x86-64, Clang/MLIR 21.1.8, uninstrumented; API/ABI not frozen\n")
    owned=fixtures(root,replay)
    instances={}; bin_names=set()
    for role in plan.PRODUCTS:
        binary,src,region=publication(root,role); kind=role[0]
        def call(label,argv,cpu=None):
            return command(role+":"+label,argv,cpu)
        flag="--gemm-output-tiles" if kind=="O" else "--gemm-output-tiles-peel-n"
        c.exact(call("issue",[driver,src,"--region",region,"--candidate","generated-strict","--optimization","none",
                              "-o",binary,flag,"5,3"]),"")
        labels=iter(("bin-needed","dso-needed","dso-local","dso-export"))
        def invoke(argv):
            return SimpleNamespace(stdout=call(next(labels),argv),stderr="",returncode=0)
        inspector=e.inspector if kind=="O" else peel
        info,private=inspector.validate_bundle(binary,(5,3),region,"none",False,invoke)
        c.exact(list(labels),[])
        bundle=Path(str(binary)+".mdslc-private"); manifest=bundle/"source-pattern.manifest"
        if kind=="O":
            c.exact(info["binding_sha256"],p6prep.binding(manifest))
        dso=bundle/info["candidate_soname"]; obj=bundle/"gemm.o"
        required=set(e.inspector.HASH_FILES.values())|{"source-pattern.manifest",dso.name}
        c.exact(set(private),required); named(bundle,required|{"tool-tmp"}); named(bundle/"tool-tmp",[])
        bin_names.update([binary.name,bundle.name]); owned.extend([binary,*(bundle/n for n in sorted(required))])
        c.exact((info["llvm_sha256"],info["object_sha256"]),elf.STAGES[kind])
        sdk_join(info,prefix,pins,tools)
        deps=sorted({str(binary),*e.p1.loaded_paths(call("bin-ldd",["ldd",binary]))})
        c.exact([d for d in deps if "libmdslc-pattern-" in Path(d).name],[str(dso)])
        runtime=[d for d in deps if Path(d).name.startswith("libmatcore_runtime.so")]
        c.require(len(runtime)==1 and Path(runtime[0]).is_relative_to(prefix),"wrong canonical Runtime")
        c.exact(e.ident(runtime[0])["sha256"],info["canonical_runtime_sha256"])
        for dep in deps:
            pins[dep]=e.ident(dep)
            if dep not in (str(binary),str(dso)):
                c.exact(pins[dep],old["data"]["pins"][dep])
        assembly=call("leaf-asm",["objdump","-d","--no-show-raw-insn","--disassemble-symbols="+",".join(elf.LEAVES),dso])
        leaf=elf.dso_join(kind,obj,dso,assembly)
        host=None
        if role in plan.ROLES:
            nm=call("host-local",["nm","--defined-only","--format=posix",binary])
            asm=call("host-asm",["objdump","-d","--disassemble-symbols="+",".join(elf.HOST_OPS),binary])
            host=elf.host_join(binary,nm,asm)
            checks=e.base.strict_json(call("correctness",[binary,"--preflight"],c.CPU))
            c.exact(checks,dict(event="preflight",checks=442,witnesses=p6prep.WITNESSES,
                                modules=checks["modules"],result_size=80))
            e.p1.modules_match({"loaded_modules":checks["modules"]},deps)
        elif role=="QE":
            checks=peel.end_k_summary(call("correctness",[binary,"5","3"],c.CPU)); c.exact(checks["checks"],196420)
        else:
            checks=e.inspector.semantic_summary(call("correctness",[binary],c.CPU),False); c.exact(checks["checks"],111292)
        instances[role]=dict(binary=str(binary),source=str(src),dso=str(dso),object=str(obj),modules=deps,
                             manifest=info,private_files=private,checks=checks,leaf=leaf,host=host)
    verify_instance_joins(instances)
    ownership=distinct(owned)
    named(root/"raw",[f"{i:04d}" for i in range(plan.PREP_COMMANDS)]); named(root/"bin",bin_names)
    named(root,{"bin","raw","inputs"}|({"prepared.json","prepared-seal.json"} if replay else set()))
    c.exact(count,plan.PREP_COMMANDS)
    c.exact(e.base.digest(e.p1.inventory(prefix)),INVENTORY)
    for path,pin in pins.items():
        e.time_left(limit); c.exact(e.ident(path),pin)
    return dict(instances=instances,ownership=ownership,pins=pins,producer=e.ident(receipt),
                historical_prepared_sha256=HISTORIC,historical_fixtures=hist,harness=h,harness_commit=commit,
                tool_modules=tool_modules,plan_sha256=e.base.digest(plan.plan()),command_graph=todo,
                process_count=count,last_process_end=previous)


def budget(root):
    raw=e.p1.tree_bytes(root/"raw")
    generated=sum(e.p1.tree_bytes(root/n) for n in ("bin","inputs"))
    # Count catalogs/closing records against the raw allowance too. SDK,
    # existing producer/build logs and transient whole-process RSS are separate.
    c.require(e.p1.tree_bytes(root)-generated<=plan.RAW_CAP and generated<=plan.ARTIFACT_CAP,"preparation byte cap")
    return dict(raw=raw,generated=generated)


def prep(args):
    start=e.now(); deadline=start+plan.PREP_SECONDS*c.NS
    root=external_directory(args.output)
    for n in ("bin","raw","inputs"):
        (root/n).mkdir()
    prefix=args.prefix.resolve(strict=True); receipt=args.producer_receipt.resolve(strict=True)
    data=derive(root,prefix,receipt,start,deadline)
    rec=dict(schema="p7.prepared.v1",root=str(root),prefix=str(prefix),receipt=str(receipt),start_ns=start,
             budget=budget(root),data=data,files=e.inventory(root))
    e.write(root/"prepared.json",rec); identity=e.ident(root/"prepared.json")
    e.write(root/"prepared-seal.json",dict(ended_ns=e.now(),prepared=identity))
    budget(root); e.time_left(deadline)
    return rec


def audit_prepared(root,audit_limit):
    root=Path(root).resolve(strict=True)
    p=e.read(root/"prepared.json"); seal=e.read(root/"prepared-seal.json")
    start=c.integer(p["start_ns"],1); deadline=start+plan.PREP_SECONDS*c.NS
    c.exact(seal,dict(ended_ns=c.integer(seal["ended_ns"],start+1,deadline),prepared=e.ident(root/"prepared.json")))
    files=e.inventory(root)
    for name in ("prepared.json","prepared-seal.json"):
        del files[name]
    c.exact(files,p["files"])
    data=derive(root,Path(p["prefix"]),Path(p["receipt"]),start,deadline,True,audit_limit)
    c.require(data["last_process_end"]<=seal["ended_ns"],"preparation closed before last native child")
    c.exact(p,dict(schema="p7.prepared.v1",root=str(root),prefix=p["prefix"],receipt=p["receipt"],start_ns=start,
                   budget=budget(root),data=data,files=files))
    e.time_left(audit_limit)
    return p
