#!/usr/bin/env python3
"""Source -> executable and private ELF ownership checks for strict ranked GEMV."""
import argparse
import hashlib
import importlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mlir_native"))
b1 = importlib.import_module("run")

N = "__matcore_strict_gemv_normal_f32_v1"
T = "__matcore_strict_gemv_transpose_f32_v1"
G = b1.LEAF
LEAVES = (G, N, T)
HEADER = """#include <matcore/region.h>
namespace md = matcore::mdsl;
using V = md::tensor_view<float,1>;
"""
SIG = """MATCORE_REGION md::Result pipeline(md::Storage A, md::Storage B, V X, V Prefix, V Late, V Y,
    md::Shape m, md::Shape k, md::Shape n, md::Shape sx) noexcept {
"""
FLAGS = ["--region", "pipeline", "--pipeline", "mlir-native", "--candidate", "generated-strict"]


def fixture(mode, directory):
    middle = ("auto b=md::read(B,k,n);\nauto c=md::gemm(a,b,md::Numerics::strict_f32);\n"
              if mode == 2 else "")
    first = ("auto y=md::gemv(" + ("c" if mode == 2 else "a") + ",x,md::Orientation::" +
             ("transpose" if mode == 1 else "normal") + ",md::Numerics::strict_f32);")
    extra = ("md::publish(y,Prefix);\nmd::observe(Prefix);\nauto length=md::extent(y,0);\n"
             "auto late=md::read(Late,length);\n"
             "auto z=md::gemv(c,late,md::Orientation::transpose,md::Numerics::strict_f32);\n"
             if mode == 2 else "")
    source = HEADER + SIG + "auto a=md::read(A,m,k);\n" + middle + "auto x=md::read(X,sx);\n" + first + "\n" + extra
    source += "md::publish(" + ("z" if mode == 2 else "y") + ",Y);\nmd::observe(Y);\nreturn md::complete();\n}\n"
    anchors = source.splitlines()
    late_line = anchors.index("auto late=md::read(Late,length);") + 1 if mode == 2 else 0
    source += f"constexpr int mode={mode}, product_line={anchors.index(first)+1}, late_line={late_line};\n"
    source += (HERE / "gemv_oracle.h").read_text()
    path = directory / f"gemv-{mode}.mdsl"
    path.write_text(source)
    return path


def check_artifacts(exe, mode, sanitized, sdk=None):
    b = Path(str(exe) + ".mdslc-private")
    record = b1.fields(b / "source-pattern.manifest")
    soname = record["candidate_soname"]
    dso = b / soname
    b1.require(record["schema"] == "matcore-source-mlir-native-ranked-math-v1" and
               record["candidate"] == "generated-strict" and record["optimization"] == "none" and
               record["realization"] == "source-ranked-strict-f32" and
               bytes.fromhex(record["region_name_hex"]).decode() == "pipeline" and
               record["manifest_authority"] == "inspection_only_never_imported",
               "wrong ranked source/candidate/authority binding")
    prefix, sep, tail = (b / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")
    parts = (b"matcore-source-mlir-native-ranked-math-binding-v1", (prefix+"\n").encode())
    identity = hashlib.sha256(b"".join(str(len(p)).encode()+b":"+p for p in parts)).hexdigest()
    b1.require(sep and tail.startswith(identity+"\n") and soname == f"libmdslc-pattern-{identity}.so",
               "private DSO identity does not bind the full ranked record")
    for key, fname in {"dso_sha256": soname, "object_sha256":"math.o", "llvm_sha256":"math.ll",
                       "issuer_manifest_sha256":"math.leaves.manifest",
                       "region_control_llvm_sha256":"region.control.ll",
                       "region_structured_sha256":"region.executable.mlir"}.items():
        b1.require(record[key] == b1.sha(b / fname), "stale "+key)
    expected_stages = {stem + suffix for stem in ("gemm.ll","gemv-normal.ll","gemv-transpose.ll")
                       for suffix in ("",".manifest",".semantic.mlir",".structured.mlir",
                                      ".bufferized.mlir",".scheduled.mlir",".transform.mlir")}
    expected_stages.update(("math.ll","math.leaves.manifest","region.control.ll","region.executable.mlir"))
    ids = [m[1] for key in record if (m := re.fullmatch(r"stage_(\d+)_name", key))]
    stages = [record[f"stage_{i}_name"] for i in ids]
    b1.require(set(stages) == expected_stages and len(stages) == len(expected_stages), "incomplete stage binding")
    for i, stage in zip(ids, stages):
        b1.require(b1.sha(b/stage) == record[f"stage_{i}_sha256"], "stage differs: "+stage)
    graph = (b/"region.executable.mlir").read_text()
    control = (b/"region.control.ll").read_text()
    uses = []
    for leaf in LEAVES:
        for ref in re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @"+leaf+r"\s*:", graph):
            checked = "__mdsl_native_checked_apply_v1" if leaf == G else "__mdsl_native_checked_gemv_v1"
            b1.require(len(re.findall(r"(?:func\.)?call @"+checked+r"\("+re.escape(ref)+",", graph)) == 1,
                       "unconsumed or substituted structured function "+ref)
            uses.append(leaf)
    expected = [N] if mode == 0 else [T] if mode == 1 else [G,N,T]
    b1.require(sorted(uses) == sorted(expected), "source-bound applications differ from region")
    b1.require(control.count("call ptr @__mdsl_native_gemv_v1(") == (2 if mode==2 else 1) and
               control.count("call ptr @__mdsl_native_gemm_v1(") == (1 if mode==2 else 0) and
               control.count("br i1 ") == (11 if mode==2 else 5) and
               control.count("call void @__mdsl_native_complete_v1(") == 1,
               "lowered control lost a checked product, branch or completion")
    for leaf, stem in ((N,"gemv-normal.ll"), (T,"gemv-transpose.ll")):
        body=(b/(stem+".structured.mlir")).read_text()
        b1.require("@"+leaf+"(" in body and all(op in body for op in
                   ("linalg.generic","linalg.fill","arith.mulf","arith.addf")), "missing real GEMV "+leaf)
    aggregate=(b/"math.ll").read_text()
    attrs=dict(re.findall(r"^attributes #(\d+) = \{([^}\n]*)\}$",aggregate,re.M))
    b1.require(record["address_sanitizer"] == ("function_attributes_and_object" if sanitized else "off"),
               "ranked record differs from the actual producer sanitizer mode")
    obj=b1.cmd(["nm","--defined-only","--format=posix",b/"math.o"])
    owned=b1.cmd(["nm","--defined-only","--format=posix",dso])
    reports={"__asan_report_load4","__asan_report_store4"}
    imports={line.split()[0] for line in b1.cmd(["nm","-u","--format=posix",b/"math.o"]).splitlines() if line.strip()}
    b1.require(reports <= imports if sanitized else not any(i.startswith("__asan_") for i in imports),
               "aggregate math object does not match producer ASan mode")
    linked=b1.calls(b1.objdump(dso))
    for leaf,stem in zip(LEAVES,("gemm.ll","gemv-normal.ll","gemv-transpose.ll")):
        manifest=b1.fields(b/(stem+".manifest"))
        b1.require(manifest["address_sanitizer"] == ("function_attributes" if sanitized else "off"),
                   "wrong instrumented issuer for "+leaf)
        for name in (leaf,"_mlir_ciface_"+leaf):
            function=re.search(r"^define [^\n@]*@"+re.escape(name)+r"\([^\n]*\)([^{}\n]*)\{",aggregate,re.M)
            b1.require(function and
                       len(re.findall("^"+name+r" T ",obj,re.M)) == 1 and
                       len(re.findall("^"+name+r" t ",owned,re.M)) == 1,"missing strongly issued and locally bound "+name)
            groups=re.findall(r"#(\d+)",function[1])
            b1.require(all(g in attrs for g in groups),"missing LLVM attribute group for "+name)
            flags=" ".join([function[1],*(attrs[g] for g in groups)]).split()
            b1.require(("sanitize_address" in flags) == sanitized,"wrong aggregate LLVM ASan intent: "+name)
            # A wrapper may inline its core. Follow both entries in the final DSO;
            # imports on unrelated adapter code do not qualify a generated leaf.
            reached={s.removesuffix("@plt") for s in b1.reachable(linked,[name])}
            b1.require(reports <= reached if sanitized else not any(s.startswith("__asan_") for s in reached),
                       "wrong reachable f32 ASan access instrumentation for "+name)
    deps = b1.needed(exe)
    b1.require([n for n in deps if n.startswith("libmdslc-pattern-")] == [soname] and b1.STOCK not in deps and
               "(SYMBOLIC)" in b1.cmd(["readelf","-d",dso]) and
               b1.needed(dso).count("libmatcore_runtime.so.0")==1,"fallback or incorrect owning DSO")
    host=b1.calls(b1.objdump(exe))
    roots=[s for s in host if s.startswith("_Z8pipeline") and "." not in s]
    b1.require(len(roots)==1,"missing unique compiled public pipeline")
    public=b1.reachable(host,roots)
    for method,leaves in (("gemv",(N,T)),("gemm",(G,) if mode==2 else ())):
        adapters=[s.removesuffix("@plt") for s in public
                  if "SessionAbiV24"+method+"E" in s and s.endswith("@plt")]
        b1.require(len(adapters)==int(bool(leaves)),"unexpected checked "+method+" path from public source")
        reached=b1.reachable(linked,adapters)
        for leaf in leaves:
            b1.require("_mlir_ciface_"+leaf in reached,"owning "+method+" adapter does not reach "+leaf)
    if sdk:
        loaded=b1.cmd(["ldd",exe])
        for dep, root in ((soname,b),("libmatcore_runtime.so.0",sdk)):
            m=re.search(r"^\s*"+re.escape(dep)+r" => (.+?) \(0x",loaded,re.M)
            b1.require(m and Path(m[1]).resolve(strict=True).is_relative_to(root),"loaded wrong "+dep)


def expected(mode):
    # Modes 0 and 1 also sweep 8- and 11-term order/contraction traps.
    n = 4 if mode == 2 else 8 + 8 + 11
    return f"GEMV mode={mode} cases={n} passed\n"


def run_case(driver, root, mode, sdk=None):
    source=fixture(mode,root)
    exe=root/f"case-{mode}"
    b1.cmd([driver, source,*FLAGS,"-o",exe])
    b1.require(b1.cmd([exe]) == expected(mode),"source oracle did not finish")
    check_artifacts(exe,mode,b1.producer_sanitized(b1.cmd([driver,"--version"])),sdk)
    return source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver",type=Path)
    p.add_argument("--install-build",type=Path)
    p.add_argument("--cmake",default="cmake")
    p.add_argument("--bindir",default="bin")
    args=p.parse_args()
    b1.require(bool(args.driver) != bool(args.install_build),"select build-tree or installed producer")
    root=Path(tempfile.mkdtemp(prefix="mdslc-ranked-gemv-")).resolve()
    print("Retained GEMV source/artifacts:",root,flush=True)
    for key in ("CPATH","CPLUS_INCLUDE_PATH","LIBRARY_PATH","COMPILER_PATH","GCC_EXEC_PREFIX",
                "DESTDIR","CMAKE_INSTALL_PREFIX","CMAKE_INSTALL_MODE","CMAKE_PREFIX_PATH"):
        b1.ENV.pop(key,None)
    if args.install_build:
        stage=root/"stage"
        stage.mkdir()
        result=subprocess.run([args.cmake,"--install",str(args.install_build.resolve(strict=True)),
                               "--prefix","/ranked-sdk"],env={**b1.ENV,"DESTDIR":str(stage)},
                              capture_output=True,text=True,timeout=120)
        b1.require(result.returncode==0,result.stderr)
        sdk=root/"relocated SDK"
        (stage/"ranked-sdk").rename(sdk)
        driver=(sdk/args.bindir/"mdslc-region").resolve(strict=True)
        b1.require(driver.is_relative_to(sdk),"relocated driver escaped staged prefix")
        run_case(driver,root,2,sdk)
        return
    driver=args.driver.resolve(strict=True)
    for mode in (0,1,2):
        source=run_case(driver,root,mode)
    # Exactly two GEMMs would qualify for optimized private shims by the older
    # cardinality rule. Only the ranked-math exclusion rejects this mixed graph.
    two_gemms=root/"two-gemms-with-gemv.mdsl"
    anchor="auto c=md::gemm(a,b,md::Numerics::strict_f32);"
    mixed=source.read_text()
    transpose="md::gemv(c,late,"
    b1.require(mixed.count(anchor)==mixed.count(transpose)==1,"lost mixed-math source anchors")
    two_gemms.write_text(mixed.replace(anchor,anchor+" auto d=md::gemm(a,b,md::Numerics::strict_f32);")
                         .replace(transpose,"md::gemv(d,late,"))
    forged=root/"unsupported.mdsl"
    # Keep the hostile partial specialization valid C++ through the
    # DenseValue constraints on publish/extent. Reject its origin, not
    # a missing rank member during C++ overload resolution.
    forged.write_text(source.read_text().replace(SIG,"namespace matcore::mdsl { template<unsigned R> "
                         "struct tensor_value<float,R> { static constexpr unsigned rank=R; "
                         "tensor_value()=delete; }; }\n"+SIG))
    for index,(src,flags,why) in enumerate([
        (source,["--region","pipeline","--pipeline","hybrid","--candidate","generated-strict"],r"hybrid.*rank-two"),
        (source,[*FLAGS,"--gemm-output-tiles","2,4"],r"(?i)(ranked|gemv|typed|incompatible|cannot combine)"),
        (two_gemms,[*FLAGS,"--native-shims","optimized"],r"expanded native graph requires baseline private shims"),
        (forged,FLAGS,r"closed-region admission rejected: local binding has unsupported type")]):
        out=root/f"refused-{index}"
        b1.cmd([driver,src,*flags,"-o",out],refuse=why)
        b1.require(not out.exists() and not Path(str(out)+".mdslc-private").exists(),"refusal published artifacts")


if __name__ == "__main__":
    main()
