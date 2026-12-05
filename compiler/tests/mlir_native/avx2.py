#!/usr/bin/env python3
"""Source→public entry→guarded Session + exact AVX2 object; no stock substitution."""
import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
import run as native

LEAF = "__matcore_strict_gemm_f32_avx2_v1"
WRAPPER = "_mlir_ciface_" + LEAF


def product(exe, region, sanitized, stock_ir=None, stock_obj=None):
    bundle = Path(str(exe) + ".mdslc-private")
    record = native.fields(bundle / "source-pattern.manifest")
    native.require(record["schema"] == "matcore-source-mlir-native-strict-avx2-v1" and
                   record["compiler_pipeline"] == "mlir-native-v1" and record["candidate"] == "generated-strict-avx2" and
                   record["optimization"] == "none" and record["realization"] == "strict-avx2-row-contiguous-mkn" and
                   record["pattern_parameters"] == "none;row-contiguous-mkn", "wrong native AVX2 identity")
    raw = (bundle / "source-pattern.manifest").read_text()
    prefix, present, _ = raw.partition("\nbinding_sha256=")
    fields = [b"matcore-source-mlir-native-strict-avx2-binding-v1", (prefix+"\n").encode()]
    binding = hashlib.sha256(b"".join(str(len(x)).encode()+b":"+x for x in fields)).hexdigest()
    so = "libmdslc-pattern-" + binding + ".so"
    native.require(present and record["binding_sha256"] == binding and so == record["candidate_soname"],
                   "source/leaf record has the wrong instance identity")
    for key, name in {"region_structured_sha256": "region.executable.mlir", "region_control_llvm_sha256": "region.control.ll",
                      "issuer_manifest_sha256": "gemm.ll.manifest", "structured_sha256": "gemm.ll.structured.mlir",
                      "transform_sha256": "gemm.ll.transform.mlir", "scheduled_sha256": "gemm.ll.scheduled.mlir",
                      "llvm_sha256": "gemm.ll", "object_sha256": "gemm.o", "dso_sha256": so}.items():
        native.require(native.sha(bundle / name) == record[key], "AVX2 artifact mismatch: "+name)
    if stock_ir:
        native.require(native.sha(stock_ir) == record["llvm_sha256"] and native.sha(stock_obj) == record["object_sha256"],
                       "actual source AVX2 LLVM/object is not byte-identical to target-qualified stock")
    manifest = native.fields(bundle / "gemm.ll.manifest")
    native.require(manifest["isa"] == "avx2" and manifest["schedule"] == "row-contiguous-mkn" and
                   manifest["target_features"] == "+avx,+avx2,-fma,-f16c,-avx512f" and
                   manifest["prefer_vector_width"] == "256" and manifest["arithmetic_fma_permission"] == "none" and
                   manifest["leaf_symbol"] == LEAF and manifest["address_sanitizer"] == (
                   "function_attributes" if sanitized else "off"), "incorrect strict target recipe")
    graph = (bundle / "region.executable.mlir").read_text()
    body = re.search(r"  (func.func @"+native.LEAF+r"\(.*?\n  \})", (bundle/"gemm.ll.structured.mlir").read_text(), re.S)
    refs = re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @"+native.LEAF+r"\s*:", graph)
    sites = re.findall(r"(?:func\.)?call @"+native.CHECKED+r"\((%[\w.$-]+),", graph)
    native.require(body and body[1] in graph and graph.count("linalg.matmul")==1 and len(refs)==2 and
                   refs==sites and len(set(refs))==2, "two sites did not consume their verified actual structured body")
    control = (bundle / "region.control.ll").read_text()
    native.require(control.count("call ptr @__mdsl_native_gemm_v1(")==2 and "target-features" not in control and
                   "fmul " not in control, "ISA arithmetic crossed out of the owning leaf")
    math = (bundle / "gemm.ll").read_text()
    native.require(re.search(r"\bfmul float\b", math) and re.search(r"\bfadd float\b", math) and
                   not re.search(r"\b(?:fast|reassoc|contract|llvm\.fma)\b", math), "wrong scalar K arithmetic")
    attrs = dict(re.findall(r"^attributes #(\d+) = \{([^}\n]+)\}", math, re.M))
    for symbol in (LEAF,WRAPPER):
        definition=re.search(r"^define void @"+symbol+r"\([^\n]+\) #(\d+) \{", math, re.M)
        native.require(definition and definition[1] in attrs,"missing strict AVX2 function attributes")
        attr=attrs[definition[1]]
        native.require('"target-features"="+avx,+avx2,-fma,-f16c,-avx512f"' in attr and
                       '"prefer-vector-width"="256"' in attr and '"target-cpu"="x86-64"' in attr and
                       ("sanitize_address" in attr)==sanitized,"wrong ISA/ASan attributes on actual function")
    code = native.objdump(bundle / "gemm.o")
    native.require(not re.search(r"\bv(?:fma|fnma|fms|fnms|cvtph)|%zmm", code), "unexpected feature or contraction")
    if not sanitized:
        native.require(all(re.search(op, code) for op in (r"\bvmulps[^\n]*%ymm",r"\bvaddps[^\n]*%ymm",
            r"\bvbroadcastss\s+%xmm\d+,%ymm",r"\bvmulss\b",r"\bvaddss\b")), "normal leaf lost strict 256-bit AVX2 and tail")
    imports = native.cmd(["nm","-u",bundle/"gemm.o"])
    native.require(("__asan_report_load_n" in imports)==sanitized,
                   "actual leaf vector-access instrumentation differs from the producer")
    needed = native.needed(exe)
    native.require(needed.count(so)==1 and native.STOCK not in needed and
                   not any(x.startswith("libmdslc-pattern-") and x!=so for x in needed), "wrong library owner")
    dso = bundle / so
    native.require("(SYMBOLIC)" in native.cmd(["readelf","-d",dso]) and "libmatcore_runtime.so.0" in native.needed(dso),
                   "lost canonical Runtime ownership or local binding")
    symbols = native.cmd(["nm","--defined-only","--format=posix",dso])
    native.require(all(len(re.findall("^"+re.escape(s)+" t ",symbols,re.M))==1 for s in (LEAF,WRAPPER)), "nonlocal AVX2 leaf")
    host = native.calls(native.objdump(exe))
    entries = [s for s in host if s.startswith("_Z"+str(len(region))+region) and "." not in s]
    native.require(len(entries)==1, "lost public region")
    imports = [s for s in native.reachable(host,entries) if "SessionAbiV24gemmE" in s and s.endswith("@plt")]
    native.require(len(imports)==1 and WRAPPER in native.reachable(native.calls(native.objdump(dso)),
                   [imports[0].removesuffix("@plt")]), "no path to the private AVX2 wrapper")
    # This generic switch also contains other leaves; actual implementation
    # selection is tested by the companion emitted-shell report probe.
    return record


def supported(probe):
    hardware=subprocess.run([probe],capture_output=True,text=True,timeout=120,env=native.ENV)
    native.sanitizer_clean(hardware.stderr)
    native.require(hardware.returncode==0 or (hardware.returncode==77 and hardware.stdout.startswith("SKIP strict ISA") and
                   not hardware.stderr), "stock forced-ISA capability/execution probe failed: "+hardware.stderr)
    return hardware.returncode==0


def main():
    p=argparse.ArgumentParser()
    for arg in ("driver","stock-llvm","stock-object","probe"):
        p.add_argument("--"+arg, type=Path, required=True)
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    scratch=Path(tempfile.mkdtemp(prefix="mdslc-native-avx2-"))
    print("Native AVX2 evidence:",scratch,flush=True)
    driver=args.driver.resolve(strict=True)
    sanitized=native.producer_sanitized(native.cmd([driver,"--version"]))
    available=supported(args.probe)
    policy=["--candidate","generated-strict-avx2","--optimization","none"]
    wide=root/"avx2_wide.mdsl"
    for flags, why in ((["--optimization","publication-read-forwarding"],"optimization none"),
                       (["--optimization","strict-fused-pair"],"optimization none"),
                       (["--gemm-output-tiles","5,3"],"requires explicit --candidate generated-strict"),
                       (["--gemm-output-tiles-peel-n","5,3"],"requires explicit --candidate generated-strict"),
                       (["--native-shims","optimized"],"requires baseline shims"), (["-c"],"unavailable with -c")):
        refused=scratch/"refused"
        native.cmd([driver,wide,"--region","avx2_pipeline","--pipeline","mlir-native",*policy[:2],*flags,"-o",refused],refuse=why)
        native.require(not refused.exists() and not Path(str(refused)+".mdslc-private").exists(),"refusal published artifacts")
    for other in ("generated-strict-avx","generated-strict-avx512f","generated-reassociate"):
        refused=scratch/"wrong-isa"
        native.cmd([driver,wide,"--region","avx2_pipeline","--pipeline","mlir-native","--candidate",other,
                    "-o",refused],refuse="requires explicit --candidate generated-strict")
        native.require(not refused.exists() and not Path(str(refused)+".mdslc-private").exists(),"other ISA was accepted")
    for i,(source,region,argv) in enumerate(((wide,"avx2_pipeline",["available" if available else "unavailable"]),
                                         (root.parent/"closed_driver/strict_fused_pair.mdsl","strict_fused_pipeline",[]))):
        outputs=[]
        for pipeline in ("hybrid","mlir-native"):
            exe=scratch/(pipeline+str(i))
            native.cmd([driver,source,"--region",region,"--pipeline",pipeline,*policy,"-o",exe])
            if pipeline=="mlir-native":
                product(exe,region,sanitized,args.stock_llvm,args.stock_object)
            else:
                native.require(native.STOCK in native.needed(exe),"hybrid lost its stock DSO")
            if i==0 or available:
                outputs.append(native.cmd([exe,*argv]))
        if outputs:
            native.require(outputs[0]==outputs[1] and ("AVX2 source " in outputs[0] if i==0
                           else "0 failures" in outputs[0]),"mismatched hybrid/native source oracle")
    if not available:
        print("SKIP physical AVX2; source unavailability and artifacts verified")
        return 77
    print("Verified native forced AVX2 source, target-bound artifacts, and strict oracles")
    return 0


if __name__=="__main__":
    sys.exit(main())
