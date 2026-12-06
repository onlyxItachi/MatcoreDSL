#!/usr/bin/env python3
"""Actual source/private-pair execution; no imported IR or diagnostic authority."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile

sys.dont_write_bytecode = True
import run as native

LEAF = "__matcore_strict_fused_gemm_f32_v1"
WRAPPER = "_mlir_ciface_" + LEAF
CHECKED = "__mdsl_native_checked_fused_pair_v1"
ADAPTER = "SessionAbiV219gemmStrictFusedPairE"


def check_pair(exe, stock_llvm=None, stock_object=None):
    bundle = Path(str(exe) + ".mdslc-private")
    record = native.fields(bundle / "source-pattern.manifest")
    native.require(record["schema"] == "matcore-source-mlir-native-fused-pair-v1" and
                   record["compiler_pipeline"] == "mlir-native-v1" and
                   record["optimization"] == "strict-fused-pair" and
                   record["realization"] == "strict-fused-pair-row-panel-4" and
                   record["pattern_parameters"] == "none;serial-row-panel-4", "wrong source pair issuance")
    raw = (bundle / "source-pattern.manifest").read_text()
    prefix, marker, _ = raw.partition("\nbinding_sha256=")
    pieces = (b"matcore-source-mlir-native-fused-pair-binding-v1", (prefix + "\n").encode())
    binding = hashlib.sha256(b"".join(str(len(p)).encode() + b":" + p for p in pieces)).hexdigest()
    soname = "libmdslc-pattern-" + binding + ".so"
    native.require(marker and record["binding_sha256"] == binding and record["candidate_soname"] == soname,
                   "pair request is not bound to the actual private owner")
    files = {"region_structured_sha256": "region.executable.mlir", "region_control_llvm_sha256": "region.control.ll",
             "semantic_sha256": "gemm.ll.semantic.mlir", "structured_sha256": "gemm.ll.structured.mlir",
             "transform_sha256": "gemm.ll.transform.mlir", "scheduled_sha256": "gemm.ll.scheduled.mlir",
             "bufferized_sha256": "gemm.ll.bufferized.mlir", "llvm_sha256": "gemm.ll",
             "issuer_manifest_sha256": "gemm.ll.manifest", "object_sha256": "gemm.o", "dso_sha256": soname}
    for key, name in files.items():
        native.require(native.sha(bundle / name) == record[key], "changed pair artifact " + key)
    graph = (bundle / "region.executable.mlir").read_text()
    structured = (bundle / "gemm.ll.structured.mlir").read_text()
    body = re.search(r"  (func.func @" + LEAF + r"\(.*?\n  \})", structured, re.S)
    native.require(body and body[1] in graph and graph.count("linalg.matmul") == 2 and
                   graph.count("linalg.fill") == 2 and graph.count("tensor.empty") == 1,
                   "actual paired tensor SSA is not the transported structured function")
    ref = re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @" + LEAF + r"\s*:", graph)
    use = re.findall(r"(?:func\.)?call @" + CHECKED + r"\((%[\w.$-]+),", graph)
    native.require(len(ref) == len(use) == 1 and ref == use, "pair body is not the actual checked operand")
    control = (bundle / "region.control.ll").read_text()
    native.require(control.count("call ptr @__mdsl_native_fused_pair_v1(") == 1 and
                   "call ptr @__mdsl_native_gemm_v1(" not in control and
                   control.count("br i1 ") == 8 and control.count("call void @__mdsl_native_complete_v1(") == 1,
                   "wrong compound guard/control realization")
    transform = (bundle / "gemm.ll.transform.mlir").read_text()
    native.require("transform.structured.fuse_into_containing_op" in transform and
                   "transform.structured.tile_using_for" in transform, "upstream fusion recipe missing")
    native.require("transform.structured.generalize" in transform and
                   "iterator_interchange = [0, 2, 1]" in transform and
                   (bundle / "gemm.ll.bufferized.mlir").read_text().count("linalg.generic") == 2,
                   "missing both postbuffer row-contiguous contractions")
    math = (bundle / "gemm.ll").read_text()
    native.require(not re.search(r"\b(?:fast|reassoc|contract|llvm\.fma)\b", math), "relaxed pair arithmetic")
    issuer = native.fields(bundle / "gemm.ll.manifest")
    native.require(issuer.get("inner_schedule_recipe") == "both_postbuffer_generalize_mkn_v1",
                   "wrong inner pair schedule recipe")
    programs = re.findall(r"\nmodule attributes \{transform\.with_named_sequence\} \{.*?\n\}\n", transform, re.S)
    native.require(len(programs) == 2 and transform == "module {\n" + "".join(programs) + "}\n" and
                   "fuse_into_containing_op" in programs[0] and "iterator_interchange = [0, 2, 1]" in programs[1] and
                   [hashlib.sha256(program.encode()).hexdigest() for program in programs] ==
                   [issuer.get("outer_tensor_transform_sha256"), issuer.get("postbuffer_inner_transform_sha256")] and
                   # Both profiles of the preserved 8af58bd producer emitted
                   # this exact before-inner, five-memref row-panel payload.
                   issuer.get("pre_inner_bufferized_sha256") ==
                   "a85e48760d6e68e5c0403d3130afa5b4770f8a6c74b3d74cf6c9a851014e2f43",
                   "two applied Transform programs are not independently bound in order")
    leaf = re.search(r"^define void @" + LEAF + r"\(([^)]*)\)", math, re.M)
    native.require(issuer.get("llvm_private_data_recipe") == "aligned_E22_workspace29_noalias_v1" and
                   leaf and [arg for arg in leaf[1].split(", ") if "noalias" in arg] ==
                   ["ptr noalias %22", "ptr noalias %29"] and math.count("noalias") == 2,
                   "private disjointness fact not confined to issued E and workspace data")
    if stock_llvm:
        native.require((bundle / "gemm.ll").read_bytes() == stock_llvm.read_bytes(), "pair LLVM differs from stock")
    def text(path):
        _, sep, code = native.cmd(["objdump", "-dr", "-j", ".text", path]).partition("Disassembly of section .text:")
        native.require(sep and code.strip(), "empty pair machine code")
        return code
    code = text(bundle / "gemm.o")
    native.require(re.search(r"\bmulss\b", code) and re.search(r"\baddss\b", code) and
                   not re.search(r"\bv?f(?:madd|msub|nmadd|nmsub)\w*\b", code), "wrong pair baseline instructions")
    if stock_object:
        native.require(code == text(stock_object), "actual pair object text/relocations differ from qualified recipe")
    dso = bundle / soname
    needed = native.needed(exe)
    native.require(needed.count(soname) == 1 and native.STOCK not in needed and
                   not any(n.startswith("libmdslc-pattern-") and n != soname for n in needed), "wrong pair dependency")
    definitions = native.cmd(["nm", "--defined-only", "--format=posix", dso])
    for symbol in (LEAF, WRAPPER):
        native.require(len(re.findall("^" + re.escape(symbol) + r" t ", definitions, re.M)) == 1,
                       "source pair is not uniquely local in its owning DSO")
    host = native.calls(native.objdump(exe))
    entries = [name for name in host if name.startswith("_Z21strict_fused_pipeline") and "." not in name]
    native.require(len(entries) == 1, "missing original public pair entry")
    reachable = native.reachable(host, entries)
    adapters = [name for name in reachable if ADAPTER in name and name.endswith("@plt")]
    native.require(len(adapters) == 1 and not any("SessionAbiV24gemmE" in name for name in reachable),
                   "actual source does not exclusively reach checked paired execution")
    native.require(WRAPPER in native.reachable(native.calls(native.objdump(dso)),
                   [adapters[0].removesuffix("@plt")]), "actual pair adapter does not reach its issued mathematical wrapper")
    return record


def run_cases(driver, source, scratch, stock_llvm=None, stock_object=None):
    records, baseline = {}, None
    for label, pipeline, opt, shims in (
            ("hybrid-none","hybrid","none",[]),
            ("hybrid-pair","hybrid","strict-fused-pair",[]),
            ("native-none","mlir-native","none",[]),
            ("native-pair","mlir-native","strict-fused-pair",[]),
            ("native-pair-shims","mlir-native","strict-fused-pair",["--native-shims","optimized"])):
        exe = scratch / label
        native.cmd([driver, source, "--region", "strict_fused_pipeline", "--pipeline", pipeline,
                    "--candidate", "generated-strict", "--optimization", opt, *shims, "-o", exe])
        answer = native.cmd([exe])
        native.check_output("strict", 0, answer)
        if baseline is None:
            baseline = answer
        native.require(answer == baseline, "independently passing pair source oracles differ")
        if pipeline == "mlir-native" and opt == "strict-fused-pair":
            records[label] = check_pair(exe, stock_llvm, stock_object)
    native.require(records["native-pair"] == records["native-pair-shims"], "pair shim profile changed math/control/DSO")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--stock-llvm", type=Path)
    p.add_argument("--stock-object", type=Path)
    args = p.parse_args()
    root = Path(tempfile.mkdtemp(prefix="mdslc-native-pair-"))
    source = Path(__file__).resolve().parent.parent / "closed_driver/strict_fused_pair.mdsl"
    print("Native source pair evidence (retained):", root, flush=True)
    records = run_cases(args.driver.resolve(strict=True), source, root, args.stock_llvm, args.stock_object)
    (root / "evidence.json").write_text(json.dumps(records, indent=2) + "\n")
    print("Verified source-owned tensor pair through actual compound checked execution")


if __name__ == "__main__":
    main()
