#!/usr/bin/env python3
"""Source-to-ELF scalar SSA with actual ordered strict arithmetic, not a proxy or rank-zero tensor."""
import argparse
from collections import Counter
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
PRE = "#include <matcore/region.h>\nnamespace m=matcore::mdsl;\nusing V=m::tensor_view<float,1>; using S=m::tensor_view<float,0>;\n"
DOT = """MATCORE_REGION m::Result pipeline(V X,float a,V Y,S Out,float b,m::Shape n,m::Shape p) noexcept {
  auto x=m::read(X,n);
  auto y=m::read(Y,p);
  auto d=m::dot(x,y,m::Numerics::strict_f32);
  auto t=m::mul(d,a,m::Numerics::strict_f32);
  auto v=m::add(t,b,m::Numerics::strict_f32);
  m::publish(v,Out);
  m::observe(Out);
  return m::complete();
}
"""
MIXED = """MATCORE_REGION m::Result pipeline(m::Storage M,V X,V T,float a,S First,V Late,float b,S Last,
                                   m::Shape rows,m::Shape k,m::Shape n) noexcept {
  auto matrix=m::read(M,rows,k);
  auto x=m::read(X,k);
  auto y=m::gemv(matrix,x,m::Orientation::normal,m::Numerics::strict_f32);
  auto t=m::read(T,rows);
  auto d=m::dot(y,t,m::Numerics::strict_f32);
  auto s=m::mul(d,a,m::Numerics::strict_f32);
  auto v=m::add(s,b,m::Numerics::strict_f32);
  m::publish(v,First);
  m::observe(First);
  auto late=m::read(Late,n);
  auto next=m::dot(late,t,m::Numerics::strict_f32);
  m::publish(next,Last);
  m::observe(Last);
  return m::complete();
}
"""
SPEC = {
    "pure": (("mul", "add", "mul"), "pure", ("m::publish",)),
    "dot": (("dot", "mul", "add"), "dots", ("m::dot",)),
    "mixed": (("gemv", "dot", "mul", "add", "dot"), "mixed", ("m::read(Late", "auto next=m::dot")),
}
SYMBOL = {name: "__matcore_strict_" + tail + "_f32_v1" for name, tail in (
    ("dot", "dot"), ("mul", "scalar_mul"), ("add", "scalar_add"), ("gemv", "gemv_normal"))}
BRIDGE = {"dot": "dot", "mul": "scalar_mul", "add": "scalar_add", "gemv": "gemv"}
FLAGS = ["--region", "pipeline", "--pipeline", "mlir-native", "--candidate", "generated-strict"]


def fixture(root, mode):
    source = (HERE / "scalar_only.mdsl").read_text() if mode == "pure" else PRE + (DOT if mode == "dot" else MIXED)
    _, consumer, anchors = SPEC[mode]
    lines = [next(i for i, text in enumerate(source.splitlines(), 1) if token in text) for token in anchors]
    source += (HERE / "strict_oracle.h").read_text() + (HERE / "scalar_oracle.h").read_text()
    source += ("\nint main(){need(std::fesetenv(FE_DFL_ENV)==0,\"oracle RNE\"); " + consumer + "(pipeline," +
               ",".join(map(str, lines)) + "); std::puts(\"scalar oracle passed\");}\n")
    path = root / (mode + ".mdsl")
    path.write_text(source)
    return path


VECTOR_OPS = ("add_vv", "add_vs", "mul_vv", "mul_vs", "sum")
DENSE_OPS = ("matrix_add_vv", "matrix_mul_vs", "rank3_add_vs", "rank3_mul_vv", "rank3_mul_vs")
MATRIX_OPS = ("matrix_add_vs", "matrix_mul_vv", "matrix_sum")


def artifacts(exe, mode, sanitized, sdk=None, *, vector_operations=None, frontiers=None, rank3=False, matrix=False,
              dense=False, scalar_reads=0):
    matrix = matrix or dense  # The dense closure has all rank 1–3 signatures.
    vector = vector_operations is not None
    rank3 = rank3 or matrix  # Matrix kit includes the rank-three companions; source references need not.
    family = "dense" if dense else "matrix" if matrix else "rank3" if rank3 else "vector" if vector else "scalar"
    symbol = dict(SYMBOL)
    bridge = dict(BRIDGE)
    if vector:
        symbol.update({op: "__matcore_strict_vector_" + op + "_f32_v1" for op in VECTOR_OPS})
        symbol["gemm"] = b1.LEAF
        bridge.update({op: "vector_" + op for op in VECTOR_OPS})
        bridge["gemm"] = "gemm"
    if rank3:
        for op in ("rank3_add", "rank3_sum"):
            symbol[op] = "__matcore_strict_" + op + "_f32_v1"
            bridge[op] = op
    matrix_ops = MATRIX_OPS + DENSE_OPS if dense else MATRIX_OPS
    if matrix:
        for op in matrix_ops:
            symbol[op] = "__matcore_strict_" + op + "_f32_v1"
            bridge[op] = op
    bundle = Path(str(exe) + ".mdslc-private")
    record = b1.fields(bundle / "source-pattern.manifest")
    text = (bundle / "source-pattern.manifest").read_text()
    prefix, sep, tail = text.partition("\nbinding_sha256=")
    binding = (f"matcore-source-mlir-native-{family}-math-binding-v1".encode(), (prefix + "\n").encode())
    identity = hashlib.sha256(b"".join(str(len(p)).encode() + b":" + p for p in binding)).hexdigest()
    soname = record["candidate_soname"]
    check = b1.require
    check(sep and tail.startswith(identity + "\n") and soname == "libmdslc-pattern-" + identity + ".so" and
          record["schema"] == f"matcore-source-mlir-native-{family}-math-v1" and
          record["realization"] == f"source-{family}-strict-f32" and record["optimization"] == "none" and
          record["manifest_authority"] == "inspection_only_never_imported", "wrong scalar artifact identity")
    stems = ("gemm.ll", "gemv-normal.ll", "gemv-transpose.ll", "dot.ll", "scalar-mul.ll", "scalar-add.ll")
    if vector:
        stems += tuple("vector-" + op.replace("_", "-") + ".ll" for op in VECTOR_OPS)
    if rank3:
        stems += ("rank3-add.ll", "rank3-sum.ll")
    if matrix:
        stems += tuple(op.replace("_", "-") + ".ll" for op in matrix_ops)
    required = {stem + ext for stem in stems for ext in ("", ".manifest", ".semantic.mlir", ".structured.mlir",
                                                         ".bufferized.mlir", ".scheduled.mlir", ".transform.mlir")}
    required.update(("math.ll", "math.leaves.manifest", "region.control.ll", "region.executable.mlir"))
    check(int(record["stage_count"]) == len(required), "missing scalar stage count")
    for i in range(len(required)):
        name = record[f"stage_{i}_name"]
        check(name in required and record[f"stage_{i}_sha256"] == b1.sha(bundle / name), "unbound stage " + name)
        required.remove(name)
    for key, name in (("llvm_sha256", "math.ll"), ("object_sha256", "math.o"),
                      ("issuer_manifest_sha256", "math.leaves.manifest"), ("dso_sha256", soname)):
        check(record[key] == b1.sha(bundle / name), "stale " + key)
    graph = (bundle / "region.executable.mlir").read_text()
    control = (bundle / "region.control.ll").read_text()
    returns_scalar = {"dot", "mul", "add", "sum", "rank3_sum", "matrix_sum"}
    reads = 3 if mode == "snapshot" else scalar_reads
    expected = Counter(("add",) if mode == "snapshot" else vector_operations if vector else SPEC[mode][0])
    for op, leaf in symbol.items():
        refs = re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @" + leaf + r"\s*:", graph)
        check(len(refs) == expected[op], "wrong number of issued mathematical references: " + op)
        checked = "__mdsl_native_checked_" + ("apply" if op == "gemm" else bridge[op]) + "_v1"
        for ref in refs:
            check(bool(re.search(r"(?:func\.)?call @" + checked + r"\(" + re.escape(ref) + ",", graph)),
                  "checked operation is not using its mathematical definition")
        check(control.count("call " + ("i32" if op in returns_scalar else "ptr") + " @__mdsl_native_" +
                            bridge[op] + "_v1(") == expected[op], "lowered invocation mismatch: " + op)
    check(control.count("call i32 @__mdsl_native_read_scalar_v1(") == reads and
          control.count("call void @__mdsl_native_complete_v1(") == 1 and
          control.count("br i1 ") == (frontiers if vector else {"pure":5, "dot":7, "mixed":13, "snapshot":10}[mode]) and
          len(re.findall(r"\bload float,", control)) == reads + sum(expected[op] for op in returns_scalar),
          "lost ordered scalar status, guarded f32 issue, or completion")
    for stem, token in (("dot", "linalg.dot"), ("scalar-mul", "arith.mulf"), ("scalar-add", "arith.addf")):
        check(token in (bundle / (stem + ".ll.structured.mlir")).read_text(), "missing scalar math " + token)
        manifest = b1.fields(bundle / (stem + ".ll.manifest"))
        dot = stem == "dot"
        check(manifest["bufferization"] == ("one_shot_fixed_scalar_stack" if dot else "identity_scalar_ssa") and
              manifest["private_f32_stack_scratch"] == ("1" if dot else "0") and
              manifest["heap_allocations"] == "0", "incorrect scalar storage requirements: " + stem)
    dot_buffer = (bundle / "dot.ll.bufferized.mlir").read_text()
    check(all(x in dot_buffer for x in ("memref.alloca", "linalg.fill", "linalg.dot", "memref.load")),
          "lost DOT private stack initialization, accumulation or return")
    group = [b1.LEAF, SYMBOL["gemv"], "__matcore_strict_gemv_transpose_f32_v1", SYMBOL["dot"]]
    if vector:
        group.extend(symbol[op] for op in VECTOR_OPS)
    if rank3:
        group.extend((symbol["rank3_add"], symbol["rank3_sum"]))
    if matrix:
        group.extend(symbol[op] for op in matrix_ops)
    definitions = [*group, *("_mlir_ciface_" + leaf for leaf in group), SYMBOL["mul"], SYMBOL["add"]]
    obj = b1.cmd(["nm", "--defined-only", "--format=posix", bundle / "math.o"])
    dso = b1.cmd(["nm", "--defined-only", "--format=posix", bundle / soname])
    check(record["address_sanitizer"] == ("function_attributes_and_object" if sanitized else "off"),
          "source scalar manifest disagrees with producer ASan mode")
    for stem in stems:
        attrs = b1.fields(bundle / (stem + ".manifest"))
        check(attrs["address_sanitizer"] == ("function_attributes" if sanitized else "off"),
              "wrong per-leaf ASan issuer for " + stem)
    aggregate = (bundle / "math.ll").read_text()
    groups = dict(re.findall(r"^attributes #(\d+) = \{([^}\n]*)\}$", aggregate, re.M))
    imports = {line.split()[0] for line in b1.cmd(["nm", "-u", "--format=posix", bundle / "math.o"]).splitlines() if line.strip()}
    reports = {"__asan_report_load4", "__asan_report_store4"}
    check(reports <= imports if sanitized else not any(i.startswith("__asan_") for i in imports),
          "source math object disagrees with producer ASan mode")
    sized_stores = {symbol[op] for op in VECTOR_OPS if op != "sum"} if vector else set()
    if rank3:
        sized_stores.add(symbol["rank3_add"])
    if matrix:
        sized_stores.update(symbol[op] for op in matrix_ops if op != "matrix_sum")
    check(("__asan_report_store_n" in imports) == (sanitized and bool(sized_stores)),
          "unexpected sized ASan store imports for " + family)
    linked = b1.calls(b1.objdump(bundle / soname))
    for name in definitions:
        check(len(re.findall("^" + name + " T ", obj, re.M)) == 1 and
              len(re.findall("^" + name + " t ", dso, re.M)) == 1, "wrong leaf ownership: " + name)
        fn = re.search(r"^define [^\n@]*@" + re.escape(name) + r"\([^\n]*\)([^{}\n]*)\{", aggregate, re.M)
        check(fn, "missing aggregate LLVM definition for " + name)
        group_ids = re.findall(r"#(\d+)", fn[1])
        check(all(index in groups for index in group_ids), "unknown function attribute group for " + name)
        flags = " ".join([fn[1], *(groups[index] for index in group_ids)]).split()
        check(("sanitize_address" in flags) == sanitized, "wrong actual LLVM ASan intent for " + name)
        reached = {s.removesuffix("@plt") for s in b1.reachable(linked, [name])}
        if not sanitized:
            check(not any(s.startswith("__asan_") for s in reached), "unexpected reachable ASan report: " + name)
        elif name.removeprefix("_mlir_ciface_") in (SYMBOL["dot"], symbol.get("sum"), symbol.get("rank3_sum"),
                                                     symbol.get("matrix_sum")):
            # DOT returns f32 and has no external output buffer. Its fixed f32
            # scratch may promote into a register before object instrumentation.
            check("__asan_report_load4" in reached, "DOT's real vector reads lack ASan checks: " + name)
        elif name not in (SYMBOL["mul"], SYMBOL["add"]):
            check(reports <= reached, "tensor leaf lacks its own reachable read/write instrumentation: " + name)
            if name.removeprefix("_mlir_ciface_") in sized_stores:
                check("__asan_report_store_n" in reached, "missing packed store ASan check: " + name)
        # Scalar add/mul have no input/output memory accesses to instrument.
    check([n for n in b1.needed(exe) if n.startswith("libmdslc-pattern-")] == [soname] and
          b1.STOCK not in b1.needed(exe), "stock fallback or wrong owning DSO")
    if sdk:
        loaded = b1.cmd(["ldd", exe])
        for dep, owner in ((soname, bundle), ("libmatcore_runtime.so.0", sdk)):
            found = re.search(r"^\s*" + re.escape(dep) + r" => (.+?) \(0x", loaded, re.M)
            check(found and Path(found[1]).resolve(strict=True).is_relative_to(owner),
                  "relocated executable did not load its own " + dep)
    host = b1.calls(b1.objdump(exe))
    roots = [name for name in host if name.startswith("_Z8pipeline") and "." not in name]
    check(len(roots) == 1, "missing unique compiled source entry")
    public = b1.reachable(host, roots)
    check(any("SessionAbiV210readScalarE" in name and name.endswith("@plt") for name in public) == bool(reads),
          "actual scalar read adapter does not match the source")
    methods = {"dot": "dot", "mul": "scalarMul", "add": "scalarAdd", "gemv": "gemv"}
    if vector:
        methods.update({"gemm": "gemm", "sum": "sum", "add_vv": "elementwiseAdd", "add_vs": "elementwiseAdd",
                        "mul_vv": "elementwiseMul", "mul_vs": "elementwiseMul"})
    if rank3:
        methods.update({"rank3_add": "addRank3", "rank3_sum": "sumRank3"})
    if matrix:
        methods.update({"matrix_add_vs": "matrixAdd", "matrix_mul_vv": "matrixMul", "matrix_sum": "matrixSum"})
    if dense:
        methods.update({"matrix_add_vv": "matrixAdd", "matrix_mul_vs": "matrixMul", "rank3_add_vs": "addRank3",
                        "rank3_mul_vv": "mulRank3", "rank3_mul_vs": "mulRank3"})
    for op, method in methods.items():
        adapters = [s.removesuffix("@plt") for s in public if s.endswith("@plt") and
                    "SessionAbiV2" + str(len(method)) + method + "E" in s]
        same_method = [key for key, val in methods.items() if val == method]
        check(len(adapters) == sum(bool(expected[key]) for key in same_method), "wrong reachable overloads: " + method)
        target = ("" if op in ("mul", "add") else "_mlir_ciface_") + symbol[op]
        check((target in b1.reachable(linked, adapters)) == bool(expected[op]),
              "checked adapter/source disagreement for actual leaf " + op)



def producer(label):
    parser = argparse.ArgumentParser()
    producer = parser.add_mutually_exclusive_group(required=True)
    producer.add_argument("--driver", type=Path)
    producer.add_argument("--install-build", type=Path)
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--bindir", default="bin")
    args = parser.parse_args()
    root = Path(tempfile.mkdtemp(prefix="mdslc-" + label + "-")).resolve()
    print("Retained " + label + " source/artifacts:", root, flush=True)
    for key in ("CPATH", "CPLUS_INCLUDE_PATH", "LIBRARY_PATH", "COMPILER_PATH", "GCC_EXEC_PREFIX",
                "DESTDIR", "CMAKE_INSTALL_PREFIX", "CMAKE_INSTALL_MODE", "CMAKE_PREFIX_PATH"):
        b1.ENV.pop(key, None)
    sdk = None
    if args.install_build:
        stage = root / "stage"
        stage.mkdir()
        install = subprocess.run([args.cmake, "--install", str(args.install_build.resolve(strict=True)),
                                  "--prefix", "/scalar-sdk"], env={**b1.ENV, "DESTDIR": str(stage)},
                                 capture_output=True, text=True, timeout=120)
        b1.require(install.returncode == 0, install.stderr)
        sdk = root / "relocated scalar SDK"
        (stage / "scalar-sdk").rename(sdk)
        driver = (sdk / args.bindir / "mdslc-region").resolve(strict=True)
        b1.require(driver.is_relative_to(sdk), "relocated driver escaped the installed prefix")
    else:
        driver = args.driver.resolve(strict=True)
    return driver, root, sdk


def main():
    driver, root, sdk = producer("scalar-expression")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    for mode in (("mixed",) if sdk else SPEC):
        source = fixture(root, mode)
        exe = root / mode
        b1.cmd([driver, source, *FLAGS, "-o", exe])
        b1.require(b1.cmd([exe]) == "scalar oracle passed\n", "independent scalar oracle did not finish")
        artifacts(exe, mode, sanitized, sdk)
    if sdk:
        print("relocated scalar executable: GEMV, two DOTs, checked scalar arithmetic and rank-zero effects")
        return
    source = root / "pure.mdsl"
    b1.cmd([driver, source, "--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict",
            "-o", root / "hybrid"], refuse="hybrid.*scalar")
    print("scalar executable bundles: 3; strict and failure-prefix cases: 15")


if __name__ == "__main__":
    main()
