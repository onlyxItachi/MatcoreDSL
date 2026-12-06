#!/usr/bin/env python3
"""Compile-only replay of one retained, normal strict-pair artifact. Never link or run it."""
import hashlib
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


HEAD = "c1f1fcd2d89fe70229d8913d040072a6421eb96b"
BUFFER = "94f127d11d430ceeced0b6af416711ad91d28d519c29022fedb022358ea043c2"
LLVM = "ae8271384a05fb268e0872acf6571b6882e99a021fffe3bed80526c243fb5cf8"
OBJECT = "66c9c31a58e7536240ab8abd1f4f1bd775e9d0a3bf47a76841f52de4c4bc2144"
LEAF = "__matcore_strict_fused_gemm_f32_v1"
SCHEDULE = """module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op {transform.readonly}) {
    %both = transform.structured.match ops{["linalg.generic"]} in %root : (!transform.any_op) -> !transform.any_op
    %tiles, %cols = transform.structured.tile_using_for %both tile_sizes [0, 0, 3] : (!transform.any_op) -> (!transform.any_op, !transform.op<"scf.for">)
    %full, %tail = transform.loop.peel %cols : (!transform.op<"scf.for">) -> (!transform.op<"scf.for">, !transform.op<"scf.for">)
    transform.yield
  }
}
"""
# MatcoreCpuFusedGemmCandidate.cpp: lowerPairStages. Only the experimental
# schedule gets canonicalization after peeling; do not simplify the control.
PIPE = ("builtin.module(func.func(convert-linalg-to-loops),expand-strided-metadata,"
        "lower-affine,convert-scf-to-cf,convert-arith-to-llvm,finalize-memref-to-llvm,"
        "convert-func-to-llvm,convert-cf-to-llvm,reconcile-unrealized-casts)")


def require(ok, why):
    if not ok:
        raise SystemExit(why)


def once(text, old, new):
    require(text.count(old) == 1, "expected one occurrence: " + old)
    return text.replace(old, new)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    require(len(sys.argv) == 2, "usage: replay.py /path/to/build-pair-mkn-integration")
    build = Path(sys.argv[1]).resolve(strict=True)
    cache = dict(re.findall(r"^(\w+):\w+=(.*)$", (build/"CMakeCache.txt").read_text(), re.M))
    source = Path(cache["CMAKE_HOME_DIRECTORY"])
    ref = build/"lib/regions/strict-fused-pair-normal.ll"
    buffered = Path(str(ref)+".bufferized.mlir")
    require((sha(buffered), sha(ref), sha(ref.with_suffix(".o"))) == (BUFFER, LLVM, OBJECT),
            "not the retained bufferized pair, LLVM and normal control object")
    opt, tr = (Path(cache["MLIR_DIR"]).parents[2]/"bin"/n for n in ("mlir-opt", "mlir-translate"))
    llvm = Path(cache["LLVM_DIR"]).parents[2]/"bin"
    clang = Path(cache["CMAKE_CXX_COMPILER"])
    out = Path(tempfile.mkdtemp(prefix="mdslc-pair-column-peel-", dir="/var/tmp"))
    print("Inspection only:", out, flush=True)
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "TMPDIR": str(out)}

    def run(*argv):
        args = list(map(str, argv))
        with (out/"commands.log").open("a") as log:
            print(shlex.join(args), file=log, flush=True)
            return subprocess.run(args, cwd=out, env=env, stdout=subprocess.PIPE,
                                  stderr=log, check=True).stdout

    require(run("git", "-C", source, "rev-parse", "HEAD").decode().strip() == HEAD and
            not run("git", "-C", source, "status", "--porcelain"), "expected clean c1 build source")
    for tool in (opt, tr, clang, llvm/"llvm-as", llvm/"llvm-dis", llvm/"llvm-objdump", llvm/"llvm-nm"):
        require(re.search(rb"version 21\.1\.8\b", run(tool, "--version")), f"wrong tool: {tool}")

    def canonical(ir_path, bc_path):
        run(llvm/"llvm-as", ir_path, "-o", bc_path)
        ir = run(llvm/"llvm-dis", bc_path, "-o", "-")
        require(ir.startswith(b"; ModuleID = ") and ref.read_bytes().startswith(b"; ModuleID = "),
                "unexpected LLVM print format")
        return ref.read_bytes().split(b"\n", 1)[0]+b"\n"+ir.split(b"\n", 1)[1]

    def compile_role(role, payload):
        path = lambda suffix: out/(role+suffix)
        mlir = once(payload, "module {", 'module attributes {llvm.target_triple = "x86_64-pc-linux-gnu"} {')
        args = ", ".join(f"%arg{i}: memref<?x?xf32>" for i in range(5))
        func = f"func.func @{LEAF}({args})"
        path(".input.mlir").write_text(once(mlir, func+" {", func+" attributes {llvm.emit_c_interface} {"))
        run(opt, path(".input.mlir"), "--pass-pipeline="+PIPE, "-o", path(".llvm.mlir"))
        run(tr, "--mlir-to-llvmir", path(".llvm.mlir"), "-o", path(".raw.ll"))
        raw = path(".raw.ll").read_text()
        require(raw.count('target triple = "x86_64-pc-linux-gnu"') == 1 and raw.count("define ") == 2
                and not any(s in raw for s in ("target-cpu", "target-features", "noalias", "llvm.fma")),
                "unexpected preexisting target or ABI facts")
        args = ", ".join(("ptr" if i % 7 < 2 else "i64")+f" %{i}" for i in range(35))
        sig = f"define void @{LEAF}({args})"
        wrap = f"define void @_mlir_ciface_{LEAF}(ptr %0, ptr %1, ptr %2, ptr %3, ptr %4)"
        if role == "peeled":
            # Same descriptor expansion and wrapper call, independent of scheduling.
            body = lambda t: t.split(wrap+" {", 1)[1].split("\n}", 1)[0]
            require(body(raw) == body((out/"control.raw.ll").read_text()), "C-interface binding changed")
        for op in ("fmul", "fadd"):
            ops = re.findall(r"= "+op+r" ([^\n]+)", raw)
            require(len(ops) == (2 if role == "control" else 4) and all(x.startswith("float ") for x in ops),
                    "missing or non-strict arithmetic in full/tail contractions")
        cpu = ' "target-cpu"="x86-64" {'
        bound = once(raw, sig+" {", sig.replace("ptr %22,", "ptr noalias %22,")
                     .replace("ptr %29,", "ptr noalias %29,")+cpu)
        path(".facts.ll").write_text(once(bound, wrap+" {", wrap+cpu))
        # Reprint inline function attributes with LLVM's canonical numbering.
        # The bitcode reader's diagnostic ModuleID is the only normalized line.
        path(".ll").write_bytes(canonical(path(".facts.ll"), path(".bc")))
        if role == "control":
            reference = canonical(ref, out/"reference.bc")
            require(path(".ll").read_bytes() == reference, "control LLVM differs; stop before peeling")
        flags = ("-x", "ir", path(".ll"), "-O2", "-march=x86-64", "-ffp-contract=off")
        run(clang, "-c", *flags, "-o", path(".o"))
        if role == "control":
            require(sha(path(".o")) == OBJECT, "control object differs; stop before peeling")
        run("cmake", "-DNM="+str(llvm/"llvm-nm"), "-DOBJDUMP="+str(llvm/"llvm-objdump"),
            "-DOBJECT="+str(path(".o")), "-DSANITIZED=OFF", "-P", source/"lib/regions/strict_fused_pair_object.cmake")
        run(clang, "-S", "-emit-llvm", *flags, "-o", path(".optimized.ll"))
        path(".disassembly").write_bytes(run(llvm/"llvm-objdump", "-dr", "--no-show-raw-insn", path(".o")))

    compile_role("control", buffered.read_text())
    (out/"peel.transform.mlir").write_text(SCHEDULE)
    run(opt, buffered, "--transform-preload-library=transform-library-paths=peel.transform.mlir",
        "--transform-interpreter", "--canonicalize", "-o", "peeled.bufferized.mlir")
    peeled = (out/"peeled.bufferized.mlir").read_text()
    require(peeled.count("linalg.generic") == 4 and peeled.count("linalg.fill") == 2,
            "expected two full/tail pairs and the original two fills")
    compile_role("peeled", peeled)
    print("Control canonical LLVM and full object reproduced. Inspect both reductions/tails; no execution.")


if __name__ == "__main__":
    main()
