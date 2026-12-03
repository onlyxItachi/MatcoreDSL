#!/usr/bin/env python3
"""Inspect the actual embedded device images; not an execution/correctness proof.

The compiler-issued structured witness and physical arithmetic tests are separate
obligations. These checks catch wrong-target artifacts, unexpected imports and
machine arithmetic that contradicts this initial strict recipe.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_header(data, target):
    require(len(data) >= 64 and data[:7] == b"\x7fELF\x02\x01\x01", "not ELF64 little-endian")
    kind, machine = struct.unpack_from("<HH", data, 16)
    flags, = struct.unpack_from("<I", data, 48)
    if target == "nvvm":
        require(kind == 2 and machine == 190 and (flags >> 8) & 255 == 89,
                "not an sm_89 CUDA executable image")
    else:
        require(kind == 3 and machine == 224 and flags & 255 == 0x43,
                "not a gfx1150 AMDGPU shared image")


KERNEL = "__matcore_strict_gemm_f32_v1_kernel"
# The standalone sm_89 cuobjdump --dump-sass format: a line-leading PC
# comment, optional lane/uniform predicate, mnemonic.modifiers, operands, ';'.
# Hex encoding words are ordinary comments, not instructions. Operands remain
# opaque apart from the FMUL/FADD three-nonempty-field check below; this is not
# an assembler validator for arbitrary submitted text.
PC = r"/\*[a-fA-F0-9]+\*/"
COMMENTS = re.compile(r"(?P<pc>^[ \t]*" + PC + r")|//[^\n]*|/\*.*?\*/", re.M | re.S)
ROW = re.compile(PC + r"[ \t]*(?:@!?U?P(?:[0-6]|T)[ \t]+)?"
                 r"([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)(?:[ \t]+([^;]*))?;")
FORBIDDEN_SASS = {"FFMA", "FFMA32I", "HFMA2", "HFMA2_32I", "HMMA", "IMMA", "MMA"}


def check_sass(assembly, stage):
    # Preserve line boundaries when removing explanatory/encoding comments.
    text = COMMENTS.sub(lambda m: m[0] if m["pc"] else " " + "\n"*m[0].count("\n"), assembly)
    targets, kernel_ops = set(), set()
    function = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("/*"):
            row = ROW.fullmatch(line)
            require(row is not None, "malformed cuobjdump instruction row")
            op, *modifiers = row[1].split(".")
            operands = row[2] or ""
            require("/*" not in operands and "*/" not in operands, "malformed cuobjdump comment")
            require(op not in FORBIDDEN_SASS and "FTZ" not in modifiers,
                    "forbidden fused/matrix or flush-to-zero arithmetic: " + row[1])
            if op in ("FMUL", "FADD"):
                fields = operands.split(",")
                require(len(fields) == 3 and all(field.strip() for field in fields),
                        "malformed cuobjdump scalar arithmetic operands")
            if function == KERNEL:
                kernel_ops.add(op)
        elif re.match(r"(?:code for|\.target)\b", line):
            field = re.fullmatch(r"(?:code for|\.target)\s+(\S+)", line)
            require(field is not None, "malformed cuobjdump target")
            targets.add(field[1])
        elif field := re.fullmatch(r"Function\s*:\s*(\S+)", line):
            function = field[1]
        else:
            # The pinned standalone dump also prints directives, labels and a
            # dotted separator. Do not silently drop a malformed instruction.
            require(";" not in line and (line.startswith(".") or re.fullmatch(r"[\w.$]+:", line)),
                    "unrecognized cuobjdump line")
    require(targets == {"sm_89"}, "wrong disassembled CUDA target")
    require(kernel_ops, "missing instructions for issued kernel")
    if stage == "gemm":
        require({"FMUL", "FADD"} <= kernel_ops, "missing separate f32 multiply/add")


def check_assembly(assembly, target, stage):
    if target == "nvvm":
        check_sass(assembly, stage)
    else:
        require(KERNEL in assembly, "missing issued kernel")
        require("file format elf64-amdgpu" in assembly, "wrong disassembled AMDGPU format")
        require(not re.search(r"\bv_(?:fma|mad|mfma|wmma)[a-z0-9_]*\b", assembly),
                "forbidden fused/matrix arithmetic")
        if stage == "gemm":
            require(re.search(r"\bv_mul_f32(?:_e(?:32|64))?\b", assembly) and
                    re.search(r"\bv_add_f32(?:_e(?:32|64))?\b", assembly),
                    "missing separate f32 multiply/add")


def rejects(label, function):
    try:
        function()
    except ValueError:
        return label
    raise ValueError(f"negative control was accepted: {label}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--target", choices=("nvvm", "rocdl"), required=True)
    parser.add_argument("--llvm-bin", type=Path, required=True)
    parser.add_argument("--cuobjdump", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    commands, artifacts, negatives = [], [], []

    def run(command):
        command = list(map(str, command))
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        commands.append({"argv": command, "exit": result.returncode,
                         "stdout": result.stdout, "stderr": result.stderr})
        require(result.returncode == 0, f"artifact inspection failed: {commands[-1]}")
        return result.stdout

    manifest = dict(line.split("=", 1) for line in
                    Path(str(args.prefix) + ".images.cpp.manifest").read_text().splitlines())
    require(manifest.get("target") == args.target, "embedding manifest target mismatch")
    for stage in ("fill", "gemm"):
        extension = "cubin" if args.target == "nvvm" else "hsaco"
        path = Path(f"{args.prefix}.{stage}.{extension}")
        data = path.read_bytes()
        check_header(data, args.target)
        digest = hashlib.sha256(data).hexdigest()
        require(manifest.get(stage + "_sha256") == digest and
                manifest.get(stage + "_bytes") == str(len(data)), "embedding identity mismatch")
        imports = run([args.llvm_bin / "llvm-nm", "--undefined-only", path])
        require(not imports.strip(), f"device image acquired imports: {imports}")
        symbols = run([args.llvm_bin / "llvm-nm", "--defined-only", path])
        require(re.search(r" T __matcore_strict_gemm_f32_v1_kernel$", symbols, re.M),
                "missing real kernel symbol")
        if args.target == "nvvm":
            require(args.cuobjdump is not None, "CUDA image requires cuobjdump")
            assembly = run([args.cuobjdump, "--dump-sass", path])
        else:
            assembly = run([args.llvm_bin / "llvm-objdump", "-d", path])
        check_assembly(assembly, args.target, stage)
        artifacts.append({"path": str(path), "sha256": digest, "bytes": len(data)})
        # These are validator falsifiers, not forged-image execution tests.
        forged = bytearray(data)
        struct.pack_into("<H", forged, 18, 62)  # CPU image in a GPU slot.
        negatives.append(rejects(stage + ":cpu-image", lambda: check_header(forged, args.target)))
        forged = bytearray(data)
        struct.pack_into("<I", forged, 48, 0)  # No qualified architecture.
        negatives.append(rejects(stage + ":wrong-architecture", lambda: check_header(forged, args.target)))
        if args.target == "nvvm":
            # Mutate only the disassembly text, retaining the positive FMUL/FADD
            # witnesses. No replacement image or device execution is involved.
            for label, instruction in (("fused-arithmetic", "FFMA R0, R1, R2, R3;"),
                                       ("immediate-fma", "@!P0 FFMA32I R0, R1, 0.5, R3;"),
                                       ("immediate-half-fma", "HFMA2_32I R0, R1, 0.5, R3;"),
                                       ("flush-to-zero", "FMUL.FTZ R0, R1, R2;")):
                negative = assembly + "\n        /*fff0*/   " + instruction
                negatives.append(rejects(stage + ":" + label,
                    lambda: check_assembly(negative, args.target, stage)))
        else:
            negatives.append(rejects(stage + ":fused-arithmetic",
                lambda: check_assembly(assembly + "\nv_fma_f32 v0, v1, v2, v3", args.target, stage)))
        if stage == "gemm":
            absent = re.sub(r"\bFMUL\b|\bv_mul_f32(?:_e(?:32|64))?\b", "REMOVED", assembly)
            negatives.append(rejects("gemm:missing-multiply",
                lambda: check_assembly(absent, args.target, stage)))
    args.report.write_text(json.dumps({"target": args.target, "artifacts": artifacts,
        "commands": commands, "negative_controls": negatives, "status": "PASS",
        "claim": "machine artifact and embedding identity; not execution or general FP proof"}, indent=2) + "\n")
    print(f"{args.target} object contract PASS: 2 images, {len(negatives)} negative controls")


if __name__ == "__main__":
    main()
