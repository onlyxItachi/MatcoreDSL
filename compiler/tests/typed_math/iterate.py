#!/usr/bin/env python3
"""Strict scalar recurrence: authenticated C++ -> actual CPU loop, with a relocated replay."""
import re
from pathlib import Path

import reuse
import scalar

b1 = scalar.b1
check = b1.require


def artifacts(exe, sdk, expected, sanitized):
    record = reuse.checked_binding(exe)
    bundle = Path(str(exe) + ".mdslc-private")
    check(record["manifest_authority"] == "inspection_only_never_imported" and
          record["optimization"] == "none", "unexpected execution authority or plan")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name = record[key + "_name"]
        digest = record[key + "_sha256"]
        check(name not in stages and b1.sha(bundle / name) == digest, "changed stage: " + name)
        stages[name] = digest
    manifest = b1.fields(bundle / "tensor.ll.manifest")
    check(manifest["profile"] == "strict_f32" and record["llvm_sha256"] == stages["math.ll"] and
          record["object_sha256"] == b1.sha(bundle / "math.o") and "tensor.ll.manifest" in stages and
          "region.executable.mlir" in stages and "region.control.ll" in stages, "wrong issued bundle")
    for key, suffix in (("semantic", ".sites.txt"), ("structured", ".structured.mlir"),
                        ("scheduled", ".scheduled.mlir"), ("llvm", "")):
        check(stages["tensor.ll" + suffix] == manifest[key + "_sha256"], "unbound " + key)
    sites = {}
    for line in (bundle / "tensor.ll.sites.txt").read_text().splitlines():
        pair = re.fullmatch(r"frontier=(\d+) signature=(\w+)", line)
        check(pair and int(pair[1]) not in sites, "duplicate or malformed recipe")
        if pair[2].startswith("28_"):
            sites[int(pair[1])] = pair[2]
    check(sites == expected, f"wrong scalar recurrences {sites}")
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    ir = (bundle / "tensor.ll").read_text()
    check(not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
          "relaxed numerical permissions")
    for recipe in set(expected.values()):
        symbol = "__mdsl_tensor_body_" + recipe
        fn = re.search("func.func @" + symbol + r"\(.*?\n  \}", loops, re.S)
        check(fn and "scf.for" in fn[0] and "iter_args" in fn[0] and "scf.yield" in fn[0] and
              not re.search(r"(?:call|memref|alloc|fastmath)", fn[0]), "not a pure loop: " + recipe)
        lowered = re.search("define internal float @" + symbol + r"\(.*?\n\}", ir, re.S)
        check(lowered and "phi float " in lowered[0] and "icmp slt i64" in lowered[0] and
              re.findall(r"\bf(add|mul) float\b", lowered[0]) == re.findall(r"_(add|mul)", recipe) and
              not re.search(r"\b(load|store|call|alloca)\b", lowered[0]), "wrong carry body: " + recipe)
    soname = record["candidate_soname"]
    check([n for n in b1.needed(exe) if n.startswith("libmdslc-pattern-")] == [soname] and
          b1.STOCK not in b1.needed(exe), "wrong candidate")
    host = b1.calls(b1.objdump(exe))
    entry = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
    calls = b1.reachable(host, entry)
    checked = [n.removesuffix("@plt") for n in calls if "SessionAbiV213strictIterateE" in n]
    check(len(entry) == len(checked) == 1 and
          not any(re.match(r"_ZL(?:6affine|12square_shift|4damp|7advance)ff", n) for n in host),
          "missing checked route or C++ step survived")
    disassembly = b1.objdump(bundle / soname)
    linked = b1.calls(disassembly)
    leaf = "__matcore_strict_tensor_v2"
    check(leaf in b1.reachable(linked, checked), "region cannot reach generated dispatch")
    # Limit machine evidence to the issued leaf and its direct-call closure:
    # other kernels in the private candidate have separate contracts.
    selected = b1.reachable(linked, [leaf])
    owner, arithmetic = "", set()
    for line in disassembly.splitlines():
        header = re.fullmatch(r"[0-9a-f]+ <(.*)>:", line)
        if header:
            owner = header[1]
        elif owner in selected:
            check(not re.search(r"\bv?fn?m(?:add|sub)", line), "unexpected contraction: " + line)
            arithmetic.update(re.findall(r"\bv?(add|mul)ss\b", line))
    check(arithmetic == {"add", "mul"}, "missing linked scalar multiply or add")
    if sanitized:
        targets = {s.removesuffix("@plt") for s in selected}
        check({"__asan_report_load4", "__asan_report_store4"} <= targets, "uninstrumented source leaf")
    if sdk:
        loaded = b1.cmd(["ldd", exe])
        for dep, owner in ((soname, bundle), ("libmatcore_runtime.so.0", sdk)):
            found = re.search(r"^\s*" + re.escape(dep) + r" => (.+?) \(0x", loaded, re.M)
            check(found and Path(found[1]).resolve(strict=True).is_relative_to(owner), "wrong " + dep)


def refusals(driver, root):
    source = root / "producer.mdsl"
    source.write_text((scalar.HERE / "iterate.mdsl").read_text().split("// APPEND_ORACLE")[0])
    for suffix, flags, diagnostic in (
            ("default", ["--region", "pipeline"], "iterate requires --pipeline mlir-native"),
            ("optimized", [*scalar.FLAGS, "--native-shims", "optimized"], "baseline private shims"),
            ("carry", [*scalar.FLAGS, "--optimization", "carry-reductions"], "iterate currently requires"),
            ("retire", [*scalar.FLAGS, "--retire-temporaries"], "iterate does not admit"),
            ("shared.so", [*scalar.FLAGS, "--shared-region"], "iterate currently requires a single executable translation unit")):
        output = root / ("librefuse" + suffix)
        b1.cmd([driver, source, *flags, "-o", output], refuse=diagnostic)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "refused iteration published an artifact")


def main():
    driver, root, sdk = scalar.producer("iterate")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    sq, affine = "28_mul1_1_add3_2", "28_mul1_2_add3_2"
    cases = {"iterate": {3: sq, 7: sq, 10: affine, 13: sq, 16: affine},
             "iterate_unseen": {7: "28_mul1_1_mul2_1_mul3_4_add1_5"}}
    for name, expected in cases.items():
        src = root / (name + ".mdsl")
        exe = root / name
        source = (scalar.HERE / src.name).read_text()
        check(source.count("// APPEND_ORACLE") == 1, "missing oracle")
        src.write_text(source.replace("// APPEND_ORACLE", (scalar.HERE / "strict_oracle.h").read_text()))
        b1.cmd([driver, src, *scalar.FLAGS, "-o", exe])
        check(b1.cmd([exe]) == name.replace("_", " ") + " passed\n", "source oracle did not complete")
        artifacts(exe, sdk, expected, sanitized)
    total = scalar.HERE.parents[1] / "examples" / "experimental" / "iterate_total.mdsl"
    exe = root / "iterate_total"
    b1.cmd([driver, total, *scalar.FLAGS, "-o", exe])
    check(b1.cmd([exe]) == "total = 2\n", "rank-four sum and recurrence failed")
    artifacts(exe, sdk, {3: "28_mul1_2_add1_3"}, sanitized)
    if not sdk:
        refusals(driver, root)
        # A real rank-four read feeding sum would otherwise be loanable.
        # Reject the mixed plan before issuing any private bundle.
        for suffix, extra in (("borrow", []), ("both", ["--retire-temporaries"])):
            output = root / ("refuse-" + suffix)
            b1.cmd([driver, total, *scalar.FLAGS, "--borrow-inputs", *extra, "-o", output],
                   refuse="iterate does not admit")
            check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
                  "borrowed recurrence published an artifact")
    print("strict recurrence, damping and ordered failures passed")


if __name__ == "__main__":
    main()
