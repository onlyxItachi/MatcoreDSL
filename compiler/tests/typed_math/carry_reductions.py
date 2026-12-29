#!/usr/bin/env python3
"""Matched source → checked calls → carried arithmetic → executed ELF."""
import hashlib
import os
from pathlib import Path
import re

import gemv
import scalar
import vector

b1 = scalar.b1
check = b1.require
OPT = ["--optimization", "carry-reductions"]
KEY = "carried_reduction_frontiers"
N, T, GENERAL = "gemv-normal.ll", "gemv-transpose.ll", "tensor.ll"
GEMV = {N: gemv.N, T: gemv.T}
SOURCE = scalar.HERE / "carry_reductions.mdsl"
# Private signature bytes: op, rank, RHS rank, axis, RHS axis.
SITES = {3: 0x010102030A, 6: 0x01000306, 7: 0x01000206, 8: 0x0105,
         11: 0x01000309, 12: 0x01000206, 13: 0x0105, 16: 0x0305}
CARRIED = (3, 6, 7, 8, 12, 13)


def binding(output, frontiers, shared, sanitized, *, vector_kit=False):
    bundle = Path(str(output) + ".mdslc-private")
    path = bundle / "source-pattern.manifest"
    record = b1.fields(path)
    prefix = path.read_text().partition("\nbinding_sha256=")[0] + "\n"
    family = "general-tensor" if shared else "vector-math" if vector_kit else "ranked-math"
    domain = "matcore-source-mlir-native-" + family
    parts = ((domain + "-binding-v1").encode(), prefix.encode())
    identity = hashlib.sha256(b"".join(str(len(p)).encode() + b":" + p for p in parts)).hexdigest()
    soname = f"libmdslc-pattern-{identity}.so"
    check(record["schema"] == domain + "-v1" and record["binding_sha256"] == identity and
          record["candidate_soname"] == soname and record["candidate"] == "generated-strict" and
          record["manifest_authority"] == "inspection_only_never_imported" and
          record["address_sanitizer"] == ("function_attributes_and_object" if sanitized else "off"),
          "wrong source or kit binding")
    policy = OPT[1] if frontiers else "none"
    check("optimization=" + policy in prefix.splitlines() and "retired_tensor_handles" not in record,
          "wrong or unbound source policy")
    expected = KEY + "=" + ",".join(map(str, frontiers))
    check(expected in prefix.splitlines() if frontiers else KEY not in record, "wrong or unbound carry sites")
    stages = {}
    for i in range(int(record["stage_count"])):
        key = f"stage_{i}"
        name, digest = record[key + "_name"], record[key + "_sha256"]
        check(name not in stages and b1.sha(bundle / name) == digest and
              f"\n{key}_name={name}\n{key}_sha256={digest}\n" in prefix, "unbound stage " + name)
        stages[name] = digest
    for key, name in (("dso", soname), ("object", "math.o"), ("llvm", "math.ll"),
                      ("issuer_manifest", "math.leaves.manifest"), ("region_control_llvm", "region.control.ll"),
                      ("region_structured", "region.executable.mlir")):
        check(record[key + "_sha256"] == b1.sha(bundle / name), "stale " + name)
    return bundle, record, stages


def body(text, name, llvm=False):
    pattern = r"^define [^\n@]*@" if llvm else r"^  func\.func [^\n@]*@"
    match = re.search(pattern + name + r"\(.*?" + ("\n}" if llvm else "\n  }"), text, re.M | re.S)
    check(match, "missing arithmetic body " + name)
    return match[0]


def carried_values(ir, product):
    # Read the pinned leaf and linked LLVM spellings, not just opcode counts.
    # A dead fadd and a backedge carrying its product also pass llvm-as.
    values = re.findall(r"(%[\w.-]+) = load float,", ir)
    mul = re.findall(r"(%[\w.-]+) = fmul float (%[\w.-]+), (%[\w.-]+)", ir)
    add = re.findall(r"(%[\w.-]+) = fadd float (%[\w.-]+), (%[\w.-]+)", ir)
    stores = re.findall(r"store float (%[\w.-]+),", ir)
    if len(values) != 1 + product or len(mul) != product or len(add) != 1:
        return False
    if product and list(mul[0][1:]) != values:
        return False
    result, acc, term = add[0]
    phi = re.findall(r"(%[\w.-]+) = phi float (.*)", ir)
    return (len(phi) == 1 and phi[0][0] == acc and stores == [acc] and
            term == (mul[0][0] if product else values[0]) and
            sorted(re.findall(r"\[ ([^,]+), %[\w.-]+ \]", phi[0][1])) == [result, "0.000000e+00"])


def arithmetic(bundle, stem, name, carried, product):
    scheduled = body((bundle / (stem + ".scheduled.mlir")).read_text(), name)
    if carried:
        loop = re.search(r"(%\w+) = scf\.for .*?iter_args\((%\w+) = (%\w+)\) -> \(f32\)", scheduled)
        addition = re.search(r"(%\w+) = arith\.addf (%\w+),", scheduled)
        check(loop and addition and loop[2] == addition[2] and
              re.search(loop[3] + r" = arith\.constant 0\.0+e\+00 : f32", scheduled) and
              f"scf.yield {addition[1]} : f32" in scheduled and f"memref.store {loop[1]}," in scheduled and
              scheduled.count("memref.load ") == 1 + product and scheduled.count("memref.store ") == 1 and
              scheduled.count("arith.mulf ") == product and "memref.alloc" not in scheduled,
              "not a +0 seeded single-store recurrence: " + scheduled)
    else:
        check("iter_args" not in scheduled, "unexpected carry " + name)
    for path in (stem, "math.ll"):
        ir = body((bundle / path).read_text(), name, llvm=True)
        check(("phi float " in ir) == carried and
              not re.search(r"\b(?:fast|reassoc|contract|afn|arcp|nsz|nnan|ninf|fmuladd|fma)\b", ir),
              f"{path}: wrong recurrence or permissions: {name}")
        if carried:
            check(ir.count("fadd float ") == 1 and ir.count("fmul float ") == product and
                  ir.count("store float ") == 1 and carried_values(ir, product),
                  f"{path}: wrong carried value flow: {name}")
    return scheduled


def matched_stages(before, after, selected, *, general_schedule="general-reduction-carry-v1"):
    old, a, left = before
    new, b, right = after
    for key in ("source_context_sha256", "relink_kit_sha256", "region_structured_sha256",
                "region_control_llvm_sha256"):
        check(a[key] == b[key], "source, kit or checked control changed: " + key)
    for key in ("binding_sha256", "region_derivation_sha256", "llvm_sha256"):
        check(a[key] != b[key], "request collapsed into baseline: " + key)
    changed = {"math.ll", "math.leaves.manifest"}
    for stem in selected:
        changed.update(stem + suffix for suffix in ("", ".manifest", ".scheduled.mlir"))
        for directory, stages in ((old, left), (new, right)):
            leaf = b1.fields(directory / (stem + ".manifest"))
            for part, suffix in (("structured", ".structured.mlir"), ("scheduled", ".scheduled.mlir"), ("llvm", "")):
                check(stages[stem + suffix] == leaf[part + "_sha256"], "stale leaf: " + stem + suffix)
            check((directory / (stem + ".manifest")).read_text() in
                  (directory / "math.leaves.manifest").read_text(), "issuer omitted " + stem)
            if stem != GENERAL:
                check(stages[stem + ".bufferized.mlir"] == leaf["bufferized_sha256"], "bufferization changed")
            if directory == new:
                expected = general_schedule if stem == GENERAL else "scalar-output-k-carry-v1"
                check(leaf["schedule"] == expected, "wrong active schedule " + stem)
    delta = {name for name in left if left[name] != right.get(name)}
    check(left.keys() == right.keys() and delta == changed, f"unexpected changed stages: {delta ^ changed}")

def matched(before, after, selected, *, chain=False):
    matched_stages(before, after, selected)
    old, new = before[0], after[0]
    graph = (new / "region.executable.mlir").read_text()
    control = (new / "region.control.ll").read_text()
    if chain:
        arithmetic(new, N, GEMV[N], True, True)
        if GENERAL in selected:
            arithmetic(new, GENERAL, "__mdsl_tensor_body_" + str(SITES[8]), True, False)
        guards = 13
    elif GENERAL in selected:
        rows = (new / "tensor.ll.sites.txt").read_text().splitlines()
        check(sorted(rows) == sorted(f"frontier={i} signature={spec}" for i, spec in SITES.items()),
              "wrong tensor applications")
        check([int(s) for s in re.findall(r"call @__mdsl_native_checked_tensor_(\d+)\(", graph)] ==
              list(SITES.values()), "wrong checked tensor calls")
        for spec in set(SITES.values()):
            name = "__mdsl_tensor_body_" + str(spec)
            carry = spec in {SITES[i] for i in CARRIED}
            baseline = arithmetic(old, GENERAL, name, False, False)
            active = arithmetic(new, GENERAL, name, carry, spec == SITES[3])
            check((baseline != active) == carry, "wrongly selected tensor recipe " + name)
            check((new / "math.ll").read_text().count(f"call void @{name}(") == 1,
                  "missing dispatch to unique recipe " + name)
        guards = 18
    else:
        refs = dict(re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @(\w+)\s*:", graph))
        uses = re.findall(r"call @__mdsl_native_checked_gemv_v1\((%[\w.$-]+),", graph)
        check([refs[v] for v in uses] == [GEMV[s] for s in selected] and
              control.count("call ptr @__mdsl_native_gemv_v1(") == len(selected), "wrong GEMV calls")
        for stem, name in GEMV.items():
            arithmetic(old, stem, name, False, True)
            arithmetic(new, stem, name, stem in selected, True)
        guards = 11 if len(selected) == 2 else 5
    check(graph.count("cf.cond_br ") == control.count("br i1 ") == guards and
          control.count("call void @__mdsl_native_complete_v1(") == 1, "checked control drift")


def linked(exe, output, receipt, selected, sdk, sanitized):
    bundle, record, _ = receipt
    soname = record["candidate_soname"]
    deps = b1.needed(output)
    shared = output != exe
    host = b1.calls(b1.objdump(output))
    if shared:
        library = b1.fields(bundle / "shared-region.manifest")
        exports = b1.cmd(["nm", "-D", "--defined-only", output])
        roots = [library["entry"]]
        check(library["library_sha256"] == b1.sha(output) and
              library["source_candidate_sha256"] == record["dso_sha256"] and
              roots[0] in exports and "__matcore" not in exports and "SessionAbi" not in exports,
              "shared library ownership")
        adapter, leaves = "SessionAbiV212strictTensorE", ["__matcore_strict_tensor_v2"]
        owner, graph = output, host
    else:
        roots = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
        adapter = "SessionAbiV24gemvE"
        leaves = ["_mlir_ciface_" + GEMV[s] for s in selected]
        owner = bundle / soname
        graph = b1.calls(b1.objdump(owner))
    check(len(roots) == 1 and b1.STOCK not in deps and
          [n for n in deps if n.startswith("libmdslc-pattern-")] == ([] if shared else [soname]),
          "wrong entry or dependency")
    methods = [s.removesuffix("@plt") for s in b1.reachable(host, roots) if adapter in s]
    check(len(methods) == 1 and set(leaves) <= b1.reachable(graph, methods), "unreachable issued leaf")
    for leaf in leaves:
        reaches = {s.removesuffix("@plt") for s in b1.reachable(graph, [leaf])}
        check(({"__asan_report_load4", "__asan_report_store4"} <= reaches) == sanitized,
              "wrong f32 instrumentation " + leaf)
    loaded = b1.cmd(["ldd", exe])
    match = re.search(r"^\s*" + re.escape(owner.name) + r" => (.+?) \(0x", loaded, re.M)
    check(match and Path(match[1]).samefile(owner), "wrong loaded artifact " + owner.name)
    if sdk:
        runtime = re.search(r"libmatcore_runtime\.so\.0 => (.+?) \(0x", loaded)
        check(runtime and Path(runtime[1]).resolve(strict=True).is_relative_to(sdk), "wrong SDK runtime")


def caller(root, lib, exe, sdk, sanitized):
    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ.get("MDSLC_TEST_CXX", "/usr/bin/clang++-21"), "--no-default-config",
             "-std=c++20", "-O2", "-ffp-contract=off", "-fno-fast-math", "-I", include]
    if sanitized:
        clang.append("-fsanitize=address,undefined")
    for macro, token in (("CONTRACT_LINE", "m::contract"), ("PUBLISH_LINE", "m::publish(peak,")):
        line, = [i for i, text in enumerate(SOURCE.read_text().splitlines(), 1) if token in text]
        clang.append(f"-D{macro}={line}")
    b1.cmd([*clang, SOURCE.with_suffix(".cpp"), lib, "-Xlinker", "-rpath", "-Xlinker", root, "-o", exe])


def refusals(driver, root, sources):
    out = root / "refused"

    def deny(args, diagnostic="carry-reductions"):
        b1.cmd([driver, *args, *OPT, "-o", out], refuse=diagnostic)
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(), "refusal published output")

    source = sources / "gemv-2.mdsl"
    check(source.is_file(), "missing valid GEMV input for option refusals")
    flags = [source, *scalar.FLAGS]
    for extra in (["-c"], ["--native-shims", "optimized"], ["--gemm-output-tiles", "3,5"],
                  ["--gemm-output-tiles-peel-n", "3,5"], ["--candidate", "generated-strict"]):
        deny([*flags, *extra])
    deny([*flags, "--retire-temporaries"], "retire-temporaries|carry-reductions")
    deny([*flags, "--optimization", "reuse-last-use"], "duplicate --optimization")
    deny([source, "--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict"])
    deny(flags[:-2])
    deny([*flags[:-1], "generated-strict-avx2"])
    deny(["--program"], "unavailable for --program")

    # Run each no-op control first. Valid source rejection is a policy
    # decision, not a malformed program or an unsupported baseline kit.
    tests = {
        "fixed-add": """MATCORE_REGION m::Result pipeline(m::Storage A,V B) noexcept {
  auto a=m::read(A,1,1);
  auto b=m::read(B,1);
  auto x=m::add(a,a,m::Numerics::strict_f32);
  auto y=m::add(b,b,m::Numerics::strict_f32);
  return m::complete();
}
int main(){float f=1;return !pipeline({&f,1,1,1},{&f,{1},1});}""",
        "dot": """MATCORE_REGION m::Result pipeline(V B) noexcept {
  auto b=m::read(B,1);
  auto x=m::dot(b,b,m::Numerics::strict_f32);
  return m::complete();
}
int main(){float f=1;return !pipeline({&f,{1},1});}""",
        "other-folds": """MATCORE_REGION m::Result pipeline(m::tensor_view<float,4> A) noexcept {
  auto a=m::read(A,1,1,1,1);
  auto x=m::sum(a,m::Numerics::strict_f32);
  auto y=m::max_axis<0>(a,m::Numerics::strict_f32);
  return m::complete();
}
int main(){float f=1;return !pipeline({&f,{1,1,1,1},1});}""",
    }
    sources = [vector.fixture(root, "sum")]
    for name, program in tests.items():
        src = root / (name + ".mdsl")
        src.write_text(scalar.PRE + program + "\n")
        sources.append(src)
    for src in sources:
        exe = root / src.stem
        b1.cmd([driver, src, *scalar.FLAGS, "-o", exe])
        b1.cmd([exe])
        deny([src, *scalar.FLAGS])


def mixed_kits(driver, root, sources, sanitized):
    # Changing add(y,b) to sub(y,-b) on these exact finite inputs selects
    # general math independently of the optimization. Do not widen a legacy
    # kit just to transform its Sum at frontier 10.
    original = vector.fixture(sources, "chain")
    text = original.read_text()
    check(text.count("m::add(y,bias,") == text.count("vec(x.data(),2,2),bias,") == 1, "chain drift")
    general = sources / "chain_general.mdsl"
    general.write_text(text.replace("m::add(y,bias,", "m::sub(y,bias,").replace(
        "vec(x.data(),2,2),bias,", "vec(x.data(),2,2),-bias,"))
    for src, eligible, selected in ((original, (5,), [N]), (general, (5, 10), [N, GENERAL])):
        pair = []
        for label, flags in (("original", []), ("carry", OPT)):
            exe = root / f"{src.stem}-{label}"
            b1.cmd([driver, src, *scalar.FLAGS, *flags, "-o", exe])
            check(b1.cmd([exe]) == "vector oracle passed\n", "mixed-kit result")
            pair.append(binding(exe, eligible if flags else (), src == general, sanitized,
                                vector_kit=src == original))
        matched(*pair, selected, chain=True)


def main():
    driver, root, sdk = scalar.producer("carry-reductions")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    # Bundle creation changes the output directory mtime. Keep all mutable
    # outputs out of the compiler's authenticated source search closure.
    sources = root / "sources"
    sources.mkdir()
    for mode, selected, frontiers in ((0, [N], (3,)), (1, [T], (3,)), (2, [N, T], (5, 9)),
                                      (3, [GENERAL], CARRIED)):
        shared = mode == 3
        source = SOURCE if shared else gemv.fixture(mode, sources)
        expected = "carry oracle passed\n" if shared else gemv.expected(mode)
        cases = []
        for label, extra in (("default", []), ("active", OPT)):
            exe = root / f"case-{mode}-{label}"
            output = root / f"libcarry{label}.so" if shared else exe
            options = ["--shared-region"] if shared else []
            b1.cmd([driver, source, *scalar.FLAGS, *extra, *options, "-o", output])
            if shared:
                caller(root, output, exe, sdk, sanitized)
            check(b1.cmd([exe]) == expected, "source oracle did not finish: " + str(exe))
            cases.append(binding(output, frontiers if extra else (), shared, sanitized))
            linked(exe, output, cases[-1], selected, sdk, sanitized)
        matched(*cases, selected)
        print(source.name, "matched", flush=True)
    if not sdk:
        mixed_kits(driver, root, sources, sanitized)
        refusals(driver, root, sources)


if __name__ == "__main__":
    main()
