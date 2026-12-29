#!/usr/bin/env python3
"""Strict scalar and lifted recurrence: authenticated C++ -> actual CPU loop, with a relocated replay."""
import os
import re
from pathlib import Path

import reuse
import scalar
import shared
import unroll_iterate
import spatial_iterate
import iterate_loans
import iterate_field_user
import iterate_field_ranks
import iterate_contract
import carry_reductions as carry
from iterate_ranks import rank_sweep

b1 = scalar.b1
check = b1.require
STEP_SYMBOL = r"_ZL(?:6affine|12square_shift|6square|11squareShift|4damp|7advance|6refine|6settle|7rescale|6newton|5decay|8increase|8decrease|4grow|4step|4gain|6screen|6adjust|10compensate)ff"
STEP_SYMBOL += r"|_ZL(?:8moveRows|11moveColumns|9valueRows|12valueColumns|9propagate|6relay[1-8]|3mix|7adjoint)N"


def verify_carry(body, recipe, seed, invariant, outputs, tag, *, rank=0, dtype="float"):
    # The pinned MemRef conversion unpacks each dynamic size via a
    # fixed-size integer array in the entry block. Account for each one;
    # neither a scalar recipe nor any loop may allocate state.
    entry = body.partition("  br label ")[0]
    dims = rf"\[{rank} x i64\]"
    axes = re.findall(rf"(%\w+) = alloca {dims}, i64 1, align 8\n"
                      rf"  store {dims} %\w+, ptr \1, align 4\n"
                      rf"  (%\w+) = getelementptr {dims}, ptr \1, i32 0, i64 (\d+)\n"
                      rf"  %\w+ = load i64, ptr \2, align 4", entry)
    check([int(i) for _, _, i in axes] == list(range(rank)) and
          body.count("alloca") == rank, "unexpected scratch storage: " + recipe)
    phis = re.findall(rf"(%[\w.-]+) = phi {dtype} (.*)", body)
    ops = re.findall(rf"(%[\w.-]+) = f(\w+) {dtype} (%[\w.-]+), (%[\w.-]+)", body)
    check(len(phis) == 1 and "icmp slt i64" in body and
          re.findall(rf"\bf(\w+) {dtype}(?=\s)", body) == [op[1] for op in ops] and
          not re.search(r"\b(?:fast|reassoc|contract|afn|arcp|nsz|nnan|ninf|call)\b", body),
          "wrong carry body: " + recipe)
    state, incoming = phis[0]
    roles = {state: 1, invariant: 2}
    actual = tag
    for result, op, left, right in ops:
        check(left in roles and right in roles, "unexpected step input: " + recipe)
        actual += f"_{op}{roles[left]}_{roles[right]}"
        roles[result] = len(roles) + 1
    check(ops and actual == recipe and
          sorted(re.findall(r"\[ (%[\w.-]+),", incoming)) == sorted([seed, ops[-1][0]]) and
          outputs == [state],
          "wrong operands, backedge or result: " + recipe)


def ordered_flow(module, symbol, recipe):
    # Reconstruct operand roles from actual SSA. The two division bodies
    # have the same opcode sequence but opposite roles for both operations.
    fn = re.search(r"^define internal float @" + symbol + r"\(.*?\n\}", module, re.M | re.S)
    check(fn and module.count("call float @" + symbol + "(") == 1, "disconnected loop: " + recipe)
    params = re.findall(r"float (%[\w.-]+)", fn[0].splitlines()[0])
    check(len(params) == 2 and not re.search(r"\b(?:load|store)\b", fn[0]), "wrong scalar domain")
    verify_carry(fn[0], recipe, *params, re.findall(r"ret float (%[\w.-]+)", fn[0]), "28")


def tensor_flow(fn, bundle, recipe, symbol, ir, linked_ir):
    # Independent spatial coordinates outside, a single strict logical time
    # recurrence inside. No tensor state allocation or write per step.
    spec = int(recipe.split("_")[0])
    rank = (spec >> 8) & 255
    field = bool(spec >> 16)
    check(not field or spec >> 16 == rank, "field rank does not match state")
    structured = (bundle / "tensor.ll.structured.mlir").read_text()
    high = re.search("func.func @" + symbol + r"\(.*?\n  \}", structured, re.S)
    check(high and high[0].count("linalg.generic") == 1 and high[0].count('"parallel"') == rank and
          high[0].count("scf.for") == 1 and "iter_args" in high[0], "not a spatial lift")
    check(fn and fn[0].count("scf.for") == rank + 1 and fn[0].count("iter_args") == 1 and
          not re.search(r"alloc|call|fastmath", fn[0]), "unexpected dense realization")
    prefix, time = fn[0].rsplit("scf.for", 1)
    step, tail = time.split("scf.yield")
    coords = re.findall(r"scf\.for (%\w+) =", prefix)
    indices = "[" + ", ".join(coords) + "]"
    dst = "%arg2" if field else "%arg1"
    # A checked field still binds its shape when the pure step ignores
    # argument 2. The pinned lowering removes precisely that unused load.
    pairs = re.findall(r"_(?:add|sub|mul|div)(\d+)_(\d+)", recipe)
    reads_field = field and any("2" in pair for pair in pairs)
    check(len(coords) == rank and "memref.load %arg0" + indices in prefix and
          fn[0].count("memref.load") == 1 + reads_field and
          (not reads_field or "memref.load %arg1" + indices in prefix) and
          "to %arg3 " in step and "memref." not in step and "scf.for" not in step and
          fn[0].count("memref.store") == 1 and ", " + dst + indices in tail,
          "wrong indices, trip source or loop storage")
    for module in (ir, linked_ir):
        body = re.search(r"^define internal void @" + symbol + r"\(.*?\n\}", module, re.M | re.S)
        check(body and module.count("call void @" + symbol + "(") == 1, "unreachable dense recipe")
        header = body[0].splitlines()[0]
        seeds = re.findall(r"(%[\w.-]+) = load float,", body[0])
        if field:
            params = re.search(r"i64 (%[\w.-]+)\)", header)
            check(params and len(seeds) == 1 + reads_field, "wrong fixed field loads or count")
            invariant, count = (seeds.pop() if reads_field else None), params[1]
        else:
            params = re.search(r"float (%[\w.-]+), i64 (%[\w.-]+)\)", header)
            check(params, "missing lifted invariant or count")
            invariant, count = params.groups()
        stores = re.findall(r"store float (%[\w.-]+),", body[0])
        check(len(seeds) == len(stores) == 1 and
              re.search(r"icmp slt i64 %[\w.-]+, " + re.escape(count) + r"\b", body[0]),
              "unexpected dense seed, result or count")
        verify_carry(body[0], recipe, seeds[0], invariant, stores, str(spec), rank=rank)


def recurrences(lines):
    seen, sites = set(), {}
    for line in lines:
        pair = re.fullmatch(r"frontier=(\d+) signature=(\w+)", line)
        check(pair and int(pair[1]) not in seen, "duplicate or malformed recipe")
        seen.add(int(pair[1]))
        if (int(pair[2].split("_")[0]) & 255) in (28, 29, 30, 31):
            sites[int(pair[1])] = pair[2]
    return sites


def artifacts(exe, sdk, expected, sanitized, *, library=False, region="pipeline", rank_eight_sum=False,
              unrolled=None, spatial=False, other=None, carried_from=None, extra_folds=(), sliced=False,
              streamed=False):
    record = reuse.checked_binding(exe)
    carrying = carried_from is not None
    bundle = Path(str(exe) + ".mdslc-private")
    check(bytes.fromhex(record["region_name_hex"]).decode() == region and
          record["manifest_authority"] == "inspection_only_never_imported" and
          record["optimization"] == (
              "stream-columns" if streamed else "slice-iterate" if sliced else carry.OPT[1] if carrying else
              "vectorize-iterate" if spatial else "unroll-iterate" if unrolled else "none"),
          "unexpected region, execution authority or plan")
    check(("vectorized_iteration_sites" in record) == spatial, "unexpected spatial site binding")
    check(("sliced_iteration_sites" in record) == sliced, "unexpected slice site binding")
    check(("streamed_contract_sites" in record) == streamed, "unexpected column site binding")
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
    sites = recurrences((bundle / "tensor.ll.sites.txt").read_text().splitlines())
    check(sites == expected, f"wrong recurrences {sites}")
    if streamed:
        bound = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
        for field in ("optimization", "streamed_contract_sites", "pattern_parameters"):
            check(f"{field}={record[field]}" in bound.splitlines(), "unbound " + field)
        check(not (unrolled or spatial or carrying or sliced) and "unrolled_iteration_sites" not in record and
              record["streamed_contract_sites"] == ",".join(map(str, sorted([*sites, *(other or {})]))) and
              record["pattern_parameters"] == "none;stream-columns-v1" and
              manifest["schedule"] == "stream-columns-v1", "wrong column coverage")
    elif sliced:
        bound = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
        for field in ("optimization", "sliced_iteration_sites", "pattern_parameters"):
            check(f"{field}={record[field]}" in bound.splitlines(), "unbound " + field)
        check(sites and not (unrolled or spatial or carrying) and "unrolled_iteration_sites" not in record and
              all(int(tag) & 255 == 31 for tag in sites.values()) and
              record["sliced_iteration_sites"] == ",".join(map(str, sorted(sites))) and
              record["pattern_parameters"] == "none;slice-iterate-right-v1" and
              manifest["schedule"] == "slice-iterate-right-v1", "wrong slice coverage")
    elif carrying:
        check(not (unrolled or spatial) and "unrolled_iteration_sites" not in record and
              record["pattern_parameters"] == "none;strict-reduction-carry-v1", "mixed iteration policy")
        frontiers = sorted([*sites, *extra_folds])
        before = carry.binding(carried_from, (), True, sanitized)
        after = carry.binding(exe, frontiers, True, sanitized)
        carry.matched_stages(before, after, [carry.GENERAL])
    elif unrolled:
        ledger = ",".join(f"{site}:{n}" for site, n in sorted(unrolled.items()))
        bound = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
        for field in ("optimization", "unrolled_iteration_sites", "pattern_parameters"):
            check(f"{field}={record[field]}" in bound.splitlines(), "unbound " + field)
        check(record["unrolled_iteration_sites"] == ledger and
              record["pattern_parameters"] == "none;unroll-iterate-v1" and
              manifest["schedule"] == "unroll-iterate-v1", "wrong literal schedule")
    elif spatial:
        spatial_iterate.ledger(bundle, sites, record, manifest)
    else:
        check("unrolled_iteration_sites" not in record and "schedule" not in manifest,
              "unsolicited specialization")
    if not carrying:
        check(carry.KEY not in record, "unexpected carried reduction")
    tags = {(int(recipe.split("_")[0]) & 255, bool(int(recipe.split("_")[0]) >> 16))
            for recipe in sites.values()}
    loops = (bundle / "tensor.ll.scheduled.mlir").read_text()
    ir = (bundle / "tensor.ll").read_text()
    linked_ir = (bundle / "math.ll").read_text()
    check(not re.search(r"\b(fast|reassoc|contract|afn|arcp|nsz|nnan|ninf)\b", ir),
          "relaxed numerical permissions")
    if unrolled or spatial or streamed:
        for module in ir, linked_ir:
            unroll_iterate.dispatch(module, sites, other)
    for recipe in set(expected.values()):
        symbol = "__mdsl_tensor_body_" + recipe
        fn = re.search("func.func @" + symbol + r"\(.*?\n  \}", loops, re.S)
        if "_u" in recipe:
            unroll_iterate.recipe_flow(fn, bundle, recipe, symbol, ir, linked_ir)
            continue
        if int(recipe.split("_")[0]) & 255 in (30, 31):
            iterate_contract.flow(fn, bundle, recipe, symbol, ir, linked_ir, carrying=carrying or sliced)
            if sliced:
                iterate_contract.slice_order(fn[0], recipe)
            continue
        if int(recipe.split("_")[0]) & 255 == 29:
            if spatial:
                spatial_iterate.flow(fn, recipe, symbol, (ir, linked_ir), verify_carry)
            else:
                tensor_flow(fn, bundle, recipe, symbol, ir, linked_ir)
            continue
        check(fn and "scf.for" in fn[0] and "iter_args" in fn[0] and "scf.yield" in fn[0] and
              not re.search(r"(?:call|memref|alloc|fastmath)", fn[0]), "not a pure loop: " + recipe)
        for module in (ir, linked_ir):
            ordered_flow(module, symbol, recipe)
    soname = record["candidate_soname"]
    needed = b1.needed(exe)
    if library:
        shared_record = b1.fields(bundle / "shared-region.manifest")
        def exports(path):
            return {tuple(row.split()[1:]) for row in
                    b1.cmd(["nm", "-D", "--defined-only", path]).splitlines()}

        # Compare link-visible names and kinds; the candidate has private
        # Session/Value symbols which the issued library must not re-export.
        owners = {(kind, name) for kind, name in exports(bundle / soname)
                  if re.match(r"_ZNK?7matcore4mdsl(6Result|11Observation)", name) or
                  name == "_ZN7matcore5mdslc7runtime14closed_host_v17messageENS2_4CodeE"}
        public = exports(exe)
        check(shared_record["soname"] == exe.name and
              shared_record["library_sha256"] == b1.sha(exe) and
              shared_record["source_candidate_sha256"] == record["dso_sha256"] and
              shared_record["authority"] == "inspection_only_never_imported" and
              len(owners) == 22 and public == owners | {("T", shared_record["entry"])},
              "wrong region library identity or public surface")
        check(not any(n.startswith("libmdslc-") for n in needed) and b1.STOCK not in needed,
              "shared recurrence still imports a candidate DSO")
        # Inspect local symbols too: hidden C++ steps are not generated math.
        symbols = b1.cmd(["nm", "--defined-only", exe])
        check(not re.search(STEP_SYMBOL, symbols), "retired step left in shared object")
    else:
        check([n for n in needed if n.startswith("libmdslc-pattern-")] == [soname] and
              b1.STOCK not in needed, "wrong candidate")
    host = b1.calls(b1.objdump(exe))
    entry = [n for n in host if n.startswith(f"_Z{len(region)}{region}") and "." not in n]
    if library:
        check(entry == [shared_record["entry"]], "linked region differs from issued entry")
    calls = b1.reachable(host, entry)
    check(len(entry) == 1 and not any(re.match(STEP_SYMBOL, n) for n in host),
          "missing entry or C++ step survived")
    disassembly = b1.objdump(exe if library else bundle / soname)
    linked = b1.calls(disassembly)
    leaf = "__matcore_strict_tensor_v2"
    for tag, adapter in (((28, False), "13strictIterate"), ((29, False), "19strictIterateTensor"),
                         ((29, True), "24strictIterateTensorField"),
                         ((31 if sliced else 30, True), "21strictIterateContract")):
        checked = [n.removesuffix("@plt") for n in calls if "SessionAbiV2" + adapter + "E" in n]
        check(len(checked) == int(tag in tags) and (not checked or leaf in b1.reachable(linked, checked)),
              "wrong checked route to generated dispatch: " + adapter)
    # Limit machine evidence to the issued leaf and its direct-call closure:
    # other kernels in the private candidate have separate contracts.
    selected = b1.reachable(linked, [leaf])
    owner, arithmetic = "", {}
    for line in disassembly.splitlines():
        header = re.fullmatch(r"[0-9a-f]+ <(.*)>:", line)
        if header:
            owner = header[1]
        elif owner in selected:
            check(not re.search(r"\bv?(?:fn?m(?:add|sub)|rcp)", line),
                  "unexpected contraction or reciprocal: " + line)
            if op := re.search(r"\bv?(add|mul|sub|div)ss\b", line):
                arithmetic.setdefault(owner, []).append(op[1])
    if spatial:
        spatial_iterate.packed(disassembly, selected, expected, sanitized)
    required = {op for recipe in expected.values() for op in re.findall(r"_(add|mul|sub|div)", recipe)}
    if (31 if sliced else 30, True) in tags:
        required.update(("mul", "add"))
    if rank_eight_sum:
        check("frontier=9 signature=2053" in (bundle / "tensor.ll.sites.txt").read_text().splitlines(),
              "rank-eight full sum missing")
        required.add("add")
    check({op for ops in arithmetic.values() for op in ops} == required, "wrong linked scalar arithmetic")
    # Require the linked pair for every study that actually contains
    # the two-op sequence. A division-only step must have no subtraction.
    if any(re.search(r"_div\d+_\d+_sub", recipe) for recipe in expected.values()):
        check(any(("div", "sub") in zip(ops, ops[1:]) for ops in arithmetic.values()),
              "no linked scalar division followed by subtraction in the same reachable function")
    if sanitized:
        targets = {s.removesuffix("@plt") for s in selected}
        check({"__asan_report_load4", "__asan_report_store4"} <= targets, "uninstrumented source leaf")
    if sdk and not library:
        loaded = b1.cmd(["ldd", exe])
        for dep, owner in ((soname, bundle), ("libmatcore_runtime.so.0", sdk)):
            found = re.search(r"^\s*" + re.escape(dep) + r" => (.+?) \(0x", loaded, re.M)
            check(found and Path(found[1]).resolve(strict=True).is_relative_to(owner), "wrong " + dep)
    return bundle, record, stages


def shared_caller(lib, caller, sdk, expected, sanitized, *, region, stdout, fp_mode="-fno-fast-math",
                  spatial=False, other=None, sliced=False, streamed=False):
    receipt = artifacts(lib, sdk, expected, sanitized, library=True, region=region, spatial=spatial, other=other,
                        sliced=sliced, streamed=streamed)
    root = lib.parent
    obj, app = root / "caller.o", root / "separate"
    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
             fp_mode, "-ffp-contract=off", "-I", include]
    if sanitized:
        clang.append("-fsanitize=address,undefined")
    b1.cmd([*clang, "-c", caller, "-o", obj])
    b1.cmd([*clang, obj, lib, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
    check(lib.name in b1.needed(app), "caller did not link " + lib.name)
    shared.check_owners(app, sdk, [lib])
    check(b1.cmd([app]) == stdout, f"{region} separate caller oracle did not finish")
    return receipt


def issue_fixture(driver, root, sdk, expected, sanitized, name, parameters):
    # Keep the same source line numbers for failure_location and use the
    # same independent oracle as the executable, now in a separate TU.
    example = (scalar.HERE / (name + ".mdsl")).read_text()
    producer, oracle = example.split("// APPEND_ORACLE")
    header = root / "pipeline.h"
    header.write_text(f"""#pragma once
#include <matcore/region.h>
namespace m = matcore::mdsl;
using S = m::tensor_view<float,0>;
using m::Shape;
m::Result pipeline({parameters}) noexcept;
""")
    producer = producer.replace("#include <matcore/region.h>", '#include "pipeline.h"', 1)
    source, lib = root / "library.mdsl", root / "librecurrence.so"
    source.write_text(producer)
    issue = [driver, source, *scalar.FLAGS, "--shared-region", "-o"]
    b1.cmd([*issue, lib])
    caller = root / "caller.cpp"
    caller.write_text('#include "pipeline.h"\n' + (scalar.HERE / "strict_oracle.h").read_text() + oracle)
    shared_caller(lib, caller, sdk, expected, sanitized, region="pipeline",
                  stdout=name.replace("_", " ") + " passed\n")
    return source, producer, issue, header


def shared_recurrence(driver, root, sdk, cases, sanitized):
    source, producer, issue, header = issue_fixture(
        driver, root, sdk, cases["iterate"], sanitized, "iterate", "S,S,S,S,S,S,Shape,Shape,Shape")

    if sdk:
        # The same packed gain body must survive a checkpoint, then feed
        # an unchanged ordered sum. Compile the actual example as two TUs.
        example = scalar.HERE.parents[1] / "examples" / "iterate_exposure"
        lib = root / "exposure" / "libexposure.so"
        lib.parent.mkdir()
        b1.cmd([driver, example / "exposure.mdsl", "--region", "exposure", *scalar.FLAGS[2:],
                "--optimization", "vectorize-iterate", "--shared-region", "-o", lib])
        gain = "1309_mul1_2_add1_3"
        shared_caller(lib, example / "main.cpp", sdk, {2: gain, 5: gain}, sanitized, spatial=True,
                      other={6: "33555718"}, region="exposure", stdout="PASS: exposure\n", fp_mode="-ffp-model=strict")
        grid = root / "tensor"
        grid.mkdir()
        issue_fixture(driver, grid, sdk, cases["iterate_tensor"], sanitized, "iterate_tensor",
                      "m::tensor_view<float,3>,S,m::tensor_view<float,3>,m::tensor_view<float,3>,"
                      "Shape,Shape,Shape,Shape,Shape,Shape")
        division = root / "division"
        division.mkdir()
        issue_fixture(driver, division, sdk, cases["iterate_division"], sanitized,
                      "iterate_division", "S,S,Shape,Shape,Shape")
        # Compile the published example unchanged, with its own declaration
        # header and oracle. Both dynamic sites use the same Newton step.
        example = scalar.HERE.parents[1] / "examples" / "iterate_library"
        lib = root / "reciprocal" / "libreciprocal.so"
        lib.parent.mkdir()
        region = "refine_reciprocal"
        b1.cmd([driver, example / "model.mdsl", "--region", region, *scalar.FLAGS[2:],
                "--shared-region", "-o", lib])
        step = "28_add1_1_mul2_1_mul4_1_add3_5"
        shared_caller(lib, example / "caller.cpp", sdk, {3: step, 6: step}, sanitized,
                      region=region, stdout="PASS: reciprocal refinement\n", fp_mode="-ffp-model=strict")
        return

    output = root / "librefused.so"
    # The used attribute prevents Clang from dropping an unrelated internal
    # function before the shared-producer check can see it.
    for extra, why in (
            ("[[gnu::used]] static float unrelated(float x,float) noexcept {return x;}", "other functions"),
            ("[[gnu::weak]] int other() {return 1;}", "other functions"),
            ("int external_data = 42;", "additional globals"),
            ("int load(); int value = load();", "other functions"),
            ("auto escaped = &affine;", "iterate step reference escapes"),
            ('asm(".text");', "one ordinary external source definition")):
        source.write_text(producer + "\n" + extra + "\n")
        b1.cmd([*issue, output], refuse=why)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "invalid library producer published an artifact")
    source.write_text(producer)
    header.write_text(header.read_text().replace("m::Result pipeline", "int pipeline"))
    b1.cmd([*issue, output], refuse="(?i)(return type|overload|conflict|source|declaration)")
    check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
          "conflicting declaration published a library")


def refusals(driver, root):
    source = root / "producer.mdsl"
    source.write_text((scalar.HERE / "iterate.mdsl").read_text().split("// APPEND_ORACLE")[0])
    for suffix, flags, diagnostic in (
            ("default", ["--region", "pipeline"], "iterate requires --pipeline mlir-native"),
            ("optimized", [*scalar.FLAGS, "--native-shims", "optimized"], "baseline private shims"),
            ("carry", [*scalar.FLAGS, "--optimization", "carry-reductions"], "iterate currently requires"),
            ("retire", [*scalar.FLAGS, "--retire-temporaries"], "iterate does not admit")):
        output = root / ("librefuse" + suffix)
        b1.cmd([driver, source, *flags, "-o", output], refuse=diagnostic)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "refused iteration published an artifact")

    # The charge seed is used after publication of the scalar leak. Even a
    # valid, unrelated loan cannot qualify the iterative plan in its place.
    mixed = (scalar.HERE / "iterate_mixed.mdsl").read_text().partition("// APPEND_ORACLE")[0]
    extra = ("auto again = m::read(X, a, b, c, d, e, f, g, h);\n  "
             "auto aux = m::sum(again, m::Numerics::strict_f32);\n  ")
    for suffix, insert, diagnostic in (
            ("stale", "", "requires a read-only general tensor input"),
            ("unrelated", extra, "requires an eligible dense seed")):
        probe = root / (suffix + ".mdsl")
        probe.write_text(mixed.replace("auto total =", insert + "auto total ="))
        output = root / ("bad-seed-" + suffix)
        b1.cmd([driver, probe, *scalar.FLAGS, "--borrow-inputs", "-o", output], refuse=diagnostic)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "iterative plan without a borrowed seed escaped")


def main():
    # A non-recurrence before an iterate must not hide a frontier collision.
    try:
        recurrences(["frontier=2 signature=2053", "frontier=2 signature=28_mul1_2"])
    except RuntimeError as error:
        check(str(error) == "duplicate or malformed recipe", "wrong site diagnostic")
    else:
        raise RuntimeError("shared frontier accepted across recipes")
    driver, root, sdk = scalar.producer("iterate")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    sq, affine = "28_mul1_1_add3_2", "28_mul1_2_add3_2"
    newton = "797_mul1_1_sub3_2_add1_1_div4_5_sub1_6"
    cases = {"iterate_tensor": {3: newton, 7: newton, 10: newton},
             "iterate_mixed": {3: "28_mul1_2_sub1_3", 6: "2077_mul1_2_sub1_3"},
             "iterate": {3: sq, 7: sq, 10: affine, 13: sq, 16: affine},
             "iterate_unseen": {7: "28_mul1_1_mul2_1_mul3_4_add1_5"},
             "iterate_division": {3: "28_div2_1_sub1_3", 6: "28_div1_2_sub3_2", 9: "28_div2_1_sub1_3"}}
    for name, expected in cases.items():
        src = root / (name + ".mdsl")
        exe = root / name
        source = (scalar.HERE / src.name).read_text()
        check(source.count("// APPEND_ORACLE") == 1, "missing oracle")
        src.write_text(source.replace("// APPEND_ORACLE", (scalar.HERE / "strict_oracle.h").read_text()))
        b1.cmd([driver, src, *scalar.FLAGS, "-o", exe])
        check(b1.cmd([exe]) == name.replace("_", " ") + " passed\n", "source oracle did not complete")
        artifacts(exe, sdk, expected, sanitized, rank_eight_sum=name == "iterate_mixed")
    total = scalar.HERE.parents[1] / "examples" / "experimental" / "iterate_total.mdsl"
    exe = root / "iterate_total"
    b1.cmd([driver, total, *scalar.FLAGS, "-o", exe])
    check(b1.cmd([exe]) == "total = 2\n", "rank-four sum and recurrence failed")
    artifacts(exe, sdk, {3: "28_mul1_2_add1_3"}, sanitized)
    base, spatial, expected = rank_sweep(driver, root, sdk, sanitized, artifacts)
    artifacts(spatial, sdk, expected, sanitized, spatial=True)
    spatial_iterate.compare(driver, root, sdk, base, spatial, expected)
    shared_recurrence(driver, root, sdk, cases, sanitized)
    unroll_iterate.exercise(driver, root, sdk, sanitized, artifacts)
    iterate_loans.exercise(driver, root, sdk, sanitized)
    field = iterate_field_user.exercise(driver, root, sdk, sanitized)
    screen = "197405_mul1_2_sub2_3_add1_4"
    artifacts(field, sdk, dict.fromkeys((2, 6, 7, 11), screen), sanitized, library=bool(sdk))
    iterate_field_ranks.exercise(driver, root, sdk, sanitized, artifacts)
    iterate_contract.transport(driver, root, sdk, sanitized, artifacts)
    iterate_contract.sweep(driver, root, sdk, sanitized, artifacts)
    iterate_contract.compose(driver, root, sdk, sanitized, artifacts)
    if not sdk:
        refusals(driver, root)
        # Zero-step results can retain another owner of the same storage.
        # Last syntactic use does not prove unique ownership.
        consume = root / "bad-consume"
        b1.cmd([driver, root / "iterate_tensor.mdsl", *scalar.FLAGS, *reuse.OPT, "-o", consume],
               refuse="iterate currently requires")
        check(not consume.exists() and not Path(str(consume) + ".mdslc-private").exists(),
              "consuming recurrence published an artifact")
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
