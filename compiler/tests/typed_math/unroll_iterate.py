"""Private dispatch and dataflow checks for the literal iteration schedule."""
import os
from pathlib import Path
import re

import reuse
import scalar

b1 = scalar.b1
check = b1.require
OPT = ["--optimization", "unroll-iterate"]


def whole_dispatch(blocks, start, key):
    # A count-bearing contraction branches before accessing optional scratch.
    read = re.fullmatch(
        r"  (%\d+) = load i64, ptr %6, align 4\n"
        r"  (%\d+) = icmp eq i64 \1, 1\n"
        r"  (%\d+) = icmp eq ptr %8, null\n"
        r"  (%\d+) = icmp eq i1 \2, \3\n"
        r"  (%\d+) = icmp sgt i64 \1, 0\n"
        r"  (%\d+) = and i1 \4, \5\n"
        r"  br i1 \6, label %(\w+), label %invalid\n", blocks[start])
    check(read, "missing trip count or single-trip guard")
    pick = re.fullmatch(rf"  br i1 {read[2]}, label %(\w+), label %(\w+)\n", blocks[read[7]])
    check(pick, "missing single-trip bypass")
    apply, scratch = blocks[pick[1]], blocks[pick[2]]
    spare = re.match(r"  (%\d+) = getelementptr ptr, ptr %8, i64 2\n  (%\d+) = load ptr, ptr \1,", scratch)
    check(spare and all(f"icmp ne ptr {spare[2]}, {p}\n" in scratch for p in ("null", "%2", "%3", "%4"))
          and scratch.endswith(f", label %{pick[1]}, label %invalid\n"), "unguarded spare")
    phi = re.match(rf"  (%\d+) = phi ptr \[ %4, %{read[7]} \], \[ {spare[2]}, %{pick[2]} \]\n", apply)
    calls = re.findall(r"  call void @(\w+)\(([^\n]+)\)", apply)
    check(phi and len(calls) == 1 and calls[0][0] == "__mdsl_tensor_body_" + key and
          f"ptr {phi[1]}, ptr {phi[1]}, i64 0," in calls[0][1] and
          calls[0][1].endswith("i64 " + read[1]), "wrong spare, count or transition target")


def dispatch(ir, sites, other=None):
    other = other or {}
    check(sites.keys().isdisjoint(other), "frontier collision")
    sites = {**sites, **other}
    table = re.search(r"^define i32 @__matcore_strict_tensor_v2\(.*?\n\}", ir, re.M | re.S)
    check(table, "no checked tensor dispatcher")
    blocks = dict(re.findall(r"^(\w+):[^\n]*\n((?:  [^\n]+\n)+)", table[0], re.M))
    cases = re.findall(r"i64 (\d+), label %(\w+)", blocks["entry"])
    check(len(cases) == len(sites) and {int(s) for s, _ in cases} == sites.keys() and
          blocks["invalid"].strip() == "ret i32 0", "wrong dispatch domain")
    for site, label in cases:
        key = sites[int(site)]
        tag = key.split("_")[0]
        slot = 5 if tag == "28" else 6
        if int(site) in other:
            edge = re.search(r"br i1 %\d+, label %(\w+), label %invalid\n$", blocks[label])
            check(edge and f"icmp eq i64 %1, {tag}\n" in blocks[label] and
                  f"@__mdsl_tensor_body_{key}(" in blocks[edge[1]], "wrong adjacent body")
            continue
        test = blocks[label]
        edge = re.search(r"br i1 %\d+, label %(\w+), label %invalid\n$", test)
        check(edge and f"icmp eq i64 %1, {tag}\n" in test and
              f"icmp ne ptr %{slot}, null" in test and
              not re.search(r"\b(load|store|call)\b", test), "unguarded access")
        if int(tag) & 255 in (30, 31):
            whole_dispatch(blocks, edge[1], key)
            continue
        if "_u" not in key:
            # A rank/type tag alone does not distinguish same-rank recurrences.
            apply = blocks[edge[1]]
            read = re.search(rf"  (%\d+) = load i64, ptr %{slot}, align 4\n", apply)
            check(read and len(re.findall(r"\bcall ", apply)) == 1 and
                  re.search(r"@__mdsl_tensor_body_" + key + r"\([^\n]+i64 " + read[1] + r"\)\n", apply),
                  "wrong generic body or runtime count")
            continue
        n = key.rsplit("_u", 1)[1]
        guard = re.fullmatch(rf"  (%\d+) = load i64, ptr %{slot}, align 4\n"
                             rf"  (%\d+) = icmp eq i64 \1, {n}\n"
                             r"  br i1 \2, label %(\w+), label %invalid\n", blocks[edge[1]])
        check(guard and f"@__mdsl_tensor_body_{key}(" in blocks[guard[3]] and
              f"i64 {guard[1]})" in blocks[guard[3]], "wrong count, edge or payload")


def recipe_flow(fn, bundle, recipe, symbol, ir, linked_ir):
    base, n = recipe.rsplit("_u", 1)
    rank, count = int(base.split("_")[0]) >> 8, int(n)
    source = (bundle / "tensor.ll.structured.mlir").read_text()
    original = re.search("func.func @" + symbol + r"\(.*?\n  \}", source, re.S)
    check(original and original[0].count("iter_args") == 1 and
          original[0].count("scf.for ") == 1 and fn and
          fn[0].count("scf.for ") == rank and "iter_args" not in fn[0] and
          not re.search("alloc|call|fastmath", fn[0]), "time vs space loop mismatch")
    step = re.findall(r"_(add|sub|mul|div)(\d+)_(\d+)", base)
    check(step and re.findall(r"arith\.(\w+)f ", fn[0]) == [op for op, _, _ in step] * count,
          "wrong ordered schedule")


    for module in ir, linked_ir:
        body = re.search(r"^define internal (?:float|void) @" + symbol + r"\(.*?\n\}",
                         module, re.M | re.S)
        check(body and module.count("@" + symbol + "(") == 2 and
              "phi float" not in body[0] and " call " not in body[0], "wrong unrolled definition")
        params = re.findall(r"float (%\d+)", body[0].splitlines()[0])
        if rank:
            invariant, = params
            state, = re.findall(r"(%\d+) = load float,", body[0])
            dest, = re.findall(r"store float (%\d+),", body[0])
        else:
            state, invariant = params
            dest, = re.findall(r"ret float (%\d+)", body[0])
        ops = re.findall(r"(%\d+) = f(\w+) float (%\d+), (%\d+)", body[0])
        check(len(ops) == count * len(step), "wrong number of rounded operations")
        for i in range(count):
            values = [None, state, invariant]
            for j, (op, lhs, rhs) in enumerate(step):
                result, code, a, b = ops[i * len(step) + j]
                check((code, a, b) == (op, values[int(lhs)], values[int(rhs)]),
                      "operand or temporal dependency changed: " + recipe)
                values.append(result)
            state = values[-1]
        check(state == dest, "unrolled yield does not reach output")


def exercise(driver, root, sdk, sanitized, artifacts):
    source = reuse.comparison_source(root, "iterate_literals.mdsl")
    source.write_text((scalar.HERE / source.name).read_text().replace(
        '#include "strict_oracle.h"', (scalar.HERE / "strict_oracle.h").read_text()))
    base = {f: f"{28 if i == 0 else 541}_sub2_1_mul1_3_add1_4"
            for first in (2, 9, 11, 13, 15, 21) for i, f in enumerate((first, first + 1))}
    trips = {2: 1, 3: 1, 9: 3, 10: 3, 11: 8, 12: 8}
    identities = []
    for policy, chosen in (("loop", {}), ("unrolled", trips)):
        exe = root / policy
        b1.cmd([driver, source, *scalar.FLAGS, *(OPT if chosen else []), "-o", exe])
        expected = {s: name + (f"_u{chosen[s]}" if s in chosen else "") for s, name in base.items()}
        artifacts(exe, sdk, expected, sanitized, unrolled=chosen)
        check(b1.cmd([exe]) == "iterate literals passed\n", "nonlinear recurrence oracle failed")
        record = b1.fields(Path(str(exe) + ".mdslc-private") / "source-pattern.manifest")
        identities.append(record)
    check(identities[0]["source_context_sha256"] == identities[1]["source_context_sha256"],
          "source-context drift between schedules")
    for key in ("binding_sha256", "object_sha256", "dso_sha256", "region_derivation_sha256"):
        check(identities[0][key] != identities[1][key], "specialization identity collision: " + key)

    # The first seed is used again at zero trips after publication.
    # Only the fresh read at f8 can feed an expanded borrowed step.
    from borrow_inputs import check_loans
    loan = root / "borrowed-literals"
    b1.cmd([driver, source, *scalar.FLAGS, *OPT, "--borrow-inputs", "-o", loan])
    check(b1.cmd([loan]) == "iterate literals passed\n", "borrowed expanded step failed")
    spec = ("8:10", {8: 2}, {10: 1}, 27)
    owned = check_loans(root / "unrolled", None, *spec, library=False)
    record, _ = check_loans(loan, owned, *spec, library=False)
    check(record["unrolled_iteration_sites"] == owned[0]["unrolled_iteration_sites"], "wrong borrowed trips")
    if sdk:
        return
    probe_driver(driver, root, sanitized, artifacts)
    for suffix, option, diagnosis in (
            ("dead", [], "unroll-iterate requires a literal step count"),
            ("lifetime", ["--retire-temporaries"], "unroll-iterate cannot retire temporaries")):
        output = root / ("bad-unroll-" + suffix)
        candidate = root / "ineligible.mdsl"
        candidate.write_text(source.read_text().replace("m::iterate(1,", "m::iterate(9,").replace(
            "m::iterate(3,", "m::iterate(0,").replace("m::iterate(8,", "m::iterate(9,"))
        b1.cmd([driver, source if option else candidate, *scalar.FLAGS, *OPT, *option, "-o", output],
               refuse=diagnosis)
        check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
              "non-applicable schedule produced output")


def probe_driver(driver, root, sanitized, artifacts):
    # Isolated test link of the *issued* tensor leaf. No compiler IR import.
    source = root / "private.mdsl"
    lib = root / "libdispatch.so"
    body = """#include <matcore/region.h>
namespace m = matcore::mdsl;
using Grid = m::tensor_view<float,3>;
using Cell = m::tensor_view<float,0>;

static float step(float s, float c) noexcept {
  auto p = m::mul(s, c, m::Numerics::strict_f32);
  return m::add(p, c, m::Numerics::strict_f32);
}

MATCORE_REGION m::Result pipeline(Grid X, Grid Y, Cell Z, float x, float c,
                                 m::Shape a, m::Shape b, m::Shape d) noexcept {
  auto grid = m::read(X, a, b, d);
"""
    trips, sites = {}, {}
    for name, initial, tag in (("s", "x", 28), ("g", "grid", 797)):
        for i in range(1, 9):
            prior = f"{name}{i - 1}" if i > 1 else initial
            body += f"  auto {name}{i} = m::iterate({i}, {prior}, step, c);\n"
            site = len(trips) + 2
            trips[site], sites[site] = i, f"{tag}_mul1_2_add3_2_u{i}"
    source.write_text(body + "  m::publish(s8,Z); m::publish(g8,Y); return m::complete();\n}\n")
    b1.cmd([driver, source, *scalar.FLAGS, *OPT, "--shared-region", "-o", lib])
    artifacts(lib, None, sites, sanitized, library=True, unrolled=trips)
    llvm = Path(str(lib) + ".mdslc-private") / "tensor.ll"
    app = root / "dispatch"
    clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
             "-fno-fast-math", "-ffp-contract=off"]
    if sanitized:
        clang.append("-fsanitize=address,undefined")
    b1.cmd([*clang, scalar.HERE / "iterate_dispatch.cpp", llvm, "-o", app])
    check(b1.cmd([app]) == "iterate dispatch passed\n", "private dispatch oracle failed")
