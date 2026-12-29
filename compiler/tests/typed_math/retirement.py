#!/usr/bin/env python3
"""Independent physical lifetimes, success-edge operands and measured payload peaks."""
from pathlib import Path
import re

import scalar
import iterate
import map_sum
import reuse

b1 = scalar.b1
check = b1.require
FLAG = "--retire-temporaries"
RESET = "__mdsl_native_retire_v1"
SOURCE = scalar.HERE / "retirement.mdsl"


def control_edges(exe, record, count, expected, *, shared=False, late_loan=False):
    bundle = Path(str(exe) + ".mdslc-private")
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    key = "retired_tensor_handles"
    if expected:
        check(record.get(key) == expected and f"{key}={expected}" in prefix.splitlines(),
              f"unbound or wrong retirement schedule: {record.get(key)} != {expected}")
    else:
        check(key not in record, "default acquired a retirement policy")
    stages = {record[f"stage_{i}_name"]: record[f"stage_{i}_sha256"]
              for i in range(int(record["stage_count"]))}
    required = ("region.control.ll", "region.executable.mlir", "tensor.ll.sites.txt")
    if late_loan:
        required += ("tensor.ll", "math.ll")
    for name in required:
        check(stages[name] == b1.sha(bundle / name), "stale " + name)
    check(record["object_sha256"] == b1.sha(bundle / "math.o"), "stale math object")

    # Each checked operation branches to its success block or the sticky
    # exit. Recover each handle from that block's PHI, not the plan or a
    # guessed stack-slot number. Include dead producers and repeated uses.
    ir = (bundle / "region.control.ll").read_text()
    graph = (bundle / "region.executable.mlir").read_text()
    edges = re.findall(r"br i1 %[\w.$-]+, label %([\w.$-]+), label %([\w.$-]+)", ir)
    blocks = dict(re.findall(r"^([\w.$-]+):[^\n]*\n((?:[ \t]+[^\n]*\n)+)", ir, re.M))
    check(len(edges) == graph.count("cf.cond_br ") == count and len(set(edges)) == count and
          len({bad for _, bad in edges}) == 1 and blocks[edges[0][1]].strip() == "ret void",
          "wrong checked edges or sticky exit")
    issued, actual = {}, []
    for frontier, (ok, _) in enumerate(edges, 1):
        block = blocks[ok]
        for value in re.findall(r"(%[\w.$-]+) = phi ptr ", block):
            issued[value] = frontier
        for value in re.findall(r"call void @" + RESET + r"\(ptr (%[\w.$-]+)\)", block):
            check(value in issued, "retired a non-issued or scalar handle")
            actual.append(f"{frontier}:{issued[value]}")
    check(",".join(actual) == expected and
          ir.count("call void @" + RESET + "(") == graph.count("call @" + RESET + "(") == len(actual),
          f"{exe}: wrong physical success-edge releases: {actual}")

    host = b1.calls(b1.objdump(exe))
    entries = ([b1.fields(bundle / "shared-region.manifest")["entry"]] if shared else
               [n for n in host if n.startswith("_Z8pipeline") and "." not in n])
    reachable = b1.reachable(host, entries)
    check(len(entries) == 1 and (RESET in reachable) == bool(expected),
          "wrong retirement reachability from public entry")
    dso = record["candidate_soname"]
    check([n for n in b1.needed(exe) if n.startswith("libmdslc-pattern-")] == ([] if shared else [dso]),
          "wrong private dependency")
    if shared:
        exports = b1.cmd(["nm", "-D", "--defined-only", exe])
        check(RESET not in exports and "ValueAbiV2aSEO" not in exports,
              "private lifetime method leaked into the shared API")
    if expected:
        moves = [n.removesuffix("@plt") for n in b1.reachable(host, [RESET]) if "ValueAbiV2aSEO" in n]
        linked = host if shared else b1.calls(b1.objdump(bundle / dso))
        check(moves and all(n in linked for n in moves), "reset not connected to owning Value move assignment")
        if late_loan:
            check_late_loan(ir, graph, issued, host, reachable, linked)


def check_late_loan(ir, graph, issued, host, reachable, linked):
    # Rank-two less-than select: only its fourth tensor input is a loan.
    read = "__mdsl_native_borrow_rank2_v1"
    select = f"__mdsl_native_tensor_{15 | (2 << 8) | (2 << 16)}_borrow_8"
    typed = re.findall(r"\bcall @(__mdsl_native_\w*borrow\w*)\(", graph)
    calls = re.findall(r"\bcall (?:ptr|i32|void) @(__mdsl_native_\w*borrow\w*)\(([^)]*)\)", ir)
    check(typed == [read, select.replace("_tensor_", "_checked_tensor_")] and
          [name for name, _ in calls] == [read, select], "wrong mixed loan shims")
    args = calls[1][1].split(", ")
    check(calls[0][1].split(", ")[1] == "i64 10" and args[1] == "i64 13" and
          [issued.get(arg.removeprefix("ptr ")) for arg in args[2:-1]] == [11, 12, 1, 10],
          "expected f13 select(z, twice, x, late) with a loan from f10")
    for shim, method in ((read, "SessionAbiV26borrowE"), (select, "SessionAbiV218strictTensorInputsE")):
        targets = [n.removesuffix("@plt") for n in b1.reachable(host, [shim]) if method in n]
        check(shim in reachable and targets and all(n in linked for n in targets),
              "missing linked loan path from " + shim)
        if shim == select:
            check("__matcore_strict_tensor_v2" in b1.reachable(linked, targets),
                  "mixed select disconnected from the issued leaf")


def payloads(driver, root):
    # f4 never feeds another op. f3 is needed only for the deferred f10
    # dimensions. Both arms and the twice-used z survive to f13. The final
    # use of f14 at f17 falls through to normal scope cleanup.
    fresh = "4:4,6:5,8:2,9:8,10:3,11:9,13:1,13:10,13:11,14:12,14:13"
    # f8 becomes a guard: hold the original bias through f9. f11 and f14
    # transfer ownership, so neither moved-from slot gets reset again.
    composed = "4:4,6:5,9:2,10:3,13:1,13:10,13:11,14:12"
    identities, fresh_math = set(), set()
    for name, flags, expected, allocations, peak in (
        ("baseline", scalar.FLAGS, "", 13, 13),
        ("retired", [*scalar.FLAGS, FLAG], fresh, 13, 6),
        ("combined", [*reuse.COMPOSE, FLAG], composed, 10, 6),
    ):
        exe = root / name
        b1.cmd([driver, SOURCE, *flags, "-o", exe])
        result = b1.cmd([exe])
        check(result == f"matrix allocations={allocations} peak={peak}\n", f"{name}: unexpected {result}")
        print(name, result.strip(), flush=True)
        sites = dict.fromkeys((4, 5, 8, 9, 11, 12, 13, 14), "")
        combined = name == "combined"
        if combined:
            del sites[8]
            sites[11], sites[14] = "_self", "_lhs"
        record = reuse.inspect(exe, sites, projected=(8,) if combined else ())
        bundle = Path(str(exe) + ".mdslc-private")
        if combined:
            projected = 3 | (2 << 8) | (1 << 16) | (1 << 24) | (128 << 32)
            dense = (2 << 8) | (2 << 16)
            rows = (bundle / "tensor.ll.sites.txt").read_text().splitlines()
            check({f"frontier=9 signature={projected}", f"frontier=11 signature={dense | 2}_self",
                   f"frontier=14 signature={dense | 3}_lhs"} <= set(rows), "wrong combined signatures")
        else:
            fresh_math.add(b1.sha(bundle / "tensor.ll"))
        identities.add(record["binding_sha256"])
        control_edges(exe, record, 17, expected)
    check(len(fresh_math) == 1, "retiring handles changed the fresh tensor arithmetic")
    check(len(identities) == 3, "retirement requests collapsed into the same binding")


def mixed_payload(driver, root):
    # f6 invalidates earlier loans; f3 supplies deferred dimensions. Only
    # f10 can borrow. At f13 x, observation 1, z, twice and t are live.
    # The same host also faults requests 3, 5 and last (now 12) at f4/7/16.
    exe = root / "mixed"
    b1.cmd([driver, SOURCE, *scalar.FLAGS, "--optimization", "none", "--borrow-inputs", FLAG, "-o", exe])
    result = b1.cmd([exe])
    check(result == "matrix allocations=12 peak=5\n", f"mixed: unexpected {result}")
    print("mixed", result.strip(), flush=True)

    bundle = root / "mixed.mdslc-private"
    record = reuse.checked_binding(exe)
    retired = reuse.checked_binding(root / "retired")
    prefix = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0]
    key = "borrowed_tensor_reads"
    check(key not in retired and record.get(key) == "10:13" and f"{key}=10:13" in prefix.splitlines(),
          "expected only the late loan in the mixed binding")
    check(record["optimization"] == "none" and record["manifest_authority"] == "inspection_only_never_imported" and
          record["source_context_sha256"] == retired["source_context_sha256"] and
          all(record[k] != retired[k] for k in ("binding_sha256", "region_derivation_sha256")),
          "wrong mixed policy, source or derivation")
    for name in ("tensor.ll.sites.txt", "tensor.ll", "math.ll"):
        check(b1.sha(bundle / name) == b1.sha(root / "retired.mdslc-private" / name),
              "mixed policy changed fresh arithmetic: " + name)
    expected = "4:4,6:5,8:2,9:8,10:3,11:9,13:1,13:11,14:12,14:13"
    control_edges(exe, record, 17, expected, late_loan=True)


def mapped(driver, root, sdk):
    source = map_sum.oracle_source(root)
    exe = root / "mapped"
    b1.cmd([driver, source, FLAG, *map_sum.FLAGS, "-o", exe])
    check(b1.cmd([exe]) == "map sums passed\n", "fused reduction oracle")
    spec = map_sum.mapped
    record = map_sum.inspect(exe, {5: spec(3, 3, 1), 9: spec(3, 4, 0), 12: spec(3, 2, 2),
                                   15: spec(3, 1), 18: spec(3, 2)}, sdk)
    # Only three axis sums own tensor results. Two full sums return SSA
    # scalars; both original inputs are still read by the final reducer.
    control_edges(exe, record, 19, "6:5,10:9,13:12,18:1,18:2")
    lib = map_sum.shared(driver, root, sdk, extra=[FLAG])
    control_edges(lib, reuse.checked_binding(lib), 9, "8:1,8:2", shared=True)


def left_projection_loans(driver, root):
    # On a left-rooted run, materialization lets W and X borrow and lets the
    # grid die at the fold. Eliminating that grid must not silently revoke
    # either pre-existing request, even if the result is later published.
    source = root / "left-loans.mdsl"
    source.write_text(scalar.PRE + """using Mat=m::tensor_view<float,2>;
MATCORE_REGION m::Result pipeline(V W,Mat X,S Out) noexcept {
  auto w=m::read(W,2);
  auto x=m::read(X,2,3);
  auto grid=m::broadcast<0>(w,x,m::Numerics::strict_f32);
  auto diff=m::sub(grid,x,m::Numerics::strict_f32);
  auto total=m::sum(diff,m::Numerics::strict_f32);
  m::publish(total,Out);
  return m::complete();
}
int main() {
  float x[6]={1,2,3,4,5,6};
  auto r=pipeline({x,{2},2},{x,{2,3},6},{x+1,1,m::Access::read_write});
  return !(r.ok() && r.completed_frontier()==7 && r.completed_effect_frontier()==6 &&
           r.publication_count()==1 && x[0]==1 && x[1]==-12 && x[2]==3 && x[5]==6);
}
""")
    for name, borrow, early in (("owned", False, False), ("early", False, True),
                                ("loan", True, False), ("both", True, True)):
        exe = root / ("left-" + name)
        flags = (["--borrow-inputs"] if borrow else []) + ([FLAG] if early else [])
        b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "fuse-map-chain",
                *flags, "-o", exe])
        b1.cmd([exe])
        record = reuse.checked_binding(exe)
        check(record.get("borrowed_tensor_reads") == ("1:3,2:5" if borrow else None) and
              record.get("projected_broadcast_frontiers") == (None if borrow else "3"),
              "left broadcast displaced a loan or lost its projection")
        releases = "5:3" if borrow else "5:1,5:2"
        control_edges(exe, record, 6, releases if early else "")


def left_projection_liveness(driver, root):
    # The old chain request has a real handle to retire in each case.
    # Losing the left broadcast here would leave *no* early retirement:
    # first the small input, then the grid itself is the sole early death.
    for tail, frontier, early in ((False, 5, "3:1"), (True, 6, "5:3")):
        name = f"left{frontier}"
        source, exe = root / (name + ".mdsl"), root / name
        source.write_text(scalar.PRE + """using Mat=m::tensor_view<float,2>;
MATCORE_REGION m::Result pipeline(V W,Mat Y""" + (",Mat Tail" if tail else "") + """) noexcept {
  auto s=m::read(W,2);
  auto y=m::read(Y,2,3);
  auto grid=m::broadcast<0>(s,y,m::Numerics::strict_f32);
  auto p=m::sub(grid,y,m::Numerics::strict_f32);
  auto q=m::sum(p,m::Numerics::strict_f32);
""" + ("""  auto n=m::extent(s,0);
  auto k=m::cols(y);
  auto last=m::read(Tail,n,k);
""" if tail else "") + """  return m::complete();
}
int main() {
  float x[6]={1,2,3,4,5,6};
  Mat a{x,{2,3},6};
  auto r=pipeline({x,{2},6},a""" + (",a" if tail else "") + """);
  return !(r.ok() && !r.completed_effect_frontier() && r.completed_frontier()==""" + str(frontier + 1) + """);
}
""")
        b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "fuse-map-chain", FLAG, "-o", exe])
        b1.cmd([exe])
        record = reuse.checked_binding(exe)
        check("projected_broadcast_frontiers" not in record, "lost sole early retirement")
        control_edges(exe, record, frontier, early)


def mixed_state(driver, root, sdk):
    # The rate is itself a scalar recurrence. The sum at site 9 loads a
    # scalar result before dropping the last owning tensor slot.
    source = root / "iterate_mixed.mdsl"
    text = (scalar.HERE / source.name).read_text()
    source.write_text(text.replace("// APPEND_ORACLE", (scalar.HERE / "strict_oracle.h").read_text()))
    exe = root / "mixed-lifetime"
    b1.cmd([driver, source, *scalar.FLAGS, FLAG, "-o", exe])
    check(b1.cmd([exe]) == "iterate mixed passed\n", "mixed time oracle failed")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    iterate.artifacts(exe, sdk, {3: "28_mul1_2_sub1_3", 6: "2077_mul1_2_sub1_3"},
                      sanitized, rank_eight_sum=True)
    control_edges(exe, reuse.checked_binding(exe), 11, "6:1,9:6")


def exposed_state(driver, root, sdk):
    # The observation must survive both checkpoint reuse and early
    # retirement. The second call can fail after the observation. It can
    # also return the same backing through a different owning handle.
    source = scalar.HERE.parents[1] / "examples" / "iterate_exposure"
    work = root / "exposure"
    work.mkdir()
    producer = reuse.comparison_source(work, "exposure.mdsl")
    for name in ("api.h", producer.name, "main.cpp"):
        (producer.parent / name).write_bytes((source / name).read_bytes())
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    entry = [driver, producer, "--region", "exposure", *scalar.FLAGS[2:], "--shared-region"]
    step = "1309_mul1_2_add1_3"
    runs = []
    for mode, flags, expected in (("standard", [], ""), ("retire", [FLAG], "2:1,5:2,6:5")):
        dest = work / mode
        dest.mkdir()
        lib = dest / "libexposure.so"
        b1.cmd([*entry, *flags, "-o", lib])
        iterate.shared_caller(lib, producer.parent / "main.cpp", sdk, {2: step, 5: step}, sanitized,
                              region="exposure", stdout="PASS: exposure\n", fp_mode="-ffp-model=strict")
        record = reuse.checked_binding(lib)
        control_edges(lib, record, 7, expected, shared=True)
        runs.append((record, Path(str(lib) + ".mdslc-private")))
    (standard, before), (retired, after) = runs
    check(standard["source_context_sha256"] == retired["source_context_sha256"] and
          all(standard[k] != retired[k] for k in ("binding_sha256", "region_derivation_sha256")),
          "retirement changed the input identity or failed to bind a new route")
    for name in ("tensor.ll", "tensor.ll.manifest", "tensor.ll.sites.txt",
                 "tensor.ll.structured.mlir", "tensor.ll.scheduled.mlir"):
        check(b1.sha(before / name) == b1.sha(after / name), "retirement changed math: " + name)
    # Both time steps have the same body. Only the first starts at a read.
    from borrow_inputs import check_loans
    loan = work / "libexposure.so"
    b1.cmd([*entry, "--borrow-inputs", "-o", loan])
    iterate.shared_caller(loan, producer.parent / "main.cpp", sdk, {2: step, 5: step}, sanitized,
                          region="exposure", stdout="PASS: exposure\n", fp_mode="-ffp-model=strict")
    spec = ("1:2", {1: 5}, {2: 1}, 8)
    owned = check_loans(work / "standard/libexposure.so", None, *spec, library=True)
    check_loans(loan, owned, *spec, library=True)
    output = work / "no-combination.so"
    b1.cmd([*entry, "--borrow-inputs", FLAG, "-o", output], refuse="iterate does not admit")
    check(not output.exists() and not Path(str(output) + ".mdslc-private").exists(),
          "combined lifetime policy accepted or left artifacts")


def main():
    driver, root, sdk = scalar.producer("retirement")
    out = root / "refused"
    for args in (["--region", "pipeline", "--pipeline", "hybrid", "--candidate", "generated-strict"],
                 [*scalar.FLAGS, "-c"], [*scalar.FLAGS, "--native-shims", "optimized"],
                 [*scalar.FLAGS, "--gemm-output-tiles", "2,3"], [*scalar.FLAGS, FLAG]):
        b1.cmd([driver, SOURCE, *args, FLAG, "-o", out], refuse="retire-temporaries")
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(),
              "refused retirement request published output")
    # A last operation has no remaining caller work before ordinary cleanup.
    # Both controls execute without the flag, so admission failures cannot
    # masquerade as lifetime refusals.
    for rank, why in ((1, "requires general tensor math"), (4, "requires a private tensor")):
        source = root / f"rank{rank}.mdsl"
        dims = ",".join(["1"] * rank)
        source.write_text(f"""#include <matcore/region.h>
namespace m=matcore::mdsl;
MATCORE_REGION m::Result pipeline(m::tensor_view<float,{rank}> X) noexcept {{
  auto x=m::read(X,{dims});
  auto a=m::sum(x,m::Numerics::strict_f32);
  return m::complete();
}}
int main() {{ float x=1; return !pipeline({{&x,{{{dims}}},1}}); }}
""")
        control = root / f"control{rank}"
        b1.cmd([driver, source, *scalar.FLAGS, "-o", control])
        b1.cmd([control])
        b1.cmd([driver, source, *scalar.FLAGS, FLAG, "-o", out], refuse="--retire-temporaries " + why)
        check(not out.exists() and not Path(str(out) + ".mdslc-private").exists(),
              "published an unsupported policy")
    left_projection_liveness(driver, root)
    left_projection_loans(driver, root)
    payloads(driver, root)
    mixed_payload(driver, root)
    mapped(driver, root, sdk)
    exposed_state(driver, root, sdk)
    mixed_state(driver, root, sdk)
    print("Success-edge tensor retirement passed")


if __name__ == "__main__":
    main()
