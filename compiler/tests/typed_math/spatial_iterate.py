"""Check the carried vector and scalar residual on the actual issued path."""
from pathlib import Path
import re

import scalar
from unroll_iterate import dispatch

b1 = scalar.b1
check = b1.require


def dense(recipe):
    return int(recipe.split("_")[0]) & 255 == 29


def ledger(bundle, sites, record, manifest):
    wanted = ",".join(str(f) for f in sorted(sites) if dense(sites[f]))
    check(wanted and record["vectorized_iteration_sites"] == wanted and
          "unrolled_iteration_sites" not in record and manifest["schedule"] == "vectorize-iterate-x4-v1" and
          record["pattern_parameters"] == "none;" + manifest["schedule"], "wrong coordinate schedule")
    bound = (bundle / "source-pattern.manifest").read_text().partition("\nbinding_sha256=")[0].splitlines()
    for field in ("optimization", "vectorized_iteration_sites", "pattern_parameters"):
        check(f"{field}={record[field]}" in bound, "unbound " + field)


def compare(driver, root, sdk, base, spatial, expected):
    old, new = (Path(str(f) + ".mdslc-private") for f in (base, spatial))
    a, b = (b1.fields(d / "source-pattern.manifest") for d in (old, new))
    check(a["source_context_sha256"] == b["source_context_sha256"], "changed program")
    for name in ("tensor.ll.sites.txt", "tensor.ll.structured.mlir", "region.executable.mlir"):
        check((old / name).read_bytes() == (new / name).read_bytes(), "changed source or graph: " + name)
    for key in ("binding_sha256", "object_sha256", "dso_sha256", "region_derivation_sha256"):
        check(a[key] != b[key], "missing spatial specialization: " + key)
    # Swap two labels with identical ABI and rank. Counts and the set of
    # called functions are unchanged; the mathematical roles are not.
    ir = (new / "tensor.ll").read_text()
    target = re.findall(r"^    i64 (6|9), label %(\w+)$", ir, re.M)
    labels = dict(target)
    check(len(target) == len(labels) == 2 and labels["6"] != labels["9"], "missing distinct rank-two cases")
    mutation = re.sub(r"^    i64 (6|9), label %\w+$",
                      lambda m: f'    i64 {m[1]}, label %{labels["9" if m[1] == "6" else "6"]}', ir, flags=re.M)
    try:
        dispatch(mutation, expected)
    except RuntimeError as error:
        check(str(error) == "wrong generic body or runtime count", "wrong dispatch rejection")
    else:
        raise RuntimeError("swapped dense iteration sites accepted")
    # The rank-two seed crosses a publication. Only the other ranks
    # have a single eligible read, immediately followed by the lift.
    from borrow_inputs import check_loans
    ranks = {1: 1, **{4*r: r for r in range(3, 9)}}
    masks = {i + 1: 1 for i in ranks}
    coverage = ",".join(f"{i}:{i+1}" for i in ranks)
    owned = check_loans(spatial, None, coverage, ranks, masks, 46, library=False)
    seed = spatial.parent / "borrowed-sweep"
    source = base.parent / "inputs/iterate_ranks.mdsl"
    b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "vectorize-iterate", "--borrow-inputs", "-o", seed])
    check(b1.cmd([seed]) == "iterate ranks passed\n", "borrowed rank sweep failed")
    record, _ = check_loans(seed, owned, coverage, ranks, masks, 46, library=False)
    check(record["vectorized_iteration_sites"] == b["vectorized_iteration_sites"], "changed packed sites")
    if sdk:
        return
    for name, file, flags, diagnostic in (
        ("scalar", "iterate", [], "vectorize-iterate requires at least one dense iteration"),
        ("retire", "iterate_ranks", ["--retire-temporaries"], "vectorize-iterate cannot retire temporaries"),
        ("borrow-retire", "iterate_ranks", ["--borrow-inputs", "--retire-temporaries"],
             "vectorize-iterate cannot retire temporaries"),
    ):
        target = root / ("bad-spatial-" + name)
        source = root if name == "scalar" else base.parent / "inputs"
        b1.cmd([driver, source / (file + ".mdsl"), *scalar.FLAGS, "--optimization", "vectorize-iterate",
                *flags, "-o", target], refuse=diagnostic)
        check(not target.exists() and not Path(str(target) + ".mdslc-private").exists(), "published " + name)


def packed(disassembly, selected, sites, sanitized):
    owner, seen = "", set()
    for line in disassembly.splitlines():
        header = re.fullmatch(r"[0-9a-f]+ <(.*)>:", line)
        if header:
            owner = header[1]
        elif owner in selected and (op := re.search(r"\bv?(add|mul|sub|div)ps\b", line)):
            seen.add(op[1])
    check(seen == {op for name in sites.values() if dense(name) for op in re.findall(r"_(add|mul|sub|div)", name)},
          "not all required arithmetic reached the packed execution path")
    if sanitized:
        targets = {s.removesuffix("@plt") for s in selected}
        check({"__asan_report_load_n", "__asan_report_store_n"} <= targets, "uninstrumented packed path")


def flow(fn, recipe, symbol, modules, verify):
    spec = recipe.split("_")[0]
    rank = int(spec) >> 8
    check(fn and fn[0].count("scf.for ") == rank + 3 and fn[0].count("iter_args") == 2 and
          not re.search(r"alloc|call|fastmath|mask|transfer", fn[0]), "unexpected spatial lift")
    outer = re.findall(r"scf\.for (%\w+) =", fn[0])[:rank-1]
    rows = re.findall(r"scf\.for (%\w+) = [^\n]* \{\n\s+(?:%\w+) = (vector|memref)\.load", fn[0])
    check([t for _, t in rows] == ["vector", "memref"], "missing packed or residual domain")
    for i, tag in rows:
        at = "[" + ", ".join([*outer, i]) + "]"
        check(f"{tag}.load %arg0{at}" in fn[0] and
              re.search(rf"{tag}\.store %\w+, %arg1" + re.escape(at), fn[0]), "shifted coordinate")
    for module in modules:
        match = re.search(r"^define internal void @" + symbol + r"\(.*?\n\}", module, re.M | re.S)
        check(match and module.count("call void @" + symbol + "(") == 1, "disconnected spatial body")
        body = match[0]
        invariant, count = re.search(r"float (%\w+), i64 (%\w+)\)", body.splitlines()[0]).groups()
        check(len(re.findall(r"icmp slt i64 %\w+, " + count + r"\b", body)) == 2, "wrong trip source")
        splat = re.search(rf"(%\w+) = insertelement <4 x float> poison, float {invariant}, i32 0\n"
                          r"  (%\w+) = shufflevector <4 x float> \1, <4 x float> poison, "
                          r"<4 x i32> zeroinitializer", body)
        uses_invariant = any("2" in op for op in recipe.split("_")[1:])
        check(bool(splat) == uses_invariant, "unexpected invariant dataflow")
        for dtype, scale in (("float", invariant), ("<4 x float>", splat[2] if splat else None)):
            loads = re.findall(rf"(%\w+) = load {dtype}, ptr %\w+, align 4\b", body)
            stores = re.findall(rf"store {dtype} (%\w+), ptr %\w+, align 4\b", body)
            check(len(loads) == len(stores) == 1, "wrong lane storage or alignment")
            verify(body, recipe, loads[0], scale, stores, spec, rank=rank, dtype=dtype)
