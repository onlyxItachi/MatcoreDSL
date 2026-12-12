#!/usr/bin/env python3
"""Compare the actual A/B executables, their source oracles and their owning ELF artifacts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
LEAF = "__matcore_strict_gemm_f32_v1"
WRAPPER = "_mlir_ciface_" + LEAF
CHECKED = "__mdsl_native_checked_apply_v1"
BRIDGE = "__mdsl_native_gemm_v1"
STOCK = "libmatcore_closed_candidates_isolated_v1.so"
ENV = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH")}
ENV.update(LC_ALL="C", DEBUGINFOD_URLS="")
ENV.setdefault("UBSAN_OPTIONS", "halt_on_error=1:print_stacktrace=1")
ENV.setdefault("ASAN_OPTIONS", "halt_on_error=1:detect_leaks=1:exitcode=1:symbolize=1")


def require(ok, why):
    if not ok:
        raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sanitizer_clean(stderr):
    # A leak reported while exiting an intentionally refused compilation may
    # share its expected status. A driver diagnostic plus a sanitizer finding
    # is not a passing negative test. LD_DEBUG symbol-probe chatter is distinct.
    require(not re.search(r"(?:ERROR|SUMMARY): (?:LeakSanitizer|AddressSanitizer|UndefinedBehaviorSanitizer)"
                          r"|AddressSanitizer:DEADLYSIGNAL|Sanitizer CHECK failed|: runtime error:", stderr),
            "sanitizer finding from subprocess:\n" + stderr)


def producer_sanitized(banner):
    match = re.fullmatch(r"MDSLC experimental regions: native Linux x86-64, Clang/MLIR 21\.1\.8, "
                         r"(ASan\+UBSan|uninstrumented); API/ABI not frozen\n", banner)
    require(match, "missing or unknown producer instrumentation profile: " + banner)
    return match[1] == "ASan+UBSan"


def cmd(args, *, refuse=None):
    proc = subprocess.run(list(map(str, args)), env=ENV, capture_output=True, text=True, timeout=120)
    sanitizer_clean(proc.stderr)
    if refuse is None:
        require(proc.returncode == 0, f"{args}: exit {proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    else:
        require(proc.returncode == 1 and re.search(refuse, proc.stderr),
                f"wrong refusal for {args}: exit {proc.returncode}: {proc.stderr}")
    return proc.stdout


def fields(path):
    result = {}
    for line in path.read_text().splitlines():
        key, sep, value = line.partition("=")
        require(sep and key and key not in result, f"{path}: malformed or duplicate field: {line}")
        result[key] = value
    return result


def calls(text):
    """Static x86 direct-call/tail-jump edges from the linked ELF, including local symbols."""
    graph = {}
    owner = None
    for line in text.splitlines():
        header = re.fullmatch(r"[0-9a-f]+ <([^>]+)>:", line)
        if header:
            owner = header[1]
            graph[owner] = set()
            continue
        target = re.search(r"\b(?:callq?|jmpq?)\s+[0-9a-f]+ <([^>]+)>", line)
        if owner and target and "+" not in target[1] and "-" not in target[1]:
            graph[owner].add(target[1])
    return graph


def reachable(graph, roots):
    found, todo = set(), list(roots)
    while todo:
        node = todo.pop()
        if node not in found:
            found.add(node)
            todo.extend(graph.get(node, ()))
    return found


def objdump(path):
    return cmd(["objdump", "-d", "--no-show-raw-insn", path])


def needed(path):
    return re.findall(r"\(NEEDED\).*?\[([^\]]+)\]", cmd(["readelf", "-d", path]))


def manifest_and_code(exe, region, stock_llvm, stock_object, sanitized, *, optimization="none", guards=9,
                      schedule="scalar-mnk", products=2):
    bundle = Path(str(exe) + ".mdslc-private")
    record = fields(bundle / "source-pattern.manifest")
    schema = "matcore-source-mlir-native-region-v1" if schedule == "scalar-mnk" else "matcore-source-mlir-native-output-schedule-v1"
    domain = b"matcore-source-mlir-native-region-binding-v1" if schedule == "scalar-mnk" else b"matcore-source-mlir-native-output-schedule-binding-v1"
    require(record["schema"] == schema and
            record["compiler_pipeline"] == "mlir-native-v1" and record["candidate"] == "generated-strict" and
            record["optimization"] == optimization and record["target"] == "x86_64-pc-linux-gnu" and
            bytes.fromhex(record["region_name_hex"]).decode() == region and
            record["manifest_authority"] == "inspection_only_never_imported", "wrong B1 manifest identity")
    raw = (bundle / "source-pattern.manifest").read_text()
    prefix, marker, _ = raw.partition("\nbinding_sha256=")
    parts = (domain, (prefix + "\n").encode())
    binding = hashlib.sha256(b"".join(str(len(p)).encode() + b":" + p for p in parts)).hexdigest()
    soname = "libmdslc-pattern-" + binding + ".so"
    require(marker and record["binding_sha256"] == binding and record["candidate_soname"] == soname,
            "instance identity does not bind the exact source/region/leaf record")
    for key, filename in {"region_structured_sha256": "region.executable.mlir",
            "region_control_llvm_sha256": "region.control.ll", "structured_sha256": "gemm.ll.structured.mlir",
            "scheduled_sha256": "gemm.ll.scheduled.mlir", "llvm_sha256": "gemm.ll",
            "object_sha256": "gemm.o", "dso_sha256": soname}.items():
        require(sha(bundle / filename) == record[key], "stale or substituted " + key)
    graph = (bundle / "region.executable.mlir").read_text()
    control = (bundle / "region.control.ll").read_text()
    structured = (bundle / "gemm.ll.structured.mlir").read_text()
    math = (bundle / "gemm.ll").read_text()
    fbody = re.search(r"  (func.func @" + LEAF + r"\(.*?\n  \})", structured, re.S)
    require(fbody and fbody[1] in graph and graph.count("linalg.matmul") == 1 and
            graph.count("linalg.fill") == 1, "missing or different deduplicated strict tensor body")
    refs = re.findall(r"(%[\w.$-]+) = (?:func\.)?constant @" + LEAF + r"\s*:", graph)
    used = re.findall(r"(?:func\.)?call @" + CHECKED + r"\((%[\w.$-]+),", graph)
    require(products > 0 and len(refs) == len(used) == products and refs == used and len(set(refs)) == products,
            "all checked source sites must consume their actual strict function operands")
    require(control.count("call ptr @" + BRIDGE + "(") == products and
            control.count("br i1 ") == graph.count("cf.cond_br ") == guards and
            control.count("call void @__mdsl_native_complete_v1(") == 1 and
            "linalg." not in control and CHECKED not in control,
            "lowered host control lost a checked call/branch or acquired another completion")
    require(re.search(r"\bfmul float\b", math) and re.search(r"\bfadd float\b", math) and
            not re.search(r"\b(?:fast|reassoc|contract|llvm\.fma)\b", math), "wrong strict LLVM arithmetic")
    leaf_manifest = fields(bundle / "gemm.ll.manifest")
    require(leaf_manifest["schedule"] == schedule, "wrong issued leaf recipe")
    require(leaf_manifest["address_sanitizer"] == ("function_attributes" if sanitized else "off") and
            record["address_sanitizer"] == ("function_attributes_and_object" if sanitized else "off"),
            "source-instance or leaf instrumentation recipe differs from the producer")
    attrs = dict(re.findall(r"^attributes #(\d+) = \{([^}\n]*)\}$", math, re.M))
    for symbol in (LEAF, WRAPPER):
        function = re.search(r"^define void @" + re.escape(symbol) + r"\([^\n]*\)([^{}\n]*)\{", math, re.M)
        require(function, "missing LLVM leaf function: " + symbol)
        groups = re.findall(r"#(\d+)", function[1])
        require(all(g in attrs for g in groups), "unknown function attribute group")
        flags = " ".join([function[1], *(attrs[g] for g in groups)]).split()
        require(("sanitize_address" in flags) == sanitized, symbol + ": incorrect per-function ASan intent")
    # Scalar's qualified object has separate f32 read/write reporters. An
    # output-tiled loop can check a read before the subsequent write to the
    # same address, or use a packed access/bulk fill. Compare that realization
    # with its independently issued hybrid object, not with scalar mnemonics.
    reports = {"__asan_report_load4", "__asan_report_store4"}
    def undefined(path):
        return {line.split()[0] for line in cmd(["nm", "-u", "--format=posix", path]).splitlines() if line.strip()}
    imports = undefined(bundle / "gemm.o")
    scheduled_asan = sanitized and schedule != "scalar-mnk"
    data_load_reports = {"__asan_report_load4", "__asan_report_load_n"}
    hybrid_graph = None
    if scheduled_asan:
        require(stock_object and stock_object != bundle / "gemm.o",
                "scheduled ASan evidence requires the separately issued matching hybrid object")
        hybrid = fields(stock_object.parent / "source-pattern.manifest")
        hybrid_schema = {"output-tiled-mkn": "matcore-source-output-pattern-v1",
                         "output-tiled-peel-n-mkn": "matcore-source-output-peel-n-v1"}[schedule]
        require(hybrid["schema"] == hybrid_schema and hybrid["object_sha256"] == sha(stock_object) and
                all(hybrid[key] == record[key] for key in ("pattern_parameters", "source_context_sha256",
                    "issuer_manifest_sha256", "llvm_sha256", "address_sanitizer")) and
                imports == undefined(stock_object) and bool(imports & data_load_reports),
                "scheduled ASan object differs from its matched instrumented hybrid realization")
        hybrid_dso = stock_object.parent / hybrid["candidate_soname"]
        require(sha(hybrid_dso) == hybrid["dso_sha256"], "matched hybrid ASan DSO bytes differ")
        hybrid_graph = calls(objdump(hybrid_dso))
    else:
        require(reports <= imports if sanitized else not any(i.startswith("__asan_") for i in imports),
                "emitted object ASan load/store imports differ from producer")
    if stock_llvm:
        require((bundle / "gemm.ll").read_bytes() == stock_llvm.read_bytes(),
                "matched realizations did not use byte-identical issued LLVM")
    if stock_object:
        # Includes instruction bytes and relocations, not ELF paths/provenance or debug labels.
        def text_section(path):
            _, sep, rest = cmd(["objdump", "-dr", "-j", ".text", path]).partition("Disassembly of section .text:")
            require(sep and rest.strip(), "missing issued object .text")
            return rest
        require(text_section(stock_object) == text_section(bundle / "gemm.o"),
                "A and B object .text instructions/relocations differ")
    dso = bundle / soname
    dependencies = needed(exe)
    require(dependencies.count(soname) == 1 and STOCK not in dependencies and
            not any(x.startswith("libmdslc-pattern-") and x != soname for x in dependencies),
            "actual executable linked a different or stock candidate")
    definitions = cmd(["nm", "--defined-only", "--format=posix", dso])
    for symbol in (LEAF, WRAPPER):
        require(len(re.findall("^" + re.escape(symbol) + r" t ", definitions, re.M)) == 1,
                "issued leaf symbol is not uniquely local to the owning DSO")
    require("(SYMBOLIC)" in cmd(["readelf", "-d", dso]) and "libmatcore_runtime.so.0" in needed(dso),
            "candidate has lost isolated local binding/canonical Runtime dependency")
    host = calls(objdump(exe))
    public = [n for n in host if n.startswith("_Z" + str(len(region)) + region) and "." not in n]
    require(len(public) == 1, "missing or ambiguous frozen public entry")
    adapters = [n for n in reachable(host, public) if "SessionAbiV24gemmE" in n and n.endswith("@plt")]
    require(len(adapters) == 1, "public function does not reach the checked Session GEMM import")
    # Clang may inline the core into the C wrapper; the wrapper itself must
    # still be reached from the owning adapter. No requirement on a redundant call.
    native = calls(objdump(dso))
    require(WRAPPER in reachable(native, [adapters[0].removesuffix("@plt")]),
            "the actual owning Session GEMM does not reach this DSO's local strict wrapper")
    reachable_asan = {}
    for entry in (LEAF, WRAPPER):
        names = {n.removesuffix("@plt") for n in reachable(native, [entry])}
        if scheduled_asan:
            actual = {n for n in names if n.startswith("__asan_")}
            expected = {n.removesuffix("@plt") for n in reachable(hybrid_graph, [entry]) if n.startswith("__asan_")}
            require(actual & data_load_reports and actual == expected,
                    "scheduled ASan calls reachable from " + entry + " differ from matched hybrid DSO")
            reachable_asan[entry] = sorted(actual)
        else:
            require(reports <= names if sanitized else reports.isdisjoint(names),
                    "wrong reachable ASan instrumentation in final private DSO from " + entry)
    return {"executable": sha(exe), "record": record, "public_entry": public[0], "adapter": adapters[0],
            "scheduled_reachable_asan": reachable_asan}


def check_output(name, index, text):
    if name == "example":
        expected = ("22 28 49 64 -> 120 156 49 64", "checked failure; first publication and observation retained")
        require(text.strip() == expected[index], "example oracle failed to report expected success/prefix")
    elif name in ("lhs", "rhs"):
        summary = re.search(rf"^{name} ([1-9]\d*) checks, 0 failures, (\d+) cases$", text, re.M)
        traces = re.findall(rf"^{name} ([a-z0-9_]+) error=(\d+) failed=(\d+) completed=(\d+) effect=(\d+) "
                            r"publications=(\d+) observations=(\d+)$", text, re.M)
        require(summary and len(traces) == int(summary[2]) >= 22 and len({t[0] for t in traces}) == len(traces),
                "storage oracle did not execute every distinct case")
        require(any(t[0] == "dynamic_second_gemm_shape" and t[1] != "0" and t[2] == "7" and
                    t[-2:] == ("1", "1") for t in traces), "missing second GEMM failure prefix")
    else:
        summary = re.fullmatch(r"Strict fused pair source: ([1-9]\d*) checks; 0 failures; (\d+) executed cases\n", text)
        require(summary and int(summary[2]) >= 20, "strict arithmetic/FP/frontier oracle did not run in full")


def check_two_read_flow(control, forwarded):
    # C*C's numerical result can't distinguish using the left read twice.
    # Follow the actual LLVM success-edge Values, not just callee counts.
    ssa = r"%[\w.$-]+"
    checked = {}
    for value, op, raw in re.findall(rf"^  ({ssa}) = call (?:i32|ptr) @__mdsl_native_(\w+)_v1\(([^)\n]+)\)",
                                     control, re.M):
        args = [a.split()[-1] for a in raw.split(", ")]
        frontier = int(args[1])
        require(frontier not in checked, "duplicate checked call at one frontier")
        checked[frontier] = value, op, args[2:]
    issued = {raw: phi for phi, raw in re.findall(rf"^  ({ssa}) = phi ptr \[ ({ssa}), {ssa} \]", control, re.M)}
    require({3,4,6,7,8} <= checked.keys(), "missing checked product/publication/read")
    first, left, right = (checked[f][0] for f in (3,6,7))
    require(all(value in issued for value in (first,left,right)) and
            checked[4][1:] == ("publish", [issued[first], checked[6][2][0]]) and
            checked[6][2][0] == checked[7][2][0], "reads do not consume the first publication's resource")
    op = "read_forwarded" if forwarded else "read"
    for f in (6,7):
        _, name, args = checked[f]
        require(name == op and len(args) == (5 if forwarded else 4) and
                (not forwarded or args[-2] == issued[first]), f"wrong immutable publication version at f{f}")
    require(checked[6][2][-1] != checked[7][2][-1] and issued[left] != issued[right] and
            checked[8][1] == "gemm" and checked[8][2][:2] == [issued[left], issued[right]],
            "second product did not use both separate read successes, in source order")


def forwarding_cases(driver, src, scratch, stock_llvm, stock_object, sanitized):
    results = {}
    for name, guards, eligible, message in [
            ("forward", 10, (6,), "PASS forwarding: success, late shape, extent priority, subsequent capacity"),
            ("invalidate", 11, (), "PASS invalidation: disjoint/exact/partial x four source traces"),
            ("multi_forward", 10, (6,7), "PASS two reads of one publication: square, second failure, first failure")]:
        source = src / "tests/mlir_native" / (name + ".mdsl")
        records = {}
        for pipeline in ("hybrid", "mlir-native"):
            for opt in ("none", "publication-read-forwarding"):
                exe = scratch / f"{name}-{pipeline}-{opt}"
                cmd([driver, source, "--region", "pipeline", "--pipeline", pipeline,
                     "--candidate", "generated-strict", "--optimization", opt, "-o", exe])
                require(cmd([exe]) == message + "\n", f"{exe}: independent public oracle failed")
                forwarded = eligible if opt != "none" else ()
                host = calls(objdump(exe))
                roots = [n for n in host if n.startswith("_Z8pipeline") and "." not in n]
                require(len(roots) == 1, "missing/ambiguous public test entry")
                live = reachable(host, roots)
                require(len([n for n in live if "SessionAbiV213readForwardedE" in n and n.endswith("@plt")])
                        == bool(forwarded), "wrong checked forwarding realization reachable from source entry")
                if pipeline == "hybrid":
                    require(STOCK in needed(exe) and not Path(str(exe) + ".mdslc-private").exists(),
                            "forwarding control lost the original hybrid route")
                    continue
                report = manifest_and_code(exe, "pipeline", stock_llvm, stock_object, sanitized,
                                           optimization=opt, guards=guards)
                bundle = Path(str(exe) + ".mdslc-private")
                control = (bundle / "region.control.ll").read_text()
                sites = re.findall(r"call ptr @__mdsl_native_read_forwarded_v1\(ptr %[\w.$-]+, i64 (\d+),", control)
                require(control.count("call ptr @__mdsl_native_read_v1(") == 4-len(forwarded) and
                        control.count("call ptr @__mdsl_native_read_forwarded_v1(") == len(forwarded) and
                        tuple(map(int, sites)) == forwarded,
                        "selected control did not implement the authenticated version")
                if name == "multi_forward":
                    check_two_read_flow(control, bool(forwarded))
                records[opt] = report
        a, b = records["none"]["record"], records["publication-read-forwarding"]["record"]
        require(a["source_context_sha256"] == b["source_context_sha256"] and
                a["object_sha256"] == b["object_sha256"] and a["binding_sha256"] != b["binding_sha256"],
                "forwarding changed original input/leaf or failed to bind its own optimization")
        results[name] = records
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--compiler-source", type=Path, default=ROOT)
    p.add_argument("--stock-llvm", type=Path)
    p.add_argument("--stock-object", type=Path)
    p.add_argument("--scratch-parent", type=Path, help="existing directory for new, exclusively-created evidence")
    args = p.parse_args()
    driver = args.driver.resolve(strict=True)
    src = args.compiler_source.resolve(strict=True)
    # Never adopt, overwrite, or delete a caller-supplied directory.
    scratch = Path(tempfile.mkdtemp(prefix="mdslc-mlir-native-", dir=args.scratch_parent))
    print("MLIR-native evidence (retained):", scratch, flush=True)
    items = [("example", "examples/experimental/two_gemm.mdsl", "pipeline", [[], ["late-failure"]]),
             ("lhs", "tests/driver_storage_conformance/lhs.mdsl", "pipeline", [[]]),
             ("rhs", "tests/driver_storage_conformance/rhs.mdsl", "pipeline", [[]]),
             ("strict", "tests/closed_driver/strict_fused_pair.mdsl", "strict_fused_pipeline", [[]])]
    sanitized = producer_sanitized(cmd([driver, "--version"]))
    evidence = {"driver_sha256": sha(driver), "producer_sanitized": sanitized, "cases": {}}
    for name, relative, region, inputs in items:
        source = src / relative
        runs = {}
        for pipeline in ("hybrid", "mlir-native"):
            exe = scratch / (name + "-" + pipeline)
            cmd([driver, source, "--region", region, "--pipeline", pipeline, "--candidate", "generated-strict",
                 "--optimization", "none", "-o", exe])
            runs[pipeline] = []
            for i, argv in enumerate(inputs):
                output = cmd([exe, *argv])
                check_output(name, i, output)
                runs[pipeline].append(output)
            if pipeline == "hybrid":
                require(STOCK in needed(exe) and not Path(str(exe) + ".mdslc-private").exists(),
                        "control did not retain its existing stock isolated candidate")
            else:
                instance = manifest_and_code(exe, region, args.stock_llvm, args.stock_object, sanitized)
        require(runs["hybrid"] == runs["mlir-native"], name + ": independently passing A/B traces differ")
        evidence["cases"][name] = {"source_sha256": sha(source), "outputs": runs, "instance": instance}
        (scratch / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(name, "passed through both public executables; linked ownership checked", flush=True)
    evidence["forwarding"] = forwarding_cases(driver, src, scratch, args.stock_llvm, args.stock_object, sanitized)
    (scratch / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print("Single/two-read forwarding and alias invalidation passed all four public selections", flush=True)
    source = src / items[0][1]
    for i, (flags, error) in enumerate([
            ([], "requires exactly one --candidate generated-strict"),
            (["--candidate", "automatic"], "requires explicit --candidate generated-strict"),
            (["--candidate", "generated-strict", "-c"], "unavailable with -c"),
            (["--candidate", "generated-strict", "--gemm-output-tiles", "0,8"], "canonical decimal"),
            (["--candidate", "generated-strict", "--gemm-output-tiles", "4,8", "--optimization", "strict-fused-pair"], "incompatible")]):
        exe = scratch / f"refused-{i}"
        cmd([driver, source, "--region", "pipeline", "--pipeline", "mlir-native", *flags, "-o", exe], refuse=error)
        require(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(),
                "unsupported pipeline request published artifacts")
    # Source-visible helpers are an explicitly later qualification increment.
    # Admission of such a source by the hybrid compiler is not authority for B1.
    exe = scratch / "refused-helper"
    cmd([driver, src / "tests/source_pattern/rhs.mdsl", "--region", "source_pattern_rhs",
         "--pipeline", "mlir-native", "--candidate", "generated-strict", "-o", exe],
        refuse="MLIR-native v1 does not admit source Value helpers")
    require(not exe.exists() and not Path(str(exe) + ".mdslc-private").exists(),
            "unsupported inlined helper produced artifacts")


if __name__ == "__main__":
    main()
