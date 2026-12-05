"""Pre-timing admission for the two fixed, separate private pair comparisons."""
from hashlib import sha256
from pathlib import Path
import re

OLD_REV = "387b65cb1e0111def6b6904a31cd09f74c38b38f"
OLD_DRIVER = "d1d549e231f91ce5f408852a65be3242ef89d50a5c13a305e2399665864300f4"
OLD_LL = "bc1cdf4cda81e685971c4a0ac03b33d21479b050405499e263eb36d7bf5b237c"
OLD_OBJ = "c16449759cc5e6472113308c838f0bd5505b3b4b3472472bdc08bfec4b7243a6"
OLD_STOCK = "215cc4221b6f924dc029c5532379b054968f8e9c01ab99409abdd3a2cd7cd1b5"
OLD_RUNTIME = "77a36caa77ae6a2b3a3541756106abaa3dbeb9eacb1d0a745eb170870f79b49b"
OLD_SOURCE = "a2d17eb97ffe5f63d121203394d3d5397982984c2ccb8eff3a725ffd839095c5"
OLD_MEASURE = "67f63138d35132aa602415943f2975a3a5d6a059a44c615d2abb1b53aa90598c"
LEAF = "__matcore_strict_fused_gemm_f32_v1"
WRAPPER = "_mlir_ciface_" + LEAF
RECIPE = "aligned_E22_workspace29_noalias_v1"
MKN_BASE = "8af58bda4695914ec1e55222348a649843750216"
MKN_STAGE_REV = "a21ba45629723d15e63f49881479e984b734dd57"
MKN_OLD_DRIVER = "7c58504e07ae718791f24d8de558f284fa69040b09a96079a88d35e878ecfdc6"
MKN_OLD_STOCK = ("85b145347f2b3e1713ff00288f2293c86fd36af82952b327a4e73da0186682e6",
                 "06f9a47fd581341628bc41b9e8c1a1093d96fc0ca5628ccc42171aed5a7e970f",
                 "d4bedc02f1fbaecc0cab599f9b6933e85d55aada63c04f2f74520c396534009a")
MKN_OLD_KIT = "8e0fec62df7635555adba214a903f82d285f654feef71e137dcb5d78a3a030e7"
MKN_OLD_MANIFEST = "7cd03eb8f3c0584b8b41c00d82bafaa69b2290561765b24306a0aa0ea8a85e55"
MKN_INNER = "ed133bffd85e9854cd2c53ea9b969054afa58f824b10a59c4173b2a5d40610c5"
# Diagnostic-only normal graph at MKN_STAGE_REV; never a qualification receipt.
MKN_RAW = "45055f7f360422645d203fac6a5f19622a235a3a93b7cc364c431dacd5866fec"


class NoCodeContrast(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def producer_contrast(old_sha, new_sha, expected_new_sha, revision, *, mkn=False):
    require(old_sha == (MKN_OLD_DRIVER if mkn else OLD_DRIVER) and new_sha != old_sha and
            new_sha == expected_new_sha and re.fullmatch(r"[0-9a-f]{64}", new_sha) and
            re.fullmatch(r"[0-9a-f]{40}", revision) and revision != (MKN_BASE if mkn else OLD_REV),
            "stale, identical or unpinned producer")


def build_config(driver, run, snapshots, sha, revision=None, *, mkn=False):
    build = driver.parents[1]
    cache = build / "CMakeCache.txt"
    snapshots[str(cache)] = sha(cache)
    entries = dict(re.findall(r"^(\w+):\w+=(.*)$", cache.read_text(), re.M))
    source = Path(entries["CMAKE_HOME_DIRECTORY"]).resolve(strict=True)
    repo = source.parent
    head = run(["git", "-C", repo, "rev-parse", "HEAD"]).strip()
    require(not run(["git", "-C", repo, "status", "--porcelain"]), "dirty producer source")
    require(revision is None or head == revision, "stale new producer checkout")
    baseline = MKN_BASE if mkn else OLD_REV
    if mkn and not revision:
        require(head == baseline, "row-MKN requires the exact preserved 8af58bd checkout")
    run(["git", "-C", repo, "merge-base", "--is-ancestor", MKN_STAGE_REV if mkn and revision else baseline, head])
    files = set(run(["git", "-C", repo, "diff", "--name-only", baseline, head, "--",
                     "compiler", ":(exclude)compiler/tests", ":(exclude)compiler/benchmarks"]).splitlines())
    expected = {"compiler/lib/mlir/MatcoreCpuFusedGemmCandidate." + ext for ext in ("cpp", "h")}
    if mkn:
        expected.update({"compiler/lib/mlir/MatcoreCpuGemmCandidate.cpp", "compiler/lib/mlir/MatcoreCpuGemmCandidateInternal.h"})
        if revision:
            run(["git", "-C", repo, "diff", "--exit-code", MKN_STAGE_REV, head, "--", "compiler",
                 ":(exclude)compiler/tests", ":(exclude)compiler/benchmarks",
                 ":(exclude)compiler/lib/mlir/MatcoreCpuFusedGemmCandidate.cpp"])
    require(files == (expected if revision else set()), "unrelated compiler/build/runtime source changes")
    config = {k: v for k,v in entries.items() if k.startswith(("MDSLC_", "MATCORE_", "CMAKE_CXX_",
              "CMAKE_C_", "CMAKE_EXE_LINKER_FLAGS", "CMAKE_SHARED_LINKER_FLAGS", "CMAKE_INTERPROCEDURAL_")) or k in
              ("CMAKE_GENERATOR", "CMAKE_BUILD_TYPE", "CMAKE_TOOLCHAIN_FILE", "CMAKE_SYSROOT",
               "CMAKE_AR", "CMAKE_LINKER", "CMAKE_RANLIB", "LLVM_DIR", "MLIR_DIR", "Clang_DIR")}
    require(config["CMAKE_BUILD_TYPE"] == "Release", "non-Release producer")
    return {"source": str(repo), "head": head, "cache": str(cache), "config": config}


def ir_contrast(old, new):
    lines = old.splitlines(keepends=True)
    headers = [i for i, line in enumerate(lines) if line.startswith(f"define void @{LEAF}(".encode())]
    require(len(headers) == 1, "missing or ambiguous pair definition")
    i, = headers
    for formal in (b"22", b"29"):
        before = b"ptr %" + formal + b","
        require(lines[i].count(before) == 1, "missing baseline aligned data formal")
        lines[i] = lines[i].replace(before, b"ptr noalias %" + formal + b",")
    require(b"".join(lines) == new, "pair LLVM changed outside exactly two aligned-data noalias attributes")


def fields(raw):
    lines = raw.decode("ascii").splitlines()
    parsed = dict(line.split("=", 1) for line in lines)
    require(len(parsed) == len(lines), "duplicate manifest field")
    return parsed


def mkn_llvm(old, new):
    header = b"define void @" + LEAF.encode() + b"("
    def definition(ir):
        lines = [line for line in ir.splitlines() if line.startswith(header)]
        require(len(lines) == 1, "missing or ambiguous pair leaf")
        return lines[0]
    before, after = definition(old), definition(new)
    require(after == before and re.findall(rb"ptr noalias %(\d+)", after) == [b"22", b"29"],
            "row-MKN changed the private output/input ABI facts")
    first, sep, graph = new.partition(b"\n")
    require(sep and first.startswith(b"; ModuleID = ") and graph.count(b"noalias") == 2,
            "unexpected LLVM ModuleID or extra alias fact")
    raw = graph.replace(after, after.replace(b"ptr noalias ", b"ptr "), 1)
    require(old != new and sha256(raw).hexdigest() == MKN_RAW,
            "not the registered normal postbuffer MKN graph")


def mkn_stages(old, new, left, right):
    outer = (old/"gemm.ll.transform.mlir").read_bytes()
    programs = (new/"gemm.ll.transform.mlir").read_bytes()
    prefix, suffix = b"module {\n" + outer, b"}\n"
    require(programs.startswith(prefix) and programs.endswith(suffix) and
            sha256(programs[len(prefix):-len(suffix)]).hexdigest() == MKN_INNER,
            "changed outer Transform or missing registered inner Transform")
    post = (new/"gemm.ll.bufferized.mlir").read_bytes()
    require(post.count(b"linalg.generic") == 2 and b"linalg.matmul" not in post and
            right["bufferized_sha256"] != left["bufferized_sha256"], "missing actual postbuffer pair")
    additions = {"inner_schedule_recipe": "both_postbuffer_generalize_mkn_v1",
                 "outer_tensor_transform_sha256": left["transform_sha256"],
                 "pre_inner_bufferized_sha256": left["bufferized_sha256"],
                 "postbuffer_inner_transform_sha256": MKN_INNER}
    require(not left.keys() & additions.keys() and left.get("llvm_private_data_recipe") == RECIPE and
            left | additions | {k: right[k] for k in ("bufferized_sha256","transform_sha256","llvm_sha256")} == right,
            "unexpected outer schedule, typed stages, private facts or issuer change")


def bundles(old, new, sha, *, mkn=False):
    stages = {"semantic", "structured", "transform", "scheduled", "bufferized"}
    manifests = []
    leaves = []
    for bundle in (old, new):
        raw = (bundle / "source-pattern.manifest").read_bytes()
        m = fields(raw)
        leaf = fields((bundle / "gemm.ll.manifest").read_bytes())
        expected = {"issuer_manifest": "gemm.ll.manifest", "region_structured": "region.executable.mlir",
                    "region_control_llvm": "region.control.ll", "object": "gemm.o", "llvm": "gemm.ll",
                    "dso": m["candidate_soname"], **{s: "gemm.ll."+s+".mlir" for s in stages}}
        for key, file in expected.items():
            digest = sha(bundle / file)
            require(m[key+"_sha256"] == digest and
                    (key not in stages | {"llvm"} or leaf[key+"_sha256"] == digest),
                    "manifest does not describe actual " + file)
        prefix, sep, _ = raw.partition(b"\nbinding_sha256=")
        domain = b"matcore-source-mlir-native-fused-pair-binding-v1"
        field = lambda v: str(len(v)).encode() + b":" + v
        binding = sha256(field(domain) + field(prefix+b"\n")).hexdigest()
        require(sep and m["binding_sha256"] == binding and
                m["candidate_soname"] == f"libmdslc-pattern-{binding}.so", "incorrect native pair binding")
        require(m["address_sanitizer"] == "off" and m["provider_sha256"] == "none" and
                m["accelerator_count"] == "0", "unexpected pair producer mode")
        manifests.append(m)
        leaves.append(leaf)
    left, right = leaves
    if mkn:
        mkn_stages(old, new, left, right)
    else:
        require("llvm_private_data_recipe" not in left and right.get("llvm_private_data_recipe") == RECIPE and
                left | {"llvm_sha256": right["llvm_sha256"], "llvm_private_data_recipe": RECIPE} == right,
                "unexpected issuer recipe or math-stage change")
    allowed = {"source_context_sha256", "region_derivation_sha256", "stock_candidates_sha256",
               "issuer_manifest_sha256", "llvm_sha256", "object_sha256", "binding_sha256", "candidate_soname", "dso_sha256"}
    if mkn:
        allowed.update({"bufferized_sha256", "transform_sha256"})
    a,b = manifests
    require(a.keys() == b.keys() and all(a[k] == b[k] for k in a.keys()-allowed),
            "different control, type/math stages, relink kit, headers, tools or Runtime")


def linked_instructions(disassembly, symbol):
    # --disassemble=SYMBOL honors ELF st_size (do not compare inter-symbol padding).
    _, sep, body = disassembly.partition(f" <{symbol}>:\n")
    require(sep, "missing linked " + symbol)
    ops, indexes = [], {}
    for line in body.splitlines():
        match = re.fullmatch(r"\s*([0-9a-f]+):\s+(.+)", line)
        if match:
            op = " ".join(match[2].split())
            indexes[int(match[1],16)] = len(ops)
            if re.search(r"\bnop[lwq]?\b", op) or op == "xchg %ax,%ax":
                continue
            ops.append(op)
    require(ops, "empty linked " + symbol)
    def target(match):
        addr, name = int(match[1],16), match[2]
        if name == symbol or name.startswith(symbol+"+"):
            require(addr in indexes, "unresolved intra-function target")
            return "insn:"+str(indexes[addr])
        return "<"+name+">"
    def normalize(op):
        # A linked RIP displacement may depend on where the DSO is placed;
        # keep its resolved symbolic target. Never erase an unresolved operand.
        if "(%rip)" in op and re.search(r"# [0-9a-f]+ <[^>]+>$", op):
            op = re.sub(r"-?0x[0-9a-f]+\(%rip\)", "(%rip)", op)
        return re.sub(r"\b([0-9a-f]+) <([^>]+)>", target, op)
    return [normalize(op) for op in ops]


def code_contrast(products):
    require(set(products) == set("ABCD"), "missing producer/pipeline arm")
    for a,b in (("A","C"), ("B","D")):
        require(products[a]["reached_math_sha256"] == products[b]["reached_math_sha256"],
                "stock/private reached different pair instructions")
    for a,b in (("A","B"), ("C","D")):
        require(products[a]["host_text_sha256"] == products[b]["host_text_sha256"],
                "producer change altered executable host .text")
    if products["A"]["reached_math_sha256"] == products["B"]["reached_math_sha256"]:
        raise NoCodeContrast("no instruction change on actually reached pair math path; do not time")
