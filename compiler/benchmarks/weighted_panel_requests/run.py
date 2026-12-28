"""Untimed new/delete probe for one weighted-panel program, fourteen separate issuances."""
import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
COMPILER = HERE.parents[1]
PANEL = COMPILER / "examples" / "weighted_panel"
sys.path.insert(0, str(COMPILER / "tests" / "typed_math"))
import retirement
import reuse
import shared

b1 = reuse.b1
check = b1.require
POLICIES = {"none": "none", "chain": "fuse-map-chain", "bridge": "fuse-broadcast-reduction"}
SITES = {"none": [4, 5, 6, 7, 8, 9, 12], "chain": [5, 9, 12], "bridge": [9, 12]}


RELEASES = {
    "none": "4:1,4:2,5:4,6:3,7:5,7:6,8:7,9:8,12:9",
    "chain": "5:1,5:2,9:3,9:5,12:9", "chain-loan": "9:3,9:5,12:9",
    "bridge": "9:1,9:2,9:3,12:9", "bridge-loan": "9:3,12:9",
}


def inspect(lib, sdk, policy, ordered, borrow, retire):
    bundle = Path(str(lib) + ".mdslc-private")
    m = reuse.checked_binding(lib)
    link = b1.fields(bundle / "shared-region.manifest")
    check(link["soname"] == lib.name and link["library_sha256"] == b1.sha(lib)
          and link["source_candidate_sha256"] == m["dso_sha256"]
          and m["object_sha256"] == b1.sha(bundle / "math.o"), "wrong shared region or math")
    check(m["candidate"] == "generated-strict" and m["compiler_pipeline"] == "mlir-native-v1"
          and m["canonical_runtime_sha256"] == b1.sha(sdk / "lib" / "libmatcore_runtime.so.0")
          and m["source_authority"] == "authenticated_in_process_source_closure"
          and m["provider_sha256"] == "none" and m["accelerator_count"] == "0", "wrong producer")
    loans = {"chain": "1:5,2:5", "bridge": "1:9,2:9"}
    fused = {"chain": "4,7,8", "bridge": "4,5,7,8"}
    check(m["optimization"] == POLICIES[policy]
          and m.get("projected_broadcast_frontiers") == ("6" if policy != "none" else None)
          and m.get("bridged_broadcast_frontiers") == ("6" if policy == "bridge" else None)
          and m.get("fused_map_frontiers") == fused.get(policy)
          and m.get("borrowed_tensor_reads") == (loans[policy] if borrow else None)
          and m.get("mapped_input_frontiers") == ("9" if ordered else None), "policy not exercised")
    # Request ordinals alone cannot distinguish release right after the last
    # sum from release during function cleanup: no allocation separates them.
    resets = RELEASES[policy + ("-loan" if borrow else "")] if retire else ""
    # 13 operations branch on success. The 14th is completion, not a 14th branch.
    retirement.control_edges(lib, m, 13, resets, shared=True)
    control = (bundle / "region.control.ll").read_text()
    completions = re.findall(r"call void @__mdsl_native_complete_v1\(ptr %[\w.$-]+, i64 (\d+)\)",
                             control)
    check(completions == ["14"], "wrong completion frontier")
    stages = set()
    for i in range(int(m["stage_count"])):
        key = f"stage_{i}"
        stage = bundle / m[key + "_name"]
        check(stage.parent == bundle and stage.name not in stages
              and b1.sha(stage) == m[key + "_sha256"], "invalid stage")
        stages.add(stage.name)
    check("tensor.ll.sites.txt" in stages, "missing sites")
    sites = (bundle / "tensor.ll.sites.txt").read_text()
    check(sorted(map(int, re.findall(r"^frontier=(\d+) ", sites, re.M))) == SITES[policy],
          "wrong realized math sites")
    return m["source_context_sha256"], m["binding_sha256"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clang", default="clang++-21")
    args = parser.parse_args()
    sdk = args.sdk.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    print("Retaining outputs in", out, flush=True)
    driver = sdk / "bin" / "mdslc-region"
    banner = b1.cmd([driver, "--version"])
    check(not b1.producer_sanitized(banner), "allocation probe requires an unsanitized SDK")
    clang = [args.clang, "--no-default-config", "-std=c++20", "-O2", "-march=x86-64",
             "-fno-fast-math", "-ffp-contract=off", "-fno-lto"]
    obj = out / "requests.o"
    b1.cmd([*clang, "-I", PANEL, "-I", sdk / "include", "-c", HERE / "requests.cpp", "-o", obj])
    receipt = {"producer": banner, "clang": b1.cmd([*clang[:2], "--version"]), "flags": clang,
               "sha256": {str(p): b1.sha(p) for p in
                          [Path(__file__), driver, PANEL / "panel.mdsl", PANEL / "panel.h",
                           HERE / "requests.cpp", obj]}, "arms": {}}
    bindings, sources = set(), set()
    for name in ("none", "chain", "bridge", "chain-ordered", "bridge-ordered",
                 "chain-loan", "bridge-loan"):
        policy = name.split("-")[0]
        ordered = policy != name
        borrow = name.endswith("-loan")
        flags = ["--optimization", POLICIES[policy]]
        if ordered:
            flags.append("--mapped-sum-input-order")
        if borrow:
            flags.append("--borrow-inputs")
        for retire in (False, True):
            early = ["--retire-temporaries"] if retire else []
            path = out / (name + ("-early" if retire else ""))
            path.mkdir()
            lib, app = path / "libpanel.so", path / "check"
            issue = [driver, PANEL / "panel.mdsl", "--region", "panel_energy",
                     "--pipeline", "mlir-native", "--candidate", "generated-strict",
                     "--native-shims", "baseline", *flags, *early, "--shared-region", "-o", lib]
            b1.cmd(issue)
            source, binding = inspect(lib, sdk, policy, ordered, borrow, retire)
            check(binding not in bindings, "duplicate issued identity")
            bindings.add(binding)
            sources.add(source)
            check(len(sources) == 1, "changed mathematical source")
            b1.cmd([*clang, obj, lib, "-Xlinker", "-rpath", "-Xlinker", path, "-o", app])
            shared.check_owners(app, sdk, [lib])
            symbols = b1.cmd(["nm", "-D", app])
            check(" T _Znwm" in symbols and " T _ZdlPv" in symbols, "missing allocation probe")
            result = b1.cmd([app, name, *early])
            (path / "requests.txt").write_text(result)
            lines = result.splitlines()
            check(len(lines) == 7 and all(row.startswith("shape=") for row in lines[1:-1])
                  and re.fullmatch(f"PASS mode={name} retire={int(retire)} injected=[1-9][0-9]*",
                                   lines[-1]), "incomplete probe")
            receipt["arms"][path.name] = {"binding": binding, "source": source,
                                          "issue": list(map(str, issue)), "app": b1.sha(app),
                                          "report": b1.sha(path / "requests.txt")}
            print(lines[-1], flush=True)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
