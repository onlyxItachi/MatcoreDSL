"""Row-local right contractions: source, actual dispatcher and empirical payload checks."""
import os
from pathlib import Path
import shutil

import iterate
import iterate_contract
import reuse
import scalar

b1 = scalar.b1
check = b1.require
OPT = ["--optimization", "slice-iterate"]


def channel_bank(driver, root, sdk, sanitized):
    src = reuse.comparison_source(root, "iterate_slice_user.mdsl")
    for path in (src, src.parent / "strict_oracle.h"):
        shutil.copyfile(scalar.HERE / path.name, path)
    controls = {}
    for mode in ("none", "carry-reductions", OPT[1]):
        app = root / mode
        b1.cmd([driver, src, *scalar.FLAGS, "--optimization", mode, "-o", app])
        check(b1.cmd([app]) == "iteration channel bank passed\n", "channel bank execution")
        sliced = mode == OPT[1]
        sites = {n: iterate_contract.contract(5, 1, q, sliced=sliced) for n, q in ((3, 0), (7, 1))}
        iterate.artifacts(app, sdk, sites, sanitized, sliced=sliced,
                          carried_from=root / "none" if mode == "carry-reductions" else None)
        controls[mode] = reuse.checked_binding(app)
    for key in ("source_context_sha256", "relink_kit_sha256"):
        check(len({c[key] for c in controls.values()}) == 1, "changed input: " + key)
    for key in ("binding_sha256", "region_derivation_sha256", "object_sha256"):
        check(len({c[key] for c in controls.values()}) == 3, "aliased schedule identity: " + key)
    # The slice has a different private storage signature. Pair statements,
    # replacing only that exact signature with the full-state one.
    def paired(file):
        full = (root / "carry-reductions.mdslc-private" / file).read_text()
        actual = (root / "slice-iterate.mdslc-private" / file).read_text()
        for q in (0, 1):
            old = iterate_contract.contract(5, 1, q)
            new = iterate_contract.contract(5, 1, q, sliced=True)
            check(new in actual and old not in actual, "missing sliced tag: " + file)
            actual = actual.replace(new, old)
        check(full == actual, "unexpected change beyond private tags: " + file)

    for file in ("tensor.ll.structured.mlir", "region.executable.mlir", "region.control.ll"):
        paired(file)

    if not sdk:
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-fno-fast-math", "-ffp-contract=off"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        binary = root / "dispatch"
        b1.cmd([*clang, scalar.HERE / "iterate_slice_dispatch.cpp",
                root / "slice-iterate.mdslc-private/math.o", "-o", binary])
        check(b1.cmd([binary]) == "slice dispatch passed\n", "bad sliced dispatcher")

        for i, flag in enumerate((["--borrow-inputs"], ["--retire-temporaries"],
                                  ["--mapped-sum-input-order"])):
            refused = root / f"incompatible-{i}"
            b1.cmd([driver, src, *scalar.FLAGS, *OPT, *flag, "-o", refused], refuse="requires")
            check(not refused.exists() and not Path(str(refused) + ".mdslc-private").exists(),
                  "incompatible slice issued an artifact")


def shared_powers(driver, root, sdk, sanitized):
    example = scalar.HERE.parents[1] / "examples" / "iterate_power"
    lib = root / "powers" / "libpower.so"
    lib.parent.mkdir()
    b1.cmd([driver, example / "power.mdsl", "--region", "advance_power", *scalar.FLAGS[2:],
            *OPT, "--shared-region", "-o", lib])
    step = iterate_contract.contract(2, 1, 0, sliced=True)
    iterate.shared_caller(lib, example / "caller.cpp", sdk, {2: step, 5: step}, sanitized,
                          region="advance_power", stdout="PASS: matrix powers\n", sliced=True)


def main():
    driver, root, sdk = scalar.producer("sliced-iteration")
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    channel_bank(driver, root, sdk, sanitized)
    shared_powers(driver, root, sdk, sanitized)
    iterate_contract.sweep(driver, root, sdk, sanitized, iterate.artifacts, sliced=True)
    print("strict row-local iteration and scratch checks passed")


if __name__ == "__main__":
    main()
