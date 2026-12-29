"""One dense recipe, two loan epochs, one snapshot across publication."""
import os
from pathlib import Path
import re

import reuse
import scalar
import shared
from unroll_iterate import dispatch

b1 = scalar.b1
check = b1.require
RECIPE = "797_mul1_2_sub1_3"


def inspect(output, baseline, sdk, sanitized):
    # borrow_inputs imports retirement, which in turn imports iterate.
    from borrow_inputs import check_loans

    record, calls = check_loans(output, baseline, "1:3,6:7", {1: 3, 6: 3}, {3: 1, 7: 1},
                                15, library=bool(sdk))
    check(record["optimization"] == "none" and calls[1][0] == "read_rank3_v1" and
          "unrolled_iteration_sites" not in record and "vectorized_iteration_sites" not in record,
          "unexpected schedule or missing snapshot across publication")
    bundle = Path(str(output) + ".mdslc-private")
    sites = dict.fromkeys((3, 7, 8), RECIPE)
    check((bundle / "tensor.ll.sites.txt").read_text().splitlines() ==
          [f"frontier={f} signature={RECIPE}" for f in sites], "wrong iteration sites")
    for name in ("tensor.ll", "math.ll"):
        dispatch((bundle / name).read_text(), sites)

    # Recover the checked handles, including both zero-trip results that
    # must remain immutable while their original input bytes are replaced.
    control = (bundle / "region.control.ll").read_text()
    handles = re.findall(r"(%[\w.$-]+) = phi ptr ", control)
    producers = (1, 2, 3, 6, 7, 8)
    check(len(handles) == len(producers), "wrong iteration result count")
    issued = dict(zip(producers, handles))
    for f, source in {3: 1, 4: 3, 7: 6, 8: 2, 9: 8, 11: 7, 13: 3}.items():
        name, args = calls[f-1]
        expected = "tensor_" + RECIPE if f in sites else "publish_vector_v1"
        if baseline and f in (3, 7):
            expected += "_borrow_1"
        check(name == expected and args.split(", ")[2] == "ptr " + issued[source],
              f"wrong seed or publication at {f}: {name}({args})")

    # The mask changes the direct checked adapter, not the math body.
    # Follow that adapter in its actual owner, including a folded-in SDK DSO.
    host = b1.calls(b1.objdump(output))
    candidate = bundle / record["candidate_soname"]
    if not sdk:
        shared.check_owners(output, sdk, [candidate])
    linked = host if sdk else b1.calls(b1.objdump(candidate))
    leaf = "__matcore_strict_tensor_v2"
    for f in (3, 8):
        shim = "__mdsl_native_" + calls[f-1][0]
        method = "strictIterateTensorInput" if baseline and f == 3 else "strictIterateTensor"
        targets = [n.removesuffix("@plt") for n in host[shim] if "SessionAbiV2" in n]
        check(len(targets) == 1 and f"SessionAbiV2{len(method)}{method}E" in targets[0] and
              leaf in b1.reachable(linked, targets), "wrong checked dispatch from " + shim)
    if sanitized:
        reached = {n.removesuffix("@plt") for n in b1.reachable(linked, [leaf])}
        check({"__asan_report_load4", "__asan_report_store4"} <= reached, "uninstrumented loan leaf")
    return record, calls


def exercise(driver, root, sdk, sanitized):
    root = root / "seed epochs"
    root.mkdir()
    source = reuse.comparison_source(root, "iterate_loans.mdsl")
    producer = (scalar.HERE / source.name).read_text()
    line = next(i for i, row in enumerate(producer.splitlines(), 1) if "auto seed =" in row)
    oracle = (f"constexpr unsigned seedLine = {line};\n" +
              (scalar.HERE / "strict_oracle.h").read_text() +
              (scalar.HERE / "iterate_loans.cpp").read_text())
    source.write_text(producer if sdk else producer + oracle)
    if sdk:
        # One ordinary caller object, independently linked to both realizations.
        cpp, obj = source.with_suffix(".cpp"), root / "caller.o"
        cpp.write_text(producer.split("static float decay", 1)[0] + oracle)
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-ffp-model=strict", "-ffp-contract=off", "-I", sdk / "include"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        b1.cmd([*clang, "-c", cpp, "-o", obj])

    baseline = None
    for label, flags in (("owned", []), ("loaned", ["--borrow-inputs"])):
        folder = root / label
        folder.mkdir()
        app = folder / "consumer"
        output = folder / "libepochs.so" if sdk else app
        if sdk:
            flags.append("--shared-region")
        b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "none", *flags, "-o", output])
        if sdk:
            b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", folder, "-o", app])
            shared.check_owners(app, sdk, [output])
        check(b1.cmd([app]) == "iteration seed epochs passed\n", label + " seed-epoch oracle")
        baseline = inspect(output, baseline, sdk, sanitized)


if __name__ == "__main__":
    driver, root, sdk = scalar.producer("iterate-loans")
    exercise(driver, root, sdk, b1.producer_sanitized(b1.cmd([driver, "--version"])))
