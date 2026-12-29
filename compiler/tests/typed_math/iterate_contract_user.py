"""Rank-three grid transport as a standalone program and external SDK consumer."""
import os
from pathlib import Path
import shutil

import reuse
import scalar
import shared

b1 = scalar.b1


def inputs(root, sdk):
    root = root / "grid transport"
    root.mkdir()
    source = reuse.comparison_source(root, "iterate_contract_user.mdsl")
    caller = source.with_suffix(".cpp")
    for name in (source.with_suffix(".h").name, "strict_oracle.h", caller.name):
        shutil.copyfile(scalar.HERE / name, source.parent / name)
    producer = (scalar.HERE / source.name).read_text()
    source.write_text(producer if sdk else producer + "\n" + caller.read_text())

    return source


def exercise(driver, root, sdk, sanitized, *, source=None, policy="none"):
    source = source or inputs(root, sdk)
    root = source.parent.parent
    caller = source.with_suffix(".cpp")
    label = "transport" if policy == "none" else "carried"
    app = root / label
    output = root / ("lib" + label + ".so") if sdk else app
    flags = ["--shared-region"] if sdk else []
    b1.cmd([driver, source, *scalar.FLAGS, "--optimization", policy, *flags, "-o", output])
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    b1.require(record["optimization"] == policy, "unexpected transport schedule")
    if sdk:
        receipt = b1.fields(bundle / "shared-region.manifest")
        b1.require(receipt["library_sha256"] == b1.sha(output) and
                   receipt["source_candidate_sha256"] == record["dso_sha256"] and
                   receipt["soname"] == output.name, "wrong transport library binding")
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-ffp-model=strict", "-ffp-contract=off", "-I", sdk / "include"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        obj = root / (label + ".o")
        b1.cmd([*clang, "-c", caller, "-o", obj])
        b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
        shared.check_owners(app, sdk, [output])
    else:
        shared.check_owners(app, None, [bundle / record["candidate_soname"]])
    b1.require(b1.cmd([app]) == "iteration grid transport passed\n", "transport oracle did not finish")
    return output


if __name__ == "__main__":
    driver, root, sdk = scalar.producer("iterate-contract-user")
    exercise(driver, root, sdk, b1.producer_sanitized(b1.cmd([driver, "--version"])))
