"""One stacked-opacity program, standalone or as a relocated SDK consumer."""
import os
from pathlib import Path
import shutil

import reuse
import scalar
import shared

b1 = scalar.b1


def exercise(driver, root, sdk, sanitized):
    root = root / "field compositing"
    root.mkdir()
    source = reuse.comparison_source(root, "iterate_field_user.mdsl")
    caller = source.with_suffix(".cpp")
    for name in ("iterate_field_user.h", "strict_oracle.h", caller.name):
        shutil.copyfile(scalar.HERE / name, source.parent / name)
    producer = (scalar.HERE / source.name).read_text()
    source.write_text(producer if sdk else producer + "\n" + caller.read_text())

    app = root / "composite"
    output = root / "libcomposite.so" if sdk else app
    flags = ["--shared-region"] if sdk else []
    b1.cmd([driver, source, *scalar.FLAGS, "--optimization", "none", *flags, "-o", output])
    bundle = Path(str(output) + ".mdslc-private")
    record = reuse.checked_binding(output)
    b1.require(record["optimization"] == "none", "unexpected field schedule")
    if sdk:
        receipt = b1.fields(bundle / "shared-region.manifest")
        b1.require(receipt["library_sha256"] == b1.sha(output) and
                   receipt["source_candidate_sha256"] == record["dso_sha256"] and
                   receipt["soname"] == output.name, "wrong field library binding")
        clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-O2",
                 "-ffp-model=strict", "-ffp-contract=off", "-I", sdk / "include"]
        if sanitized:
            clang.append("-fsanitize=address,undefined")
        obj = root / "caller.o"
        b1.cmd([*clang, "-c", caller, "-o", obj])
        b1.cmd([*clang, obj, output, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
        shared.check_owners(app, sdk, [output])
    else:
        shared.check_owners(app, None, [bundle / record["candidate_soname"]])
    b1.require(b1.cmd([app]) == "iteration field compositing passed\n", "field oracle did not finish")
    return output


if __name__ == "__main__":
    driver, root, sdk = scalar.producer("iterate-field-user")
    exercise(driver, root, sdk, b1.producer_sanitized(b1.cmd([driver, "--version"])))
