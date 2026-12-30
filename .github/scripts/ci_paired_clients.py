"""Overlap audited direct and private SDK clients in one CTest, only on scalar builds."""

import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

LABEL = "^mdslc_ci_pair$"
PREFIX = "driver.typed_math_"
SDK = "_installed_relocated"
SHORT_SDK = set("gemv scalar vector rank3 matrix dense snapshot view2 axis closure general".split())
CLIENTS = SHORT_SDK | set("reuse map_sum mapped_input map_pair map_chain project_chain root_maps scalar_chain".split())
SDK_CLIENTS = CLIENTS | {"carry_reductions", "borrow_inputs", "retirement"}
HARDWARE = {"frontend.mlir_native_avx2_report", "driver.mlir_native_avx2"}


def inventory(command):
    tests = json.loads(subprocess.check_output([*command, "--show-only=json-v1"]))["tests"]
    rows = {t["name"]: (t.get("command"), {p["name"]: p["value"] for p in t["properties"]})
            for t in tests}
    if not rows or len(rows) != len(tests):
        raise ValueError("empty or duplicate CTest registration")
    return rows


def same_producer(cmd, build, install):
    args = cmd[2:]
    if not install:
        return args == ["--driver", str(build / "bin/mdslc-region")]
    # GEMV puts --cmake first. Require exactly one of each option in either order.
    if len(args) != 6 or set(args[::2]) != {"--install-build", "--cmake", "--bindir"}:
        return False
    options = dict(zip(args[::2], args[1::2]))
    return options["--install-build"] == str(build) and options["--bindir"] == "bin"


def validate(full, serial, paired, build, *, release=False):
    if serial.keys() & paired.keys() or serial | paired != full:
        raise ValueError("CTest partition changed the selected tests")
    # The long direct ASan tests remain serial. Their private installations
    # fit in the shorter SDK lane; that lane has one manifest lock.
    direct = SDK_CLIENTS if release else CLIENTS
    expected = {PREFIX + op for op in direct} | {PREFIX + op + SDK for op in SDK_CLIENTS}
    standalone = {PREFIX + op for op in SDK_CLIENTS - direct}
    if paired.keys() != expected:
        raise ValueError(f"unexpected paired clients: {sorted(expected ^ paired.keys())}")
    for name in sorted(expected | standalone):
        cmd, props = full.get(name, (None, {}))
        install = name.endswith(SDK)
        op = name.removeprefix(PREFIX).removesuffix(SDK)
        lock = "mdslc_sdk_install" if install else "mdslc_direct_client"
        timeout = 240 if install and op in SHORT_SDK else 600
        isolated = (props.get("RUN_SERIAL") is True if name in standalone else
                    not props.get("RUN_SERIAL") and props.get("RESOURCE_LOCK") == [lock])
        if (not cmd or len(cmd) < 4 or Path(cmd[1]).name != op + ".py" or
                not same_producer(cmd, build, install) or not isolated or
                props.get("TIMEOUT") != timeout or props.get("DISABLED") or
                props.get("WILL_FAIL") or props.get("PASS_REGULAR_EXPRESSION") or
                any(k.startswith(("SKIP_", "FIXTURES_")) or k == "DEPENDS" for k in props)):
            raise ValueError(f"invalid direct/installed test: {name}")


def hardware_skip(name, row, release_serial):
    if len(row) != 2:
        return False
    _, props = row
    if props.get("DISABLED"):
        return False
    code, pattern = props.get("SKIP_RETURN_CODE"), props.get("SKIP_REGULAR_EXPRESSION")
    if name in HARDWARE:
        return code == 77 and not pattern
    # The full Release inventory also exercises ISA-conditional CPU clients.
    # Do not inherit those skip rules for ASan or for either paired lane.
    if not release_serial:
        return False
    if name.startswith(("generated_cpu.strict_isa.", "generated_cpu.output_pattern.")):
        return ((code == 77 and not pattern) or
                (code is None and pattern == ["SKIP strict ISA"]))
    return (code == 77 and not pattern and
            (name.startswith("generated_cpu.reassociate_") or
             name in {"runtime.cpu.packed_avx512", "platform.closed_fp_environment.v1",
                      "driver.program_reassociate"}))


def check_report(path, rows, *, release_serial=False):
    cases = ET.parse(path).findall("testcase")
    if len(cases) != len(rows) or {c.get("name") for c in cases} != set(rows):
        raise ValueError(f"missing or duplicate results in {path}")
    failed = []
    for case in cases:
        name = case.get("name")
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(name)
        elif (case.get("status") == "notrun" and case.find("skipped") is not None and
              hardware_skip(name, rows[name], release_serial)):
            print(f"Hardware skip (not a pass): {name}")
        elif case.get("status") != "run" or case.find("skipped") is not None:
            failed.append(name)
    if failed:
        raise ValueError(f"failed or missing executions: {failed}")


def run(build, selector):
    base = ["ctest", "--test-dir", str(build), "--no-tests=error", "--output-on-failure"]
    release = selector == "--full-release"
    required = set()
    if not release:
        # Compare against the actual unfiltered registration. A stale selector
        # and its matching count can omit a new *serial* client while all
        # paired names and the partition still agree.
        registered = inventory(base)
        required = {name for name in registered
                    if name.startswith(("frontend.mlir_native_", "driver.mlir_native_", PREFIX))}
        base += ["-R", selector]
    # Never run two CTest processes at once: this build owns one install manifest.
    serial = [*base, "-j1", "-LE", LABEL]
    paired = [*base, "-j2", "-L", LABEL]
    all_tests, rest, clients = map(inventory, (base, serial, paired))
    missing = required - all_tests.keys()
    if missing:
        raise ValueError(f"sanitizer selector omitted registered tests: {sorted(missing)}")
    validate(all_tests, rest, clients, build, release=release)
    reports = Path(tempfile.mkdtemp(dir=build, prefix="native-ctest-"))
    print(f"Verified {len(all_tests)} tests: {len(rest)} serial + {len(clients)} paired. {reports}", flush=True)
    # An ordinary failure in the first group must not suppress the second.
    errors = []
    for label, command, rows in (("serial", serial, rest), ("paired", paired, clients)):
        path = reports / (label + ".xml")
        status = subprocess.run([*command, "--output-junit", str(path)]).returncode
        if status < 0:
            raise SystemExit(f"Interrupted CTest ({label}): {status}")
        if status:
            errors.append(f"{label}: CTest exited {status}")
        try:
            check_report(path, rows, release_serial=release and label == "serial")
        except (ValueError, OSError, ET.ParseError) as error:
            errors.append(f"{label}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])
