"""Schedule one audited direct and one private SDK client on a rebuilt ASan tree."""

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


def validate(full, serial, paired, build):
    if serial.keys() & paired.keys() or serial | paired != full:
        raise ValueError("CTest partition changed the selected tests")
    expected = {PREFIX + op + suffix for op in CLIENTS for suffix in ("", SDK)}
    if paired.keys() != expected:
        raise ValueError(f"unexpected paired clients: {sorted(expected ^ paired.keys())}")
    for name, (cmd, props) in paired.items():
        install = name.endswith(SDK)
        op = name.removeprefix(PREFIX).removesuffix(SDK)
        lock = "mdslc_sdk_install" if install else "mdslc_direct_client"
        timeout = 240 if install and op in SHORT_SDK else 600
        if (not cmd or len(cmd) < 4 or Path(cmd[1]).name != op + ".py" or
                not same_producer(cmd, build, install) or
                props.get("RUN_SERIAL") or props.get("RESOURCE_LOCK") != [lock] or
                props.get("TIMEOUT") != timeout or props.get("DISABLED") or
                props.get("WILL_FAIL") or props.get("PASS_REGULAR_EXPRESSION") or
                any(k.startswith(("SKIP_", "FIXTURES_")) or k == "DEPENDS" for k in props)):
            raise ValueError(f"invalid direct/installed test: {name}")


def check_report(path, rows):
    cases = ET.parse(path).findall("testcase")
    if len(cases) != len(rows) or {c.get("name") for c in cases} != set(rows):
        raise ValueError(f"missing or duplicate results in {path}")
    failed = []
    for case in cases:
        name = case.get("name")
        if case.find("failure") is not None or case.find("error") is not None:
            failed.append(name)
        elif (name in HARDWARE and rows[name][1].get("SKIP_RETURN_CODE") == 77 and
              not rows[name][1].get("SKIP_REGULAR_EXPRESSION") and
              case.get("status") == "notrun" and case.find("skipped") is not None):
            print(f"Hardware skip (not a pass): {name}")
        elif case.get("status") != "run" or case.find("skipped") is not None:
            failed.append(name)
    if failed:
        raise ValueError(f"failed or missing executions: {failed}")


def run(build, selector):
    base = ["ctest", "--test-dir", str(build), "--no-tests=error", "--output-on-failure", "-R", selector]
    # Never run two CTest processes at once: this build owns one install manifest.
    serial = [*base, "-j1", "-LE", LABEL]
    paired = [*base, "-j2", "-L", LABEL]
    all_tests, rest, clients = map(inventory, (base, serial, paired))
    validate(all_tests, rest, clients, build)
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
            check_report(path, rows)
        except (ValueError, OSError, ET.ParseError) as error:
            errors.append(f"{label}: {error}")
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])
