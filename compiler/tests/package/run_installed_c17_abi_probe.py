#!/usr/bin/env python3

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys


# Keep even rejected invocations read-only with respect to the source checkout.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installed_test_layout import InstallLayout, scratch_install_environment, without_runtime_overrides
from installed_test_scratch import prepare_test_root


EXPORT_PATTERN = re.compile(
    r"MATCORE_RUNTIME_API\s+matcore_status_v0\s+"
    r"(matcore_runtime_[A-Za-z0-9_]+)\s*\(",
    re.MULTILINE,
)
CALL_PATTERN = re.compile(r"\b(matcore_runtime_[A-Za-z0-9_]+)\s*\(")


def run(
    command: list[str],
    *,
    capture: bool = False,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        env=environment,
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        raise RuntimeError(f"command failed ({result.returncode}): {command}")
    return result


def exported_symbols(header: Path) -> set[str]:
    symbols = set(EXPORT_PATTERN.findall(header.read_text(encoding="utf-8")))
    if not symbols:
        raise RuntimeError(f"no MATCORE_RUNTIME_API exports found in {header}")
    return symbols


def called_symbols(source: Path) -> set[str]:
    return set(CALL_PATTERN.findall(source.read_text(encoding="utf-8")))


def dynamic_undefined_symbols(executable: Path, nm: str) -> set[str]:
    output = run(
        [nm, "-D", "--undefined-only", "--format=posix", str(executable)],
        capture=True,
    ).stdout
    symbols: set[str] = set()
    for line in output.splitlines():
        fields = line.split()
        if fields:
            symbols.add(fields[0].split("@", 1)[0])
    return symbols


def coff_imported_symbols(executable: Path, readobj: str) -> set[str]:
    output = run([readobj, "--coff-imports", str(executable)], capture=True).stdout
    return set(CALL_PATTERN.findall(output))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cmake", required=True)
    parser.add_argument("--producer-build-dir", required=True)
    parser.add_argument(
        "--test-root", required=True,
        help="owned scratch container; each run is retained in a new child",
    )
    parser.add_argument("--c-compiler", required=True)
    parser.add_argument("--nm", default="nm")
    parser.add_argument("--readobj", default="llvm-readobj")
    args = parser.parse_args()

    source = Path(__file__).resolve().with_name("installed_c17_abi_probe.c")
    test_root, producer_build = prepare_test_root(
        args.test_root,
        args.producer_build_dir,
        owner="installed-c17-abi",
        repository=Path(__file__).resolve().parents[3],
    )
    layout = InstallLayout.read(producer_build)
    is_windows = os.name == "nt"
    stage = test_root / "install-staging"
    prefix = test_root / "relocated strict C prefix ünicode"

    run(
        [
            args.cmake,
            "--install",
            str(producer_build),
            "--prefix",
            str(stage),
        ],
        environment=scratch_install_environment(),
    )

    stage.rename(prefix)
    bindir = prefix / layout.bindir
    includedir = prefix / layout.includedir
    libdir = prefix / layout.libdir
    header = includedir / "matcore" / "runtime_c.h"
    runtime = (
        bindir / "matcore_runtime.dll"
        if is_windows
        else libdir / "libmatcore_runtime.so"
    )
    import_library = libdir / "matcore_runtime.lib"
    if (
        not header.is_file()
        or not runtime.is_file()
        or (is_windows and not import_library.is_file())
    ):
        raise RuntimeError(
            "installed runtime package is incomplete: "
            f"header={header.is_file()} runtime={runtime.is_file()} "
            f"import_library={import_library.is_file() if is_windows else 'n/a'}"
        )

    exports = exported_symbols(header)
    calls = called_symbols(source)
    if calls != exports:
        raise RuntimeError(
            "strict C probe and installed header export sets differ: "
            f"missing calls={sorted(exports - calls)}, "
            f"unknown calls={sorted(calls - exports)}"
        )

    executable = test_root / ("installed-c17-abi-probe.exe" if is_windows else "installed-c17-abi-probe")
    if is_windows:
        run(
            [
                str(Path(args.c_compiler).resolve()),
                "/TC",
                "/std:c17",
                "/W4",
                "/WX",
                f"/I{includedir}",
                str(source),
                str(import_library),
                f"/Fe{executable}",
            ]
        )
        dynamic_symbols = coff_imported_symbols(executable, args.readobj)
    else:
        run(
            [
                str(Path(args.c_compiler).resolve()),
                "-std=c17",
                "-pedantic-errors",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(includedir),
                str(source),
                "-L",
                str(libdir),
                "-lmatcore_runtime",
                "-Xlinker",
                "-rpath",
                "-Xlinker",
                str(libdir),
                "-o",
                str(executable),
            ]
        )
        dynamic_symbols = dynamic_undefined_symbols(executable, args.nm)
    missing_dynamic_references = exports - dynamic_symbols
    if missing_dynamic_references:
        raise RuntimeError(
            "linked strict C probe does not retain references to every public "
            f"runtime export: {sorted(missing_dynamic_references)}"
        )

    environment = without_runtime_overrides(os.environ.copy())
    if is_windows:
        environment["PATH"] = os.pathsep.join(filter(None, (str(bindir), environment.get("PATH"))))
    # The ELF probe already links with the relocated runtime's explicit rpath.
    execution = run([str(executable)], capture=True, environment=environment)
    if execution.stdout.strip() != "installed strict C17 ABI probe: PASS":
        raise RuntimeError(
            "installed strict C ABI probe returned unexpected output:\n"
            f"{execution.stdout}"
        )

    print(
        "installed C17 ABI: compile/link/run PASS; "
        f"authenticated {len(exports)} public exports"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
