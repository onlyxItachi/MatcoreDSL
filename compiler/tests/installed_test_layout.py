"""Effective producer destinations for the two disposable installed-package tests."""

import ntpath
import os
from pathlib import Path, PureWindowsPath
from typing import NamedTuple


def reserved_windows_component(part: str) -> bool:
    # Work component-by-component: e.g. "a:b" is an invalid component even
    # though ntpath treats it as a drive-qualified path, not a reserved name.
    if ":" in part:
        return True
    if hasattr(ntpath, "isreserved"):  # Python 3.13+
        return ntpath.isreserved(part)
    # Older pathlib handles DOS device names, not these other reserved forms.
    return (part.endswith((" ", ".")) or any(c in '<>"|?*' or ord(c) < 32 for c in part)
            or PureWindowsPath(part).is_reserved())


class InstallLayout(NamedTuple):
    bindir: Path
    includedir: Path
    libdir: Path
    datadir: Path

    @classmethod
    def read(cls, build: Path) -> "InstallLayout":
        # Written beside the producer's install rules at configure time. Do
        # not guess from CMakeCache (e.g. DATADIR may inherit DATAROOTDIR).
        lines = (build / "mdslc-installed-test-layout.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if len(lines) != len(cls._fields):
            raise ValueError("invalid producer install layout record")
        paths = []
        for field, line in zip(cls._fields, lines):
            name, sep, value = line.partition("=")
            win = PureWindowsPath(value)
            if (name != field or not sep or not value or win.anchor
                    or ".." in win.parts or "\\" in value
                    or any(c in value for c in (';', '"', '${', '$<', '$ENV{', '$CACHE{', '\0'))
                    or any(PureWindowsPath(p).drive for p in win.parts)):
                raise ValueError(f"unsafe producer install layout: {line!r}")
            if os.name == "nt" and any(reserved_windows_component(p) for p in win.parts):
                raise ValueError(f"unsafe Windows producer install layout: {line!r}")
            paths.append(Path(value))
        return cls(*paths)


def scratch_install_environment() -> dict[str, str]:
    # --prefix must name the actual owned staging tree, and installed files
    # (including the header the consumer will edit) must not link to sources.
    env = os.environ.copy()
    env.pop("DESTDIR", None)
    env.pop("CMAKE_INSTALL_MODE", None)
    return env


def without_runtime_overrides(environment: dict[str, str]) -> dict[str, str]:
    """Keep external providers (e.g. OpenBLAS), not inherited Matcore runtimes."""
    env = environment.copy()
    env.pop("LD_PRELOAD", None)
    windows = os.name == "nt"
    key = "PATH" if windows else "LD_LIBRARY_PATH"
    names = ("matcore_runtime.dll",) if windows else (
        "libmatcore_runtime.so", "libmatcore_runtime.so.0",
    )
    if key in env:
        paths = env[key] if windows else env[key].replace(";", os.pathsep)
        env[key] = os.pathsep.join(
            entry for entry in paths.split(os.pathsep)
            if Path(entry).is_absolute() and not any((Path(entry) / n).is_file() for n in names)
        )
        if not env[key]:
            del env[key]
    return env
