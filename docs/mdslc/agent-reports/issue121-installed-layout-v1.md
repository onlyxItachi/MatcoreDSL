# #121: qualify the configured installed layout

Candidate on canonical base `be27ee044c3e1cfa8114a422bffd04cde19d9e70`.
Two production packaging corrections in
`9cfb8e2d770f438852820e9ccae5027697d7d78d`: export the runtime's actual
install include directory, and compute the Unix planner's loader path from the
installed executable directory to the installed runtime directory. Previously
the export said `include` and the planner climbed exactly one parent. No
compiler semantics, driver overrides, ABI or default layout change.

Both installed tests read the same configure-time record from the *producer
build*, not an installed manifest or caller-supplied layout. The four ordered
UTF-8 `key=value` lines carry CMake's effective directory values, including
inherited DATADIR. This is a private test input, not a public package format or
an installer for untrusted build scripts. Before install, the runners reject
absolute, drive, UNC, parent-traversing or ambiguous CMake spellings. Ordinary
relative components (including spaces and Unicode) remain usable. These checks
do not prohibit other destinations in production CMake.

The #110 fresh owned run child remains mandatory. Only the install child drops
`DESTDIR` and `CMAKE_INSTALL_MODE` so that staging stays in that child and files
are copied. Both tests now physically move their stage before using it. The
consumer keeps default prefix discovery; for non-`lib` destinations it names
the relocated package directory explicitly. In both cases it checks the actual
config path. Header edits and no-op/rebuild checks, the C17 export/call/dynamic
reference comparisons, and Windows recursive COFF checks remain in place.
On Windows the runtime DLL/tools, import library, and prerequisite JSON use
BINDIR, LIBDIR and DATADIR respectively. Compiler staging is still separate.
Installed execution excludes inherited Matcore runtime search entries without
removing provider-only directories needed by opt-in external OpenBLAS.

Author checks (Linux; not native package qualification):

- `python3 -B compiler/tests/package/run_installed_test_root_safety_tests.py
  --cmake /usr/bin/cmake`: 29 passed, 2 native-Windows-only skipped
  (31 methods). Real entry points stop at a synthetic install-script sentinel:
  nested paths reach it; malformed/missing fields and path escapes do not.
  The child sees neither staging override but retains the synthetic provider
  environment value. No product is installed by these checks.
- Configured two native Clang 21.1.8 Release producers, no product builds.
  Default `bin,include,lib,share`: generated Runtime include
  `${_IMPORT_PREFIX}/include`, planner `$ORIGIN/../lib`. Nested
  `libexec/matcore,sdk/include,vendor/libs,assets/data`: generated
  `${_IMPORT_PREFIX}/sdk/include`, `$ORIGIN/../../vendor/libs`. The generated
  layout records contain the respective exact four values.
- Independent review found that Python 3.15 removed
  `PureWindowsPath.is_reserved()`. The runner now uses `ntpath.isreserved`
  on 3.13+ and the older pathlib device-name check only on older versions.
  A host-independent test exercises positive directory names and reserved
  Windows components. The full synthetic suite passed on Linux with both
  Python 3.12.13 (fallback) and 3.15.0a7 (new API): 30 passed, 2 native
  Windows-only skips per interpreter, 32 methods each.

Native default and custom execution of *both* installed tests, Linux and
Windows, remains an integration gate. The hosted Windows step freezes the
original ZIP/reports before reconfiguring the same authenticated Release build
for the custom tuple; only the two scratch installs use the new layout. It
retains a separate JUnit file. No native Windows execution, C17 ABI result,
performance evidence, or exhaustive layout support is inferred from this
author check.
