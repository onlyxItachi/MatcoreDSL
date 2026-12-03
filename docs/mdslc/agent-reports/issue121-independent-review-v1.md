# Independent source review: installed layout qualification (#121)

**Accepted for native package qualification, not for merge on this evidence
alone.** Reviewed `9cfb8e2d770f438852820e9ccae5027697d7d78d`,
`242314e7ee4df441f47f6893ff69ba7c0c30a665` and the Windows compatibility
fix `77c050d198bcd3fda5dfe4d732535f710dc79454`, based on canonical
`be27ee044c3e1cfa8114a422bffd04cde19d9e70`.

## Relocation and scratch ownership

Two production packaging corrections are necessary, not merely conveniences
in the tests: the installed Runtime target exported literal `include`; the
Unix planner's old relative loader path climbed exactly one directory even
when the configured BINDIR was nested. The revised destinations use the actual
INCLUDEDIR and the relative path from BINDIR to LIBDIR. The usual layout still
exports the prefix's `include` and uses `$ORIGIN/../lib` on ELF. No runtime
ABI, compiler semantics or public package format change.

I traced the producer's four effective, ordered directory fields through both
runners. They validate a private configure-time record before running the
install rules. The read is not an attestation of arbitrary build trees or
install scripts. Both tests still obtain their own fresh child under the
existing #110 owner/build/path contract; old data is neither adopted nor
deleted. Install children drop `DESTDIR` and `CMAKE_INSTALL_MODE`, stage
inside that child and move the installation. The one installed-header write
also checks resolved containment, no final symlink and a link count of one.
These checks assume a trusted producer and no hostile concurrent mutation.

The consumer checks the real selected package config in the relocated SDK
(prefix lookup for default lib, explicit directory for other lib layouts),
and follows the configured include directory for depfiles and the header
rebuild/no-op check. On Windows, DLL/tools and prerequisite metadata follow
BINDIR and DATADIR respectively; the import library follows LIBDIR. The C17
probe retains the header/call/export comparison and the executable's dynamic
reference check. The environment filter clears preload and removes inherited
ordinary search entries with directly visible Matcore runtimes while retaining
absolute provider-only directories. It does **not** authenticate every loader
resolution, system cache, hardware-capability subdirectory or hostile host;
nor does it retain a provider co-located in an excluded foreign-runtime entry.

## Compatibility falsifier and remaining gates

The first patch used `PureWindowsPath.is_reserved()`, removed in Python 3.15.
Using Python 3.15.0a7, I evaluated the tracked old and revised helper against
the same real default layout record, selecting the Windows path-check branch
in memory. `242314e` raised `AttributeError` before reaching installation,
even for `bin`; `77c050d` returned `bin, include, lib, share`. The new branch
uses `ntpath.isreserved` when available and an explicit older-interpreter
fallback, with component-level tests. This is synthetic Python evidence, not
native Windows path, loader or ABI execution.

The author's configure-only default and nested records and synthetic runner
tests do not replace installing the actual package. Require both installed
consumer and strict C17 payloads with default **and** nested layouts on Linux
and Windows, including relocation, real exports, rebuild/no-op and a clean
runtime search environment. The proposed Windows step keeps the original
ZIP/reports and checks two actually executed custom-layout JUnit cases.
No product build, install, GPU run or benchmark was launched by this reviewer.
No remaining source blocker identified for proceeding to those gates.

## Linux package evidence reviewed after execution

**The default and nested Linux packages pass this qualification. Proceed to
hosted testing; native Windows and final-head regression gates remain open.**
The producer used `e38c972aefdffb97d7935adae45d28dc5a2d2f91`, tree
`062285412a41adb278c52454d82548ff4e8d5c0d`. I inspected receipts and
retained packages, not new executions. All eight SHA-256 digests in the
external `linux-qualification-plan.md` matched the underlying files. The
default build finished 9/9 actions; the nested build started with an estimate
of 15 and finished 11/11. The focused JUnit contains three `run` tests, zero
failures/disabled/skips: package ownership/layout, vector (388 checks), and
CPU-only SASS (six tests). The package test's XML stdout is truncated; its
source contains 32 methods, two explicitly native-Windows-only.

| Actual relocated Linux payload | Default: bin/include/lib/share | Nested: libexec/matcore, sdk/include, vendor/libs, assets/data |
| --- | --- | --- |
| Consumer | `run-5czy683z` | `run-348dczfg` |
| Strict C17 | `run-jp38kgia` | `run-mlp_9qg4` |

The four distinct containers have the expected #110 marker owner, canonical
container and common producer-build identity. Each has its recorded fresh
child, a moved prefix with spaces and Unicode, and no remaining staging
directory. Both consumer caches' actual `MatcoreDSL_DIR` and expected config
file point to that child's own relocated `lib/cmake/MatcoreDSL` or
`vendor/libs/cmake/MatcoreDSL`. Both consumer logs reach the final
rebuild/no-op/semantic-capability PASS; both strict C17 logs reach the final
compile/link/run PASS with all 15 public exports. Static `readelf -d` on
**all four** installed planners shows `NEEDED libmatcore_runtime.so.0` and
only `$ORIGIN/../lib` (default) or `$ORIGIN/../../vendor/libs` (nested) for
RUNPATH. These are four direct payloads, not four additional JUnit cases or
a full Linux regression pass. DATADIR was configured/validated; there is no
Linux prerequisite-JSON payload. The existing two-iteration CLI smoke is not
comparative performance evidence. None of these checks establishes Windows
DLL/import-library placement, Windows loader behavior or ZIP contents.
