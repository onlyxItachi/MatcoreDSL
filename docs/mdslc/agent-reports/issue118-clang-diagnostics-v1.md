# #118: preserve physical Clang errors and associated notes

## Bounded correction and ownership

Three collectors previously retained only `FormatDiagnostic` text and discarded
all events below Error. Their callers did not reconstruct source coordinates or
related notes. This is diagnostics/usability, not a discovered incorrect
mathematical admission or generated result. [Issue #118](https://github.com/onlyxItachi/MatcoreDSL/issues/118)
is addressed by a private, noninstalled `ClosedClangDiagnostics` sink shared by
the in-memory region fixture, physical host admission and frozen-host emission.

Clang's own TextDiagnosticPrinter renders eagerly while its source manager,
language and preprocessor are alive. The sink owns the output string/stream and
options before the printer that references them. It forwards the source lifecycle
and counts every delivered diagnostic as before; failure is sticky. It displays
errors/fatals and associated following notes. Another non-note event or a source
boundary closes the group, so suppressed warnings do not contribute orphan notes.

Physical location prefixes are selected, not #line's presumed names. Snippet
line numbers are disabled because the pinned renderer otherwise uses presumed
line numbers there even with physical diagnostic prefixes. Carets remain.
Absolute-path canonicalization stays off, avoiding additional frozen-VFS lookups.
This is human diagnostic output, never authenticated source identity. No second
diagnostic parser, installed library/header, ABI promise, warning policy or
language/semantic authority is added. Original admission, snapshot/replay,
verification, ordering, numerical and failure/publication checks remain unchanged.
See the [independent source review](issue118-independent-review-v1.md) and pinned
[Clang renderer](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/clang/lib/Frontend/DiagnosticRenderer.cpp),
[text rendering](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/clang/lib/Frontend/TextDiagnostic.cpp).

## Pre-fix observations, with actual producer limits

Two real existing-driver invocations separately reproduced missing context:
an invalid included-template Value addition failed at host Sema, and an undefined
ordinary-host GNU alias beside a valid public region failed specifically at
frozen LLVM emission. Each returned 1 with empty stdout and absent output; neither
printed the relevant source coordinates/notes. Aggregate error counts did not
restore them. No target binary ran. The three collector sources matched canonical
`08be6ad3e71650fd0dd54e930d24ccb1025b53a4` byte-for-byte.

This reused driver's actual SHA-256 was
`3d0f7fd066c6d287b3a2a2e4410e5e70c52f78e7e6c42ea208fb75e7bd683d33`.
Its exact original link-time commit was not established; a newer configure-time
source binding is not that proof. The new CLI regression also failed against
these retained bytes for the expected missing physical location. This is not a
fresh canonical build or a qualification of the fix.

## Implementation and focused qualification

Initial author head `04bc79ab48d1fbd1f621c0238164d66273e3754c` retained separate
test-first and implementation commits. Normal merge `3732986bcc91134df395c99158b56afbadca8381`
included reviewed #136/#137 dependencies before qualification. At clean
`d8ca408520348b004825a3a62eb414de0f6467bb`, pinned native Clang/LLVM/MLIR 21.1.8
Release built ten actions with `nice -n 10`/two jobs. Three focused CTests passed,
zero skips: **508 admission checks, 180 host-context checks and the CLI cases**.

The tests mechanically distinguish:

- virtual fixture filename from the caller's unrelated identity string;
- ordered errors, warning-only successful admission and suppressed warning notes;
- actual locationless Clang driver error, with no invented coordinates/inspection;
- physical header, macro definition/expansion and template-instantiation locations
  under #line, with exact severity, note ordering and multiplicity;
- a real missing-header fatal and a genuine late frozen-CodeGen alias error/note;
- absent output after every real CLI failure, not successful target execution.

An independent reviewer found a test-harness false-pass risk: intentional compiler
refusal and sanitizer failure may both return 1. The same validator used for real
children now rejects actual sanitizer report lines, and its dedicated CI gate
uses scoped ASan/UBSan `exitcode=86` without changing existing sanitizer groups.
Two positive/seven negative synthetic controls exercise that exact predicate.
A first broad spelling check falsely rejected a valid source path containing
`AddressSanitizer-build`; that review counterexample was executed, retained and
corrected. At `b0ac1179653f31ea374af49fa2ea22168a1a337c`, the revised real CLI
CTest passed 1/1, and a separate direct invocation using that actual temporary
path spelling exited 0. The product collector did not change in these test fixes.
These synthetic controls do not introduce or prove a native memory defect.

The late-alias CLI test proves no executable publication. Empty returned LLVM IR
on that exact error is source-established by the entry clear and error return,
not directly asserted by this new test. Existing direct frozen-host tests cover
stale-IR clearing after input mutation. Do not inflate that coverage.

Raw evidence: `/var/tmp/mdslc-issue118.D4YlWOg6`, including baseline README,
exact command/status and producer receipts. Focused log/XML SHA-256:
`db496bc71e9144eed256ce644c31e0bfac73381c9b7217d858030fee82fa89ce` /
`565375e6f5f39d090e4c9796265aa94d738e7cec4e626e52172abe0ad28801b8`.
Revised CLI log: `a5d44ad6c412169ea316d3a596f5fd559d6e57cd0f767f0d18308d8b0dfb5e23`.
Independent review receipt: `d660dd681921d1693a1aab1f16e8229165d0f7651d30d56565dff8f323c81487`.

Broader regression, installed-source behavior, hosted Debug/sanitizer scopes and
final dependency integration remain required. No new target, source operation,
runtime behavior, GPU execution or performance claim follows from this repair.

## Completed local broader regression

At clean, frozen `bee0a13b05aa552fa7dff8d274c59ca10dd74998`, root refreshed
the configure-time source bindings and completed a normal nineteen-action build.
Release CTest ran serially with DEBUGINFOD_URLS empty for local symbolization:
**355/355 selected cases passed, zero failures/disabled/skips**, 1283.04 seconds.
Root parsed all 355 unique JUnit entries and their actual run status. Both
source-inaccessible package payloads, new diagnostics, native admission and GPU
issuer tests ran. No source or build mutation occurred during the selection.

The only exclusions were the historical unmarked `consumer.installed` and
`package.installed_c17_abi` scratch roots. Those directories were not adopted,
moved or deleted. This is not an unfiltered 357/357 claim or a replacement for
fresh installed consumer/C17 qualification in the final-head hosted suites.
Prior #121 direct package results retain their own source identity. P6/P7 SDKs
and timing evidence remain untouched; benchmark-harness tests are not a new
comparative measurement campaign.

Full log/XML SHA-256:
`4bcf8f4dccfcb894ef2f9ca0d3db13feaa16e24e218401cc1c12facc5a4534e7` /
`03b7325e3a2908ef5273de338a426d2e67dfb7f73a86afb900e5bcf524634adb`.
Final-head hosted Debug/ASan qualification, dependency integration and independent
receipt reconciliation remain gates; the Release result does not imply them.
