# Rotor ledger: installed consumer example

Base `b6bcc214477a7960c992c03c4f303f34d087bdc8`. Adapted the independent
[rotor ledger](../../../compiler/examples/rotor_ledger/README.md) for
manual use. The declaration, producer and scalar reference match the
original inputs byte for byte. The caller now checks both successful and
failed prefixes, the last effect, source diagnostics and missing as well
as retained snapshots. No compiler, build or CI changes.

Source checks: all five original hashes matched the frozen input list.
Counted ten cases and cross-checked the trace table and physical lines
against the producer. Checked local link targets in the example and
[guide](../WRITING_REGIONS.md). The public `Result` exposes the last
successful operation, not a separate completion index. The native emitter
numbers `complete()` after the 13 operations; the session updates the
effect frontier only on successful publication or observation.

No builds, executable tests or timings in this handoff. The integration
owner must run the documented baseline and fused/retired commands with
the matching installed SDK; prior runs of the independent client do not
validate the revised checker.

## Integration owner's external run, 28 December 2026 UTC

Ran the revised example at `c723aee5abb16fc1f33b9bb832b43658e5ec6b37`
with a relocated development SDK from `c5d483526aaa49a2480f6ad1d409e22eed8e80a5`
(Linux x86-64 Release, testing on, scalar Clang/MLIR 21.1.8,
OpenBLAS off; accelerator issuer built, no accelerator requested).
This checks these consumer sources, not a later compiler revision.

Both separately linked clients passed all ten cases, including both
late failures with one publication and observation still live. The
source context matched across policies. The unfused tensor leaf
sites 3,4,5,6,7,11 became 7,11 under fusion plus retirement. The
failure trace still distinguished sites 3,10,12. Rechecked all 51/52
issued stage hashes, generated DSOs, linked callers and SDK paths.
No latency, target support or blanket zero-allocation claim.

Local receipt SHA-256:
`01b372327e99f81c101ae4f6f54a31644b9f02ef3e26910248347727ceb9a45a`.
Post-run file checks recorded in `rotor-client-v1-verified.json`:
`58eaccea477268c6657fc547e41a229bccf973121eb84ce08d97d507270f6732`.
