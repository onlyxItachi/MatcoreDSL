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
