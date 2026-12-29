# Streamed columns: right-multiply comparison

Harness base `dd1739c8070dfb7ecb2e82d2919e85e388a720b0`. The independent
[stream study](../../../compiler/benchmarks/transition/stream.py) needs
the matching installed compiler and the shared issuer's `streamed` ledger.
Use [replay](../../../compiler/benchmarks/transition/replay.py) with
`--stream` and the original report digest. Neither older study selects T.

R, K, T and S issue the same runtime-count recurrence with distinct entry
names. T keeps R's full-state signature, structured body and checked control.
Only the scheduled contraction changes from row/column/reduction to
row/reduction/column. The harness checks increasing unit steps, actual load
indices, +0 initialization, separate f32 multiply and add, destination store
and state rotation. It also checks the connected arithmetic in both LLVM
stages. K carries the accumulator instead; S also shortens state storage.
The existing [C and D controls](transition-controls-v1.md) remain descriptive.

Keep both four-trip cells, independent rounded scalar oracle, ownership,
failure and FP checks. Relabel the sliced study's six-arm order S→T, F→S.
Per cell the primary elapsed-time ratios are **T/R, T/K**; secondary
T/S, S/R, S/K, K/R. R/C, K/C, T/C, S/C, C/D, T/D and S/D are descriptive,
not isolated overhead measurements. Keep the shared paired stability and
decision rules, including inconclusive outcomes.

Local checks: Python AST parsing, C++ order relabeling, each arm twice per
position and each directed within-round adjacency twice across 12 timed
rounds, Git whitespace. Integration owns compilation, preflight, replay
and timing. No execution or speed claim here.
