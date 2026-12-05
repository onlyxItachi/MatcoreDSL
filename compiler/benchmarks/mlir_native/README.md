# Two-GEMM pipeline comparison (premeasurement protocol)

Question: on one pinned Linux x64 CPU, what whole-source-region cost changes
when MLIR owns orchestration, with identical scalar strict GEMM bodies? Then,
does source-proven publication/read forwarding remove a measurable cost?
No BLAS comparison, new numerical permission, automatic policy or target claim.

First run the baseline A/C comparison, before implementing the MLIR optimization:
two blocks of `A C C A`, `C A A C`, `A B B A`, `B A A B` with the same two cells,
sample policy and interpretation gates below. A/B measures the existing hybrid
forwarding mechanism as a control for whether the repeated snapshot is worth
targeting; it does not attribute every timing difference to memcpy alone.
Inspect costs and preserve any regression. The
factorial comparison is a separate subsequent run, never pooled with baseline.

Four binaries then compile the same `two_gemm.mdsl` using one exact producer:
hybrid/none (A), hybrid/publication-read-forwarding (B), mlir-native/none (C),
mlir-native/publication-read-forwarding (D). The original witness is unchanged.
The explicit publication and owning observations remain in every realization.
The structured read rewrite removes one snapshot and its allocation/copy work, not the
publication or observation. Confirm the actual checked call and body transport,
including equal stock/source-issued leaf instructions, before timing.

Cells M/K/N/P=2/3/4/2 (8192 calls per aggregate), 33/35/37/31 (256 calls).
Allocate inputs and reserve Result storage before the timer. Measure region call
and moving each owning Result into reserved storage; verify every observation
after the timer, then retire owners. Allocation inside calls, copies, dispatch
and preemption count. This is neither isolated kernel throughput nor an
allocator-neutral result. Use deterministic exactly representable inputs and
an independent strict scalar oracle; reject mismatched output or failure traces.

One process provides one warmup and five measured aggregates. Pin it to one
allowed CPU. CLOCK_MONOTONIC wall time is primary; thread time, context switches,
affinity and loader-resolution/artifact hashes are diagnostics. Resolution is
not a claim that every listed library was mapped during measurement. Scrub
loader injection variables identically for all compiler/inspection/run children.
Require byte-identical issued leaf LLVM and stock/source object text/relocations
before timing; do not infer a matched kernel from its candidate name.
No per-sample rejection,
outlier trimming or retry-until-fast. Retain all raw commands, source/tool/output
identities and failures. Do not run builds or other benchmark lanes concurrently.

For each cell, run two complete blocks of these four orders:
`A B D C`, `B C A D`, `C D B A`, `D A C B`.
Every variant occupies every position within each block. This balances positions
and directed within-row neighbors; process startup/cache/thermal history is not
fully controlled. All five samples from each process contribute to its latency.

Correctness/artifact failure, missing samples or affinity drift -> INVALID.
Any measured aggregate below 1ms or per-variant max/min of raw per-call aggregate
latencies >1.20 -> INCONCLUSIVE.
Otherwise report full per-variant ranges and paired ratios C/A, D/B, B/A, D/C
per row. A ratio consistently <=0.95 in both blocks supports a bounded lower
latency result; consistently >=1/0.95 supports higher latency. Mixed categories
or ratios crossing 1 -> no demonstrated directional separation, not equivalence.
No confidence interval or broader performance policy follows. Negative results
remain valid engineering evidence. These thresholds precede measurement.

## Private ABI shim experiment (separate, preregistered)

`--phase shims` compares C (MLIR-native, optimization none, default shim codegen)
against E (same, explicit `--native-shims optimized`). It changes only the
compiler-owned bridge/status accessor's eligibility for existing final LLVM
optimization. Original-host frontend arguments, source, source-derived control,
scalar math, candidate DSO bytes, numerical scopes, checks and effects stay fixed.
Require all private-bundle hashes to match, including the DSO. Before timing,
inspect the real read bridge: C calls the status accessor and `memcpy`; E still
calls checked Session::read but neither redundant call. If LLVM inlines the
bridge, inspect its actual control body instead of requiring a redundant symbol.
Required by-value ABI
copies may remain. This code difference does not itself prove saved cycles.

Use the same two cells, samples, retention, pinning, floor, stability and 5%
direction rules above; two blocks of `C E E C`, `E C C E` (16 processes per cell,
eight per variant, eight paired E/C ratios). Incomplete rows invalidate analysis.
Do not pool with earlier experiments, retry until favorable, or change thresholds
after observing results. Neutral/inconclusive results do not block connecting
the existing qualified tiled/peeled schedules in a separate comparison.

## Connecting the existing schedules (separate, preregistered)

`--phase schedules` keeps all shim profiles at baseline and semantic optimization
at none. C is native scalar; T/U are hybrid/native output-tiled 5x3; V/W are
hybrid/native output-tiled-peel-n 5x3. Five-by-three is a previously exercised
boundary/tail configuration, not a tuned or recommended optimum. Match the
actual leaf LLVM, Transform program, scheduled payload and object instructions
within T/U and V/W. Keep the same source, publication/read/owning observations,
CPU, workload cells, numerical contract and measurement rules above.

For each cell run two blocks, each with ABBA then BAAB for these pairs in order:
T/U, V/W, T/V, U/W, C/U. Report U/T and W/V as matched-schedule pipeline effects;
V/T and W/U as peeling effects; U/C as native tiled-versus-scalar realization.
The latter changes iteration order across independent outputs, not scalar K
order, and is not an isolated peeling comparison. Require all five variants to
pass the same stability/floor gates, retaining every sample. There are 80
processes per cell, with eight ratios per listed comparison. No schedule
selection policy, optimality, BLAS parity or wider hardware claim follows.
