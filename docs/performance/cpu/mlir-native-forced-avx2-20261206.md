# Source-native strict AVX2: small-case regression, larger case inconclusive

One preregistered comparison completed on producer
`1a03c881262821c915862376a39d5ffa9f7a3775`. The forced AVX2 recipe has
**higher whole-region latency on the small workload in both pipelines**.
The larger workload's recorded ratios favor AVX2, but every arm fails the
unchanged raw-stability gate: **all larger-cell comparisons are inconclusive**.
No rerun, trimming, pooling, automatic dispatch or default change followed.

## Controlled experiment

Coherent Clang/LLVM/MLIR 21.1.8 Release, Linux x64, Ryzen AI 9 HX 370,
logical CPU 2, one thread, stock scalar installation, OpenBLAS off. No local
build/test/benchmark was run concurrently by this campaign. Desktop/background
activity is not eliminated; no fixed-frequency or isolated-machine claim follows.

| Arm | Compiler pipeline | Explicit strict candidate |
| --- | --- | --- |
| A | hybrid | scalar MNK |
| B | hybrid | AVX2 row-contiguous MKN |
| C | mlir-native | scalar MNK |
| D | mlir-native | AVX2 row-contiguous MKN |

All four compile the exact original `compiler/benchmarks/mlir_native/two_gemm.mdsl`
and `measure.h`, with optimization `none`, baseline native shims and no output
tiles. C is published and observed, then read back before the late D read;
E is subsequently published and observed. This is **not** the pure-pair fixture
used by the fusion/private-output experiments. Timed results remain retained
until independently checked after the measured interval. Whole-call latency,
including resource/effect orchestration, is measured, not isolated kernel time.

Two Williams blocks (`ABDC BCAD CDBA DACB`) per cell produce 64 fresh launches,
64 warmups and 320 timed aggregates. Small M/K/N/P=2/3/4/2 uses 8192 calls per
aggregate; large 33/35/37/31 uses 256. Every aggregate must last at least 1 ms;
each arm's raw maximum/minimum must be at most 1.20. Direction requires all
eight row-paired ratios to cross the preregistered five-percent threshold.
No gate was changed after seeing the data.

## Results

| Cell | Minimum aggregate | Raw max/min A / B / C / D | Qualified result |
| --- | ---: | --- | --- |
| Small | 5.906917 ms | 1.123863 / 1.172349 / 1.175539 / 1.145456 | B/A and D/C higher latency; C/A and D/B no demonstrated direction |
| Large | 2.292499 ms | 1.268495 / 1.316637 / 1.913165 / 1.290915 | All contrasts INCONCLUSIVE |

Small B/A ratios span 1.290277–1.401662; D/C spans 1.238903–1.401701.
The complete forced recipe is about 29.0–40.2% higher latency in hybrid and
23.9–40.2% higher in native across the eight registered contrasts. These are
observed contrast ranges, not confidence intervals or a universal slowdown.

Large descriptive B/A ratios span 0.413794–0.514573 and D/C spans
0.424921–0.500786. They are retained to explain the research direction, **not
qualified speedups**. This run does not establish a pipeline latency advantage,
BLAS parity, a crossover threshold or a policy for another shape or machine.

## Actual executed mechanism and boundaries

Before timing, an independent preflight verified all 49 frozen file identities,
the forced policy bytes 2/7/2/7, actual library owners and public-entry-to-checked-
adapter-to-local-wrapper paths. Scalar and AVX2 source-issued LLVM and complete
objects equal their respective qualified stock recipe artifacts. The native
control and structured-region graphs are identical between C and D. A separate
129-column source report executed both forced AVX2 sites on CPU 2 with exact
FP restoration; timed public calls themselves are not report-instrumented.

Strict increasing scalar K, separate rounded f32 multiply/add, original guards,
failure prefixes, owning observations and the immutable witness remain intact.
Only the isolated mathematical artifact has AVX2 attributes. No FMA or numerical
relaxation was introduced.

The [linked-wrapper inspection](../../mdslc/agent-reports/mlir-native-avx2-reached-wrapper-codegen-v1.md)
explains an important qualification: the 256-bit loop begins at 32 columns.
That earlier inspection names b1c27cb addresses; independent comparison found
the corrected reached wrappers have identical normalized instructions, not
identical DSO identities or absolute addresses.
The small cell uses XMM/scalar paths; only the first GEMM in the large cell can
reach the YMM loop. These are static path deductions, not dynamically counted
instructions. B/A and D/C change schedule, ISA, optimization recipe, unrolling
and memory access together. They do not isolate the cost/benefit of SIMD alone.

The [reached capability-guard inspection](../../mdslc/agent-reports/mlir-native-avx2-per-gemm-isa-probe-v1.md)
also finds three CPUIDs and one XGETBV on each successful forced-AVX2 GEMM
legality path; scalar legality executes neither. This is another static
mechanism included in the whole-call contrast, not a measured attribution of
the slowdown. No guard was cached, hoisted or removed. Any later guard-cost
experiment must preserve CPU/OS-state validity and original failure frontiers.

## Reproducibility and qualification

Local campaign root: `/home/hamza-usta/mdslc-work/mlir-native-optimization-v1/`.
The corrected producer is clean at the exact revision above; the older b1c27cb
producer failed a shared-parser diagnostic test in hosted ARM CI and is not
substituted here. Its incomplete local run is retained separately.

| Artifact | SHA-256 |
| --- | --- |
| `build-avx2-v2/bin/mdslc-region` | `4b1e3d24621f5048cd3bc2fe27979ff15ae769b7c1934859855b4c94f3820c13` |
| `preflight-native-avx2-1a03c88/evidence.json` | `919b99ddc3f93de80d72f43d505b3f9482063fbe16fbfc66356c2691e63a071a` |
| `timing-native-avx2-1a03c88/evidence.json` | `40cfecbb688b8c6715851d53df0e50e45aff4ddb7656cefd36694353ea434834` |
| Focused five-test log | `af66f2cae22bafd9c3ae394ec8a5f7138d31ac1a198e6d8f7cf8623ae1fede1f` |
| Related thirty-test log | `a4d84cb520079fde069c315c692224ac844292ab81518857aef1b8041d77db21` |

Before timing, 5/5 focused and 30/30 related tests passed without skips,
including source execution, physical selection, actual generated-code gates and
installed relocation. All 117 recorded preflight/compilation/inspection/launch
commands in the timing receipt succeeded. Full-suite, hosted and canonical
integration qualification are separate gates, not inferred from this experiment.

The justified next scheduling question is whether the already legal strict
row-contiguous traversal benefits the two real contractions **inside the private
row-panel pair**. That is a separate derived recipe and experiment; it must not
reuse this run as its measurement or erase the existing pair regression.
