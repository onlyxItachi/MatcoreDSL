# Strict pair versus unfused math: qualified bounded latency improvement

For the registered private-intermediate two-GEMM source at M/K/N/P =
**33/35/37/31**, the complete fused implementation used **38.1–40.0% less
whole-region wall time on hybrid and 39.0–42.0% less on MLIR-native** than
the corresponding unfused strict-scalar implementation. These are the range
of eight paired comparisons, not confidence intervals or a general speedup.
The small cell was inconclusive; neither larger-cell pipeline-to-pipeline
comparison established a directional difference.

## What was compared

The [protocol](strict-pair-mkn-four-way-protocol-20261206.md) was registered
in `b5a5338` before either new timing. All four arms use the same clean producer
`c1f1fcd2d89fe70229d8913d040072a6421eb96b`, coherent LLVM/Clang/MLIR 21.1.8,
Release, baseline x86-64, baseline private shims and forced `generated-strict`.
The producer passed its own 28/28 affected and 370/370 full local tests without
skips before this measurement; exact-head hosted integration is a separate gate.

| Arm | Pipeline | Optimization | Actual mathematical implementation |
| --- | --- | --- | --- |
| A | hybrid | none | Two checked strict-scalar GEMMs |
| B | hybrid | strict-fused-pair | Row-panel pair with both postbuffer M/K/N contractions |
| C | mlir-native | none | Two checked source-derived strict-scalar GEMMs |
| D | mlir-native | strict-fused-pair | Source-derived pair with the same M/K/N recipe |

The unchanged `pure_pair.mdsl` publishes/observes prefix A and final E; C is
private and unobserved. Both original source guard and numerical frontiers
remain. This is not the original fixture with an observed intermediate, not
an AVX2 request, and not the unqualified column-peeling prototype. Both strict
reductions retain increasing scalar order, separately rounded f32 multiply/add
and the rounded intermediate. Existing runtime/provider/default paths did not
change. This measures the complete fused implementation: it does not isolate
loop order, SIMD, fusion, allocation removal or one instruction's contribution.

## Measurement and results

One invocation of the existing runner's `--phase fusion`: CPU 2 on AMD Ryzen
AI 9 HX 370, Linux x64 7.0.0-44, glibc 2.43, one thread, two Williams blocks,
64 token-bound fresh processes, 320 measured aggregates and 1,351,680 verified
measured region calls. Each process has a checked warmup. Root observed no
competing heavy process immediately before and after this run; this is not an
exclusive-host guarantee. No exclusions, reruns or historical pooling.

The unchanged acceptance rule requires every arm to meet the 1 ms aggregate
floor and raw max/min <= 1.20. Then all eight paired ratios must be <= 0.95
or >= 1/0.95 to claim a direction. The protocol supplies all source/artifact
pins and measurement parameters; the independent review reconstructs the raw
commands and unrounded ratios.

| M/K/N/P | Minimum aggregate | A / B / C / D raw max/min | Result |
| --- | ---: | --- | --- |
| 2/3/4/2 | 5.251669 ms | 1.061994 / 1.548276 / 1.555735 / 1.065078 | All four contrasts INCONCLUSIVE |
| 33/35/37/31 | 2.821314 ms | 1.095217 / 1.079802 / 1.058216 / 1.111115 | All arms pass floor and stability |

For the larger cell:

| Paired ratio | Range | Registered conclusion |
| --- | --- | --- |
| B/A, hybrid fused/unfused | 0.599826–0.618976 | Lower latency, 38.1–40.0% |
| D/C, native fused/unfused | 0.579625–0.610306 | Lower latency, 39.0–42.0% |
| C/A, native/hybrid unfused | 1.015672–1.061758 | No directional separation |
| D/B, native/hybrid fused | 0.994258–1.023710 | No directional separation |

Per-process mean region latencies span A 18.161–18.612 us, B 11.164–11.409 us,
C 18.697–19.282 us and D 11.177–11.598 us. These descriptive ranges do not
replace the paired acceptance rule.

## Artifact, execution and review evidence

Raw local receipt: `mdslc-work/mlir-native-optimization-v1/timing-pair-mkn-four-way-c1f1fcd/evidence.json`,
SHA-256 `7fbc2507e1f6b4f55811780d9329ffc6803776383bbe3a722863a3c6165ad4f6`.
It retains 106 successful commands and 45 frozen files. Root and an independent
reviewer rehashed every file, reconstructed 64 launches and checked all samples.
The [independent receipt review](../../mdslc/agent-reports/strict-pair-mkn-four-way-receipt-review-v1.md)
traces the actual forced scalar argument and fail-closed dispatcher, not merely
the existence of scalar code. It checks loaded owners, complete source/stock
LLVM and object equality, all retained math sidecars, both contractions and
owner-reachable wrapper instruction equality. This is static call-path plus
physical receipt evidence, not per-launch candidate telemetry.

The separate [old/new pair comparison](mlir-native-pair-row-contiguous-20261206.md)
failed stability in both cells. This successful four-way result answers a
different question and does not repair that result or isolate M/K/N's benefit.
The earlier [original-pair comparison](mlir-native-strict-pair-20261205.md)
is historical negative evidence, not pooled into this run.

**No BLAS parity, faster automatic policy, general fusion, new target or
MLIR-native-over-hybrid advantage is claimed.** Keep the current defaults.
The next mechanism worth qualifying is the separately inspected fixed
output-column peel: it retains full-tile accumulators but increases `.text`
and adds a wrapper-to-leaf call; their cost is unmeasured. Its
[object review](../../mdslc/agent-reports/strict-pair-column-peel-object-review-v1.md)
is compile-only; it has not earned execution or performance authority.
