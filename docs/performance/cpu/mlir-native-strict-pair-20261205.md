# Source-derived strict pair: controlled whole-region comparison

**Result: the fixed row-panel fusion increased latency on the larger measured
cell in both pipelines. The smaller cell is inconclusive.** This is a retained
negative result, not a reason to alter numerical permissions or select fusion
automatically. Native versus hybrid did not establish directional separation.

## Exact experiment

Clean source `387b65cb1e0111def6b6904a31cd09f74c38b38f`, coherent LLVM/Clang/MLIR
21.1.8 Release, Linux x64 baseline ISA, OpenBLAS and GPU execution disabled.
AMD Ryzen AI 9 HX 370, Linux 7.0.0-44, glibc 2.43, logical CPU 2 pinned, one
actual thread. No concurrent build, test or benchmark during measurement.

All arms compile `compiler/benchmarks/mlir_native/pure_pair.mdsl`: publish and
observe saved A, compute `C=A*B; E=C*D`, then publish and observe E. C is never
observed. The original observable-C experiment is a different workload; do not
pool its results. Baseline private shims, no output-tile request:

| Arm | Compiler pipeline | Optimization |
| --- | --- | --- |
| A | hybrid | none |
| B | hybrid | strict-fused-pair |
| C | mlir-native | none |
| D | mlir-native | strict-fused-pair |

The preregistered runner/contract is in the benchmark directory. Each cell has
two Williams blocks `ABDC BCAD CDBA DACB`, eight fresh processes per arm, one
warmup and five measured aggregates per process. Every launch has its own
128-bit receipt token. All 64 launches, 64 warmups and 320 measured aggregates
are retained. A process mean is total measured wall time divided by total calls;
the eight contrasts pair processes within their Williams row.

Whole-region time includes checked allocation, dispatch, computation, publication,
owning observation and moving Results into pre-reserved retention. Results remain
alive until after timing. The independent rounded strict oracle and prefix/output
checks run outside the timer. This is not isolated kernel throughput.

Every measured aggregate must be at least 1 ms; each arm's raw aggregate maximum/minimum
must be at most 1.20. Directional separation requires all eight paired ratios to
cross the predefined five-percent threshold. No failed gate was relaxed.

## Results

| M/K/N/P; calls per aggregate | Minimum aggregate | Raw max/min A / B / C / D | Qualification |
| --- | ---: | --- | --- |
| 2/3/4/2; 8192 | 5.222298 ms | 1.050901 / 1.085949 / 1.060973 / **1.315482** | All contrasts inconclusive |
| 33/35/37/31; 256 | 4.612828 ms | 1.192606 / 1.181740 / 1.127753 / 1.168146 | Floor and stability pass |

| Contrast | Larger-cell eight-pair ratio range | Verdict |
| --- | ---: | --- |
| B/A: hybrid fused / unfused | 1.194145–1.305279 | Higher latency |
| D/C: native fused / unfused | 1.158470–1.295971 | Higher latency |
| C/A: native / hybrid, unfused | 1.000434–1.119079 | No demonstrated directional separation |
| D/B: native / hybrid, fused | 1.002692–1.096002 | No demonstrated directional separation |

Ranges are observations, not confidence intervals. Failure to establish separation
does not prove equivalence. These results qualify these artifacts, two shapes and
one CPU only; they are not general fusion, target, HPC parity or default-policy claims.

## Artifact and independent review

The four actual public entries reach the intended checked Session adapter and
local scalar/pair wrapper. Native C/D bind the same source closure and canonical
Runtime. Each native arithmetic LLVM module and complete object matches its
stock counterpart. Forty-five frozen identities remained unchanged. The native
graph changes from three reads/two checked products/nine branches to three reads/
one compound checked pair/eight branches, retaining completion and both frontiers.
The receipt's loader resolution is not per-launch invocation instrumentation.

Independent reconstruction and binary inspection:
[review](../../mdslc/agent-reports/mlir-native-pair-timing-independent-review-v1.md).
Four focused candidate/proposal/fault/public-driver tests passed at this producer
before timing; comprehensive and hosted qualification are separate gates.

Retained local receipt (not committed generated output):
`/home/hamza-usta/mdslc-work/mlir-native-optimization-v1/timing-fusion-387b65c/evidence.json`.

| Identity | SHA-256 |
| --- | --- |
| Raw receipt | `211a24515319b0d9709b04875478acea0170ba3de1b6a379e845c9fb6c2a85b2` |
| Driver | `d1d549e231f91ce5f408852a65be3242ef89d50a5c13a305e2399665864300f4` |
| Source | `a2d17eb97ffe5f63d121203394d3d5397982984c2ccb8eff3a725ffd839095c5` |
| Protocol | `ed494ae7b94a89c522938a264f8cf9c902a4d008492d89328cdfd006eaeda6db` |
| Runner | `c3ed8e9e471c18bdd9958236a0674c162e251a7ea2b3c39b7d42e37f0e46b8b5` |

## Next discriminating experiment

Static inspection of these actual linked leaves found that both scalar and pair
keep accumulators in XMM registers. The scalar writes once per completed dot;
the pair writes the running total after every reduction term. On the larger
shape this implies 80,586 versus 2,244 arithmetic-loop store instructions,
excluding fills. These are instruction counts, not measured traffic or cycles.
The pair computes each producer row once; there is no observed recomputation.

The runtime already owns mutually disjoint private output and workspace, separate
from the input values, but the pair's flattened LLVM arguments do not expose that
fact. Test whether narrowly transferring this existing contract to the two aligned
data arguments lets LLVM eliminate the extra stores. Do not assume descriptor
identity proves no-alias, constrain input-input aliasing, or change arithmetic,
row-panel scheduling, guards or FP handling. First falsifier: inspect actual
linked loops for the expected store elimination; then run a fresh matched
comparison if warranted. This hypothesis does not causally explain the entire
recorded slowdown. Panel bookkeeping, layout and locality remain alternatives.
