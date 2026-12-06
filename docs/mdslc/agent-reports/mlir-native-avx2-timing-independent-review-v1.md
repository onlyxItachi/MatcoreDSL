# Forced strict AVX2: independent raw timing review

The original observable-C two-GEMM source ran once on corrected producer
`1a03c881262821c915862376a39d5ffa9f7a3775`. On the small input the combined
AVX2/row-contiguous recipe had higher whole-call latency in **both** pipelines.
All larger-input comparisons are inconclusive. This review parsed retained
commands/artifacts, not a rerun, new physical probe or additional measurement.

Campaign evidence: `timing-native-avx2-1a03c88/evidence.json`, SHA-256
`40cfecbb688b8c6715851d53df0e50e45aff4ddb7656cefd36694353ea434834`;
untimed `preflight-native-avx2-1a03c88/evidence.json`,
`919b99ddc3f93de80d72f43d505b3f9482063fbe16fbfc66356c2691e63a071a`.
Both used the original source/oracle, corrected Release driver
`4b1e3d24621f5048cd3bc2fe27979ff15ae769b7c1934859855b4c94f3820c13`, and CPU 2.

All 117 timing-receipt commands succeeded. I rehashed all 49 frozen files,
confirmed the separate 129-column physical selection probe's successful
stdout, and checked the four compile commands and loader owners. A/B use
hybrid stock scalar/AVX2; C/D use source-native scalar/AVX2. Each actual host
has the forced 2/7/2/7 constructor operand in its reachable shell and a path
from public entry through the checked GEMM to the requested local wrapper.
The native structured and control graphs are byte-identical across C/D; each
native LLVM and complete object matches its own stock recipe. All but two
normalized-path file hashes also match the corrected preflight: C/D host
ELFs were freshly linked with new private RUNPATHs; their corresponding
host `.text` is unchanged. The timed products were independently checked.

I compared the [earlier linked wrappers](mlir-native-avx2-reached-wrapper-codegen-v1.md)
with the corrected timing stock and native wrappers, removing absolute
instruction addresses and canonicalizing symbolic targets. All 188 scalar
and 226 AVX2 instruction lines match within their recipes, retaining symbolic
branch offsets and data operands. Thus the 32-column YMM threshold also holds
here; the historical ELF addresses/DSO hashes are not identities for this run.
Static shape/path deductions are not dynamic instruction counts.

Each cell has two complete `ABDC BCAD CDBA DACB` blocks. All 64 process
records match consecutive command indices 47–110, actual argv/CPU, successful
exit and six stdout observations: one warmup and five measured aggregates.
I reconstructed all 320 measured windows (1,351,680 verified source calls) and
eight row-paired ratios per contrast; none were discarded. The fixed 1 ms
floor, all-arm raw max/min ≤1.20, and all-eight 5% direction rules give:

| M/K/N/P | Minimum measured window | Raw spreads A/B/C/D | B/A; D/C (wide/scalar latency) | C/A; D/B (native/hybrid) |
|---|---:|---|---|---|
| 2/3/4/2 | 5.906917 ms | 1.123863 / 1.172349 / 1.175539 / 1.145456 | 1.290277–1.401662; 1.238903–1.401701: both higher | 0.988249–1.056686; 0.962998–1.035842: neither separates |
| 33/35/37/31 | 2.292499 ms | 1.268495 / 1.316637 / 1.913165 / 1.290915 | 0.413794–0.514573; 0.424921–0.500786: **inconclusive** | 0.918738–1.157167; 0.926446–1.099401: **inconclusive** |

Large-cell thread-time spreads are also high (1.266/1.317/1.913/1.291);
recorded switches do not establish a cause or justify excluding a window.
The workload includes publication, owning observation and resource handling.
Schedule, ISA, unrolling and memory access change together. No isolated SIMD
effect, larger-cell speedup, crossover, equivalence or default-policy claim.
Local full-suite and hosted qualification remain separate from this result.
