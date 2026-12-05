# Private pair outputs: LLVM mechanism proved, latency not qualified

The two existing private writable ranges now carry their proven alias contract
to LLVM. In the actual linked hybrid and source-native pair, LLVM removes the
running-accumulator stores from **both** reductions without changing strict
reduction order or contracting multiply/add. This is a demonstrated code-generation
improvement, **not a qualified latency improvement**. The small timing cell has
no demonstrated directional separation; the larger cell is inconclusive under
the unchanged preregistered stability gate. No favorable rerun was attempted.

## Controlled change

Old producer: `387b65cb1e0111def6b6904a31cd09f74c38b38f`, retained driver
`d1d549e231f91ce5f408852a65be3242ef89d50a5c13a305e2399665864300f4`.
New clean producer: `8af58bda4695914ec1e55222348a649843750216`, driver
`7c58504e07ae718791f24d8de558f284fa69040b09a96079a88d35e878ecfdc6`.
The old checkout subsequently contains documentation-only integration changes;
its original binary and build products were preserved, not rebuilt.

The only production source change is the pair issuer's narrowly checked LLVM
facts and their interface documentation. The actual LLVM arithmetic module
differs by exactly two `noalias` attributes: aligned output E and workspace
data arguments 22 and 29. Allocated bases, descriptor pointers and all inputs
remain unannotated. A/B/D may alias; disjoint windows may share an allocation.
Existing runtime-owned private allocations establish the writable-range facts.
No new source precondition, numerical permission, schedule, runtime policy,
machine ISA, production CLI option or default was introduced.

The fresh four-arm preflight independently verified identical Runtime and pair
adapter kit bytes, matching build settings, identical host `.text` within each
pipeline, unchanged region control and all five mathematical stages, exact
stock/source LLVM and complete object parity within each producer, and actual
public-entry-to-checked-pair-to-owning-wrapper reachability. Source closure,
derivation, recipe and new artifact identities remain bound. There are 55 frozen
files; the original source witness remains unchanged.

## What LLVM changed

Old linked wrappers kept an XMM accumulator but wrote it after every term.
New wrappers keep serial scalar sums across their four-term unroll and scalar
remainder, then write once per completed nonempty dot. Initial fills/seed loads
remain. Separate `mulss`/`addss`, increasing K for the producer and increasing N
for the consumer, and no FMA remain. The observed
unroll also changes from two to four, wrapper size from `0x5de` to `0x709` bytes
and stack reservation from `0xb8` to `0xf8`; timing cannot attribute a difference
solely to store removal. These are static instruction observations, not retired
instruction, traffic or cycle measurements.

See the independent [linked-code review](../../mdslc/agent-reports/strict-pair-private-output-linked-mechanism-v1.md).

## Measurement and result

Same coherent 21.1.8 Release, Linux x64 baseline ISA, OpenBLAS off, Ryzen AI 9 HX
370, Linux 7.0.0-44, logical CPU 2, one thread. No concurrent local build/test or
benchmark ran. All arms compile the same absolute `pure_pair.mdsl`, with prefix
A publication/owning observation, private C and final E publication/observation.
All use `strict-fused-pair`, baseline shims and no tile request:

| Arm | Pipeline | Pair producer |
| --- | --- | --- |
| A | hybrid | old |
| B | hybrid | new private-output facts |
| C | mlir-native | old |
| D | mlir-native | new private-output facts |

Two Williams blocks `ABDC BCAD CDBA DACB` per cell; 64 unique launch tokens,
64 warmups and 320 measured aggregates total. Each process contributes five
aggregates; results are retained until after timing and verified against the
independent strict oracle and ordered observable trace. Time includes the whole
region call and result retention, not just the kernel. All samples are kept.

The preregistered minimum is 1 ms per aggregate; every arm's raw max/min must
be at most 1.20. Direction requires all eight row-paired ratios to cross the
five-percent threshold. These gates were not revised after measurement.

| M/K/N/P; calls/aggregate | Minimum aggregate | Raw max/min A / B / C / D | Verdict |
| --- | ---: | --- | --- |
| 2/3/4/2; 8192 | 5.174007 ms | 1.043471 / 1.043804 / 1.052985 / 1.059228 | Gates pass; no contrast demonstrates direction |
| 33/35/37/31; 256 | 4.705888 ms | 1.418089 / 1.609655 / 1.646783 / 2.040126 | All contrasts INCONCLUSIVE |

Small-cell new/old hybrid B/A ratios span 0.991873–1.030154; native D/C spans
0.989983–1.016624. The larger-cell descriptive B/A spans 0.694720–0.966109 and
D/C spans 0.671759–1.000154, but **neither is a qualified speedup**. Do not pool
these data with the previous fused/unfused run or use them to erase its negative
result. No default-selection, BLAS parity or other-workload claim follows.

## Retained evidence

Local campaign root:
`/home/hamza-usta/mdslc-work/mlir-native-optimization-v1/`.
Generated evidence stays outside Git; these identities locate the exact records.

| Artifact | SHA-256 |
| --- | --- |
| `preflight-private-outputs-8af58bd/evidence.json` | `565fd9b2d82f3b86ed39f648d85374f2501c7c7b98bdae1ac2f7897b526aebb3` |
| `timing-private-outputs-8af58bd/evidence.json` | `24711a99ac11bd7bbd7378caf72e6d13aa903906e136bd3e14a97dca2678a7ed` |
| New normal pair LLVM | `85b145347f2b3e1713ff00288f2293c86fd36af82952b327a4e73da0186682e6` |
| New complete normal pair object | `06f9a47fd581341628bc41b9e8c1a1093d96fc0ca5628ccc42171aed5a7e970f` |
| New stock candidate DSO | `d4bedc02f1fbaecc0cab599f9b6933e85d55aada63c04f2f74520c396534009a` |

Before timing: nine pair leaf/ASan/negative/object/issuer tests and four source
proposal/fault/execution/benchmark-analysis tests passed (no skips). Full
regression, installed-package and hosted qualification are separate gates, not
inferred from the timing receipt. The independent
[raw-result review](../../mdslc/agent-reports/strict-pair-private-output-timing-review-v1.md)
reconstructed every sample and identity; it did not diagnose the cause of the
large-cell spread. Its slowest samples had no recorded context switches, and
thread time followed wall time closely, so long off-CPU gaps do not explain it.

This addresses a concrete missing backend fact using LLVM's existing optimizer,
not a private machine optimizer. The independent strict AVX2 source connection
can proceed; an inconclusive scalar-pair timing is not a reason to postpone it.
