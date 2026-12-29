# Pack coordinates without unrolling time

**Packing four independent coordinates cut warm region latency by 32.58%
and 30.83% versus the same runtime-count loop.** The literal schedule
won against both dynamic arms. The checked C++ reference was quicker
still. This is one controlled **development SDK** experiment, not a new
production build, parity claim or automatic selection rule.

[Reproduction](../../../compiler/benchmarks/temporal/README.md) ·
[Step contract](../../mdslc/ITERATE_SCALAR_V1.md#pack-independent-coordinates) ·
[Previous, separately measured studies](temporal-expansion-20261229.md)

## Isolate a spatial decision

Every coordinate starts with the same input in every arm. Apply
`x = x*x + (-0.5f)` four times with separate strict FP32 rounding.
No cross-element reads. The generated entries read one dense rank-4
input, produce a new value, publish it and retain an independent
observation. Both dynamic entries receive 4 from the caller. The
[producer](../../../compiler/benchmarks/temporal/advanceR.mdsl) differs
between them only in the region name. The original Linalg body, time
dependency, control, count operand and ABI match. Five of 51 stages
differ: scheduled MLIR, tensor LLVM IR and manifest, linked math LLVM
IR and leaf manifest. Inspect the issued library, not just a schedule
string: the checked runtime reaches the packed loop **and** scalar
remainder in V. The linked path contains packed multiply/add without FMA.
This is reachable code, not a count of instructions retired.

Median ns per warm call (not isolated math):

| Arm | 2×3×4×17 | 2×95×8×67 |
|---|---:|---:|
| R — runtime count, ordinary carry | 1,322.35 | 344,075.25 |
| V — runtime count, pack four | 888.61 | 237,599.02 |
| L — literal, ordinary carry | 1,298.48 | 343,344.78 |
| U — literal, unroll four | 783.07 | 213,496.77 |
| C — checked fixed-four Clang C++ | 519.99 | 200,036.83 |
| D — disjoint arithmetic only, Clang C++ | 75.95 | 18,894.08 |

C includes analogous checks, snapshots, FP scope, publication, status
and observation. It does not reproduce every allocation, injected
failure or compiler provenance obligation. D does not implement those
obligations. Both use a separately compiled `-O3 -march=x86-64
-fno-fast-math -ffp-contract=off -fno-lto` arithmetic TU. Neither is
an industrial library. Do not subtract D to price orchestration.

## Paired results and controls

Ratios below are medians of within-row latency ratios [min, max], not
ratios of medians. V/R alone isolates the requested coordinate policy.
All 12 V/R pairs were lower for each shape, including both relative orders.

| Pair | Small | Large |
|---|---:|---:|
| V/R | .6742 [.6614, .6787] | .6917 [.6671, .7096] |
| U/L | .6055 [.5954, .6105] | .6223 [.6182, .6293] |
| R/L | 1.0207 [.9978, 1.0383] | 1.0006 [.9809, 1.0107] |
| V/U | 1.1323 [1.1172, 1.1500] | 1.1133 [1.0731, 1.1226] |

U/L also lower; R/L inconclusive. V/U higher: do not confuse an
improvement over R with beating U or proving *why* their schedules differ.
The gap to C motivates testing input snapshots separately. The table
does not tell us which cost dominates.

- One warm process on CPU 10, AMD Ryzen AI 9 HX 370, Linux x86-64,
  performance governor with boost, advisory exclusive heavy-work lock.
  32,768 calls per small batch, 128 per large. Each shape has a one-eighth
  warm-up UVLRCD and rows UVDLCR VLURDC LRVCUD RCLDVU CDRULV DUCVRL
  then reverse row order, same letters. Every position and directed
  within-row transition twice. Retain all 156 rows. Outside timing:
  issuance/linking, oracle construction and full post-check. Inside:
  synchronous call, status checks and result cleanup, last observation
  retained. Check complete outputs, held snapshot and guards per batch,
  not per repetition.
- Preregistered: each measured raw batch ≥1 ms; max/min ≤1.20 per arm
  per shape; thread time between .90 × raw and 1.01 × raw + 2 µs.
  Both arms must pass. Require every ratio ≤.95 for lower or every
  ratio ≥1.05 for higher; otherwise inconclusive. No repetitions removed
  or rerun. Minimum measured 2.395 ms; worst spread 1.035 or less.
- Independent recomputation from raw rows matched every verdict; V before
  vs after R gave small .6732/.6744 and large .6977/.6912. Shared
  workstation, **not** isolated: during the 23.32 s outer command (also
  includes compilation and checks), SMT sibling 22 added 12 busy ticks
  at 100 Hz, system page-ins from swap increased by three, no page-outs
  or OOM events, unchanged memory pressure total. No per-batch attribution.
- Check-only shifted alias, in-place, read/write rejection, zero with
  signed zeros/NaNs/subnormals, dynamic 1/2/9, high-bit refusal, empty
  domains and FP discriminators. See the [independent client](../../mdslc/agent-reports/temporal-spatial-client.md).
  The final shared header checks the V declaration in both TUs.

## Exact local record

Issuer `fb5ffd58eea47b42e75137f8494711457890228a`; uninstrumented
Clang/LLVM/MLIR 21.1.8 Release, scalar, no OpenBLAS. Reused the verified
relocated CTest installation: testing, ccache and compile-only GPU issuer
enabled, no accelerator execution. Installed driver machine text matched
the build. Harness `07e64a9552c168cf5a919144ca4ba761f71f9b0d`.
These local hashes identify the retained study under
`benchmark_reports/alpha-advancement-20261217/temporal-spatial`, not portable trust roots.

| Record | SHA-256 |
|---|---|
| SDK receipt (separate) | `8ee5b7e115855cd1d743c09996173bc00c9b028b07d584b15447a6a3f74c42f0` |
| PLAN.md | `690ec27c634270ee05a3d65690473670d7ff538a6810bc352a9d4c7929151b31` |
| campaign/report.json | `87663b1eef2ba7856922581fa924b641cdc76fa30e8270465f22039449688fe4` |
| campaign/measure.txt | `b37c4b060be04c1242f8b8aa61dc023a813bf56a548342eb892c88e2cf45d636` |
| qualified.json | `8aebca30cad1479607224f7d2981829b47937bb375086655e18bdafbdb7c795d` |
| cross-check.json | `ac3315ad0bf71df56cb4c4ecdf7f4f887b2b16e3cdfdee23768b5fcf15700677` |
