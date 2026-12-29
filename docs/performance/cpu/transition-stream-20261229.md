# Moving independent columns inside the reduction

**Local development evidence, 2026-12-29 UTC.** Four dependent right
multiplications, X[H,K] and fixed A[K,K]. The new explicit
[`stream-columns`](../../mdslc/GENERAL_TENSOR_EXECUTION_V1.md#stream-independent-contraction-columns)
request (T) retains full-state storage. Instead of finishing column j
before starting j+1, it advances all columns of one row at fixed k.
It initializes each destination with FP32 +0 and still visits k in
increasing order, separately rounding multiply then add. This is not
a parallel reduction. No reassociation, FMA, arithmetic intrinsics or target-width
assumption. No change in default or inference from dimensions.

## What changed, and what ran

R (ordinary schedule), K (carried scalar accumulator), T and S (row-local
time traversal plus carried accumulator) use the same single runtime
iteration site with count four. All read both tensors, check the transition,
publish, own the final observation and report status. T vs R changes
structured loop order using upstream [Linalg interchange](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/Transforms/Interchange.cpp#L40-L86).
T vs K also changes the representation of the reduction. S additionally
changes the spare storage and time traversal. The private dispatch tag is
16908830 for the three full-state arms, 16908831 for S.

C is the checked Clang implementation with copies, one spare row and
similar successful effects, not an identical failure or allocator contract.
D is direct arithmetic with valid disjoint storage. Both call the same
`directTransition` TU from the separately compiled checked wrapper or
consumer, with `-O3 -march=x86-64 -fno-fast-math
-ffp-contract=off -fno-lto`. These are descriptive controls, not estimates
of dispatch cost. See the [arm definitions](../../mdslc/agent-reports/stream-controls-v1.md)
and [original study](transition-20261229.md).

I checked the object and matching linked arithmetic in
`__matcore_strict_tensor_v2`, and separately the shared C++ arithmetic
function. Static bytes and instruction counts:

| Arm | Bytes | mulss / addss | mulps / addps |
| --- | ---: | ---: | ---: |
| R | 960 | 3 / 3 | 0 / 0 |
| K | 686 | 5 / 5 | 0 / 0 |
| T | 1182 | 3 / 3 | 2 / 2 |
| S | 830 | 5 / 5 | 0 / 0 |
| Direct C++ math | 596 | 3 / 3 | 2 / 2 |

The T object also has five memset relocations. Packed arithmetic
appeared through lowering and backend optimization, not hand-written
SIMD. A **separate** three-site direct-build oracle at that compiler revision
stepped through packed multiply and add in all three blocks under GDB
and terminated normally with a passing oracle. It was not the timed
executable. No trace identifies the branches taken in the timed rows or
isolates the contributions of packing, locality or zeroing.

## Measurement contract

One retained comparison application. Ryzen AI 9 HX 370, Linux x86-64,
CPU 10 pinned, performance governor, shared workstation exclusion;
SMT sibling 22 not reserved (15 user ticks observed). No swap-out or
OOM in the interval. Separate check then a single measurement of the
preflight executable without codegen or relinking, 04:55:32–34 UTC.
The first preflight setup needed its missing parent directory created
before launch. No timing retry.

Warm successful calls only. Input setup, independent rounded oracle,
post-batch bit, guard, ownership and identity checks outside the interval.
R/K/T/S/C include per-call status checks and keep the last observation
alive past the timer. D has neither; the harness checks its output after timing.
For each cell: warm-up with 1/8 the repetitions, then 12 balanced rows.
8,192 calls/batch at 5 × 9; 32 at 127 × 33. Order including warm-up:
`RKTSCD RKDTCS KTRSDC TSKCRD SCTDKR CDSRTK DRCKST DRCKST CDSRTK SCTDKR TSKCRD KTRSDC RKDTCS`.

Both arms must pass: CPU and timing checks, measured batches ≥1 ms,
max/min ≤1.20, thread time between 90% of wall and 101% + 2 µs.
Report median [min, max] of **paired within-row raw time ratios**.
Lower requires all 12 ≤0.95; higher requires all 12 ≥1.05.
Anything else is inconclusive. No pooling.

## Complete region times and paired contrasts

Median ns/call (\* fails stability).

| H × K | R | K | T | S | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small-5x9 | 1250.2* | 1176.9 | 1059.5* | 1207.3 | 1134.8 | 801.1 |
| large-127x33 | 235515.9 | 180959.2 | 96809.8 | 184902.5* | 90899.3 | 93986.7 |

| Paired time | 5 × 9 | 127 × 33 |
| --- | --- | --- |
| T/R | 0.8470 [0.8026, 0.9750] inconclusive | 0.4101 [0.3783, 0.4421] lower |
| T/K | 0.9037 [0.8918, 1.2265] inconclusive | 0.5332 [0.4525, 0.6072] lower |
| T/S | 0.8928 [0.8491, 1.2725] inconclusive | 0.5276 [0.4275, 0.5899] inconclusive |
| S/R | 0.9217 [0.7662, 1.0009] inconclusive | 0.7796 [0.7086, 0.9523] inconclusive |
| S/K | 1.0367 [0.9626, 1.1318] inconclusive | 1.0206 [0.8630, 1.2357] inconclusive |
| K/R | 0.9344 [0.7949, 0.9529] inconclusive | 0.7686 [0.7029, 0.8894] lower |
| R/C | 1.1029 [1.0847, 1.3635] inconclusive | 2.5997 [2.2626, 2.8718] higher |
| K/C | 1.0353 [0.9509, 1.0839] inconclusive | 1.9808 [1.7381, 2.3807] higher |
| T/C | 0.9333 [0.9273, 1.3294] inconclusive | 1.0741 [0.9331, 1.2019] inconclusive |
| S/C | 1.0620 [1.0018, 1.0972] inconclusive | 2.0376 [1.7605, 2.4866] inconclusive |
| C/D | 1.4177 [1.3971, 1.4280] higher | 0.9692 [0.9244, 1.0926] inconclusive |
| T/D | 1.3250 [1.2955, 1.8811] inconclusive | 1.0205 [0.9875, 1.1628] inconclusive |
| S/D | 1.5052 [1.4013, 1.5669] higher | 1.9507 [1.8689, 2.3897] inconclusive |

Only the larger case supports T over R and K. Large K barely passed
(1.198020 spread). S failed (1.224035), so even a large apparent T/S
difference is inconclusive. Small R and T failed (1.259281, 1.440240).
Neither comparison between T and external C++ establishes a win, loss
or equivalence. No crossover, parity, release or schedule-selection claim.

## Reproduction and evidence identities

Use the [installed procedure](../../../compiler/benchmarks/transition/README.md)
with `stream.py` and `replay.py --stream`. Release, Clang/LLVM/MLIR
21.1.8, OpenBLAS OFF, generated-strict MLIR-native. The retained
`transition-stream` receipts are local, not inputs to trust or execute.
All 156 batches were independently checked. The plan preceded timing.

| Identity | Revision or SHA-256 |
| --- | --- |
| Compiler | `4464baf377d85e4d3f18189e633a857f690db2e9` |
| Study and replay | `8fa4b63ebfdef7c8d659f9b29d9f422e86eca632` |
| Installed SDK receipt | `b589649fc8b0eb4f630b0aa3c588ea6ed864a2c1ab35ded7ff879c9ca4983de1` |
| Separate trace receipt | `b1ce50b1d8a6cac32c3a43eca1c6e70f0b5c03a15fb3e22d1e2ce4bf66890140` |
| Preflight report | `b967ad4c84b61c2a0ee5e765bed745ffec99cd2cefad690359474ca235424a29` |
| Plan | `da6527c3473a2936746101d16b7f97e1372fff6e58e69c1df8248f2011708a52` |
| Measured report | `d987e780b55acdabe41bb203294f689f9fa1f43d216ce1d52212f804afc93c1a` |
| Raw | `1afcd1622f8f2080fdf920a5bd236ec4e4007437a145abf39756131ce105fa15` |
