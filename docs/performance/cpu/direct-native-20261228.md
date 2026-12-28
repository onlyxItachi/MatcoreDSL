# Direct forced native calls: separating the runner from the workload

**All four primary comparisons were inconclusive.** The vector-like cases
still show a large geometry dependence without worker dispatch. Even here
both rows failed stability on *every* arm. On the cubes the packed AVX-512
path qualified against compiler-vectorized and ordinary i-k-j, not against
the provider. These are complete diagnostic inner calls, not generated
strict math, parity, automatic dispatch, or a change in historical results.

## Contract (28 December 2026 UTC)

Clean `4d9645012a5f850bbd6b456e7bcb3df42ef01777`, Linux x86-64, Ryzen AI 9
HX 370, Ubuntu Clang 21.1.8 6ubuntu1 Release -O3 -DNDEBUG as before;
linker 2.46-3ubuntu2.2, libc6 2.43-2ubuntu2.9 rather than .8 on 17 December.
Same OpenBLAS pthread 0.3.32 DYNAMIC_ARCH Cooperlake library as
[the cross-revision trial](native-replay-20261217.md). One task on CPU 10,
performance governor, no flush or exclusive reservation. This is not
worker 0 with caller 23: CPU 10 reports 8 MiB L3 / 3289474 kHz maximum
versus CPU 0's 16 MiB / 5157895 kHz. Do not subtract the two trials.

Each call uses one out-of-line switch on the same aligned disjoint inputs.
No benchmark runner, worker, adaptive timer, snapshots or whole regions.

- V: force v1 compiler-vectorized planning **and** execution each call,
  after v2 capability projection. I: independent direct i-k-j with output
  initialization, AVX2/FMA, no planner. Both linked bodies have four-YMM
  FMA groups; V is 417 bytes and matches the stock vector leaf allowing the
  memset call displacement. I is 513 bytes with different remainder code.
  N is divisible by 32. These are not contrasting algorithms.
- P: forced packed AVX-512 with reused workspace and transient packing.
  O: single-thread OpenBLAS **adapter**, including status and count checks,
  not a bare kernel. No claim about provider internals. Separate untimed
  debugger controls saw the V plan, execution and leaf, I, adapter and
  cblas_sgemm, and respectively 4096 edge, 4096 full, 512 full and
  4096 full packed entries. No debugger in timing.

Row-major f32 AB, alpha=1 beta=0, nearest and denormals enabled, native
contraction allowed, not MLIR-native generated-strict. SplitMix64 initial
state `5566823262476977457 ^ M ^ (N << 17) ^ (K << 33)` in unsigned
64-bit arithmetic. Fill A then B, one LHS, using each result's high
24 bits, subtract 8,388,608 and scale by 2⁻²⁴. Independent
binary64 ordered oracle checked all elements. Use float epsilon e,
g=Ke/(1−Ke); allow max(1e−6,8g sum|a·b|) and the M6 factored checksum
gate max(1e−5,8g sum over k of column absolute sum times row absolute
sum). Twelve matching native/provider checksums from raw-clean; not bitwise
parity of different implementations. Poison before each batch. Check
guards and final same-arm output bits after the batch, not every repetition.
Compare input bytes at admission and after each arm group of two warmups
and five timed batches.

## Measured controls

In table shape order, 2/1/16/2 calls per batch. Eight blocks b=0..7,
rotate shapes by b mod 4. Select VPIO, POVI, OIPV, IVOP by
(b+shape) mod 4 in first half then (7−b+shape) mod 4. Two warmups then
five raw wall batches per arm; 640 timed batches, 3360 timed calls.
Median of the five per-call latencies, then median of eight block values.
GFLOP/s uses 2MNK. Show max/min of block medians and of raw batches,
median latency by within-shape arm position, and voluntary/involuntary
caller switches. Ratio endpoints use paired block medians. All eight must
be ≤0.95 or all ≥1.05, both arm block spreads ≤1.20 and minimum measured
batch ≥1 ms. No randomized inference or tail trimming.

| M×N×K | Arm | µs/call | GFLOP/s | Min ms | Block / raw spreads | Arm position µs | CS v/i |
|---|---|---:|---:|---:|---|---|---:|
| 1×4096×4096 | V | 1645.712 | 20.39 | 3.077 | 1.544 / 2.182 | 2038.63 / 1903.79 / 1594.15 / 1632.25 | 0/2 |
| 1×4096×4096 | P | 13968.391 | 2.40 | 20.096 | 1.425 / 1.857 | 12731.58 / 14011.27 / 16470.28 / 13333.16 | 0/9 |
| 1×4096×4096 | I | 1761.236 | 19.05 | 3.125 | 1.246 / 1.762 | 1790.38 / 1774.94 / 1854.44 / 1655.42 | 0/1 |
| 1×4096×4096 | O | 10611.542 | 3.16 | 17.952 | 1.983 / 2.534 | 12397.88 / 10249.75 / 13563.20 / 10611.54 | 0/5 |
| 8×4096×4096 | V | 14377.504 | 18.67 | 12.421 | 1.211 / 1.724 | 14152.40 / 13416.74 / 15329.67 / 15255.64 | 0/6 |
| 8×4096×4096 | P | 15185.219 | 17.68 | 12.338 | 1.238 / 2.147 | 17119.97 / 15157.62 / 15578.31 / 14168.21 | 0/5 |
| 8×4096×4096 | I | 13975.288 | 19.21 | 12.428 | 1.316 / 1.706 | 13071.83 / 13794.58 / 14970.94 / 14622.08 | 0/7 |
| 8×4096×4096 | O | 10369.360 | 25.89 | 9.744 | 1.282 / 1.503 | 9961.23 / 11902.59 / 10369.36 / 11234.47 | 0/2 |
| 256×256×256 | V | 776.043 | 43.24 | 12.351 | 1.008 / 1.020 | 776.77 / 776.03 / 774.87 / 776.40 | 0/5 |
| 256×256×256 | P | 353.854 | 94.83 | 5.589 | 1.018 / 1.039 | 353.85 / 353.92 / 356.78 / 353.15 | 0/1 |
| 256×256×256 | I | 748.150 | 44.85 | 11.881 | 1.007 / 1.015 | 748.30 / 747.77 / 748.61 / 746.95 | 0/3 |
| 256×256×256 | O | 337.329 | 99.47 | 5.341 | 1.009 / 1.027 | 337.38 / 337.18 / 336.47 / 338.08 | 0/1 |
| 512×512×512 | V | 6514.856 | 41.20 | 12.862 | 1.051 / 1.105 | 6477.05 / 6642.20 / 6635.98 / 6511.76 | 0/6 |
| 512×512×512 | P | 2802.173 | 95.80 | 5.536 | 1.063 / 1.096 | 2883.37 / 2799.49 / 2788.81 / 2813.62 | 0/2 |
| 512×512×512 | I | 6266.326 | 42.84 | 12.370 | 1.043 / 1.130 | 6287.23 / 6352.89 / 6238.30 / 6384.86 | 0/5 |
| 512×512×512 | O | 2704.392 | 99.26 | 5.343 | 1.064 / 1.083 | 2687.11 / 2767.33 / 2779.90 / 2686.47 | 0/3 |

| M×N×K | Contrast | Median ratio | Min–max | Decision |
|---|---|---:|---|---|
| 1×4096×4096 | V/O (primary) | 0.155933 | 0.11223–0.23127 | inconclusive |
| 1×4096×4096 | P/O | 1.242089 | 0.78046–1.58402 | inconclusive |
| 1×4096×4096 | I/O | 0.166877 | 0.11016–0.18531 | inconclusive |
| 1×4096×4096 | P/V | 7.683621 | 6.19038–10.18349 | inconclusive |
| 1×4096×4096 | I/V | 1.038191 | 0.80128–1.10577 | inconclusive |
| 1×4096×4096 | I/P | 0.128025 | 0.10695–0.14114 | inconclusive |
| 8×4096×4096 | V/O (primary) | 1.318347 | 1.13324–1.57609 | inconclusive |
| 8×4096×4096 | P/O | 1.445796 | 1.19910–1.61764 | inconclusive |
| 8×4096×4096 | I/O | 1.327379 | 1.14509–1.48658 | inconclusive |
| 8×4096×4096 | P/V | 1.066031 | 0.95850–1.18115 | inconclusive |
| 8×4096×4096 | I/V | 0.971739 | 0.81472–1.17708 | inconclusive |
| 8×4096×4096 | I/P | 0.871759 | 0.85000–1.11243 | inconclusive |
| 256×256×256 | V/O | 2.302012 | 2.28416–2.31216 | higher |
| 256×256×256 | P/O (primary) | 1.050586 | 1.04173–1.06481 | inconclusive |
| 256×256×256 | I/O | 2.216825 | 2.20308–2.22761 | higher |
| 256×256×256 | P/V | 0.456264 | 0.45281–0.46204 | lower |
| 256×256×256 | I/V | 0.963721 | 0.96243–0.96491 | inconclusive |
| 256×256×256 | I/P | 2.112002 | 2.08301–2.12689 | higher |
| 512×512×512 | V/O | 2.412435 | 2.28287–2.50123 | higher |
| 512×512×512 | P/O (primary) | 1.037854 | 0.99162–1.04857 | inconclusive |
| 512×512×512 | I/O | 2.322113 | 2.18536–2.39410 | higher |
| 512×512×512 | P/V | 0.430304 | 0.41327–0.43900 | lower |
| 512×512×512 | I/V | 0.961479 | 0.93627–0.98952 | inconclusive |
| 512×512×512 | I/P | 2.233965 | 2.19376–2.31088 | higher |

V/O clears the paired margin on the one-row case in **every** block;
on eight rows it clears the opposite margin. Neither is stable. O's
one-row raw spread exceeds 2.53 even without a recorded voluntary switch;
switch counts alone do not identify a cause. P/O clears the higher margin
in only five blocks at 256³ and zero at 512³. That does not establish
parity. Neither shape is a license to update planner thresholds or #15.

## Audit and replay

Local `benchmark_reports/alpha-advancement-20261217/direct-native/`.
Independent reduction of every batch, 24 contrasts, launcher checks and
receipt replay passed. One approximately 10 s child including checks;
measured throughput excludes the oracle. Not a replacement for the original
runner-inclusive timing. The local replay requires the pinned SDK/tool
inputs and receipts, not just this checkout:

```sh
/usr/bin/python3 -IB run.py replay artifacts-01 09e4f6f04a613dbf8ab1fdb11a6fc5a072fa16a8de4bb4e911b8a0109bf897e5 cb2b085ebd99e3845f7d661b9ee82750a730b5be934a72285e15df54a2552e84
```

File | SHA-256
---|---
PLAN.md | `a60a465f8006cb85688b8ddf34f91dcab47f811ff4752d513bbb722cc141ac12`
run.py | `91dbcc083536b19f3b14dbb1806ae79c1093d1ba2a09d8b242eef89f6776b1d8`
probe.cpp | `862ef9d31291be54070fb2b0dd8b7355a4a211aabc00a1959d86888ae186d82d`
routes.cpp | `beddef951b1153967c311f8a88c8cc810edb8b082caeb25f0fedd9ec98ca9f0c`
routes.h | `41073a9dfd81c395920d8c8a3100afe8191564f3d96c0cb18d6c018cfcf29954`
launch.json | `39e1929e7d5ac392559e8764fef669889c2dc4fcbbbcba01ce63ea97700e9461`
artifacts-01/prepared.json | `09e4f6f04a613dbf8ab1fdb11a6fc5a072fa16a8de4bb4e911b8a0109bf897e5`
artifacts-01/post.json | `e803540b80214baeb3e0b3bb642b5239a2f58d4a6b1fcf2cf847505ade52b264`
artifacts-01/measurement.jsonl | `5c3faad32e1f170e4e59defca16bbd04e6d9d6c78cd7f2104e5f4eff72ed0999`
artifacts-01/summary.json | `cb2b085ebd99e3845f7d661b9ee82750a730b5be934a72285e15df54a2552e84`
