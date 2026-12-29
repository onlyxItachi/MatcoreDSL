# Strict GEMV loop carry: one warm bilinear region

28 December 2026, 00:15 UTC. **One bounded improvement.** On the tall
case the carried schedule took 0.803888 times the baseline whole-call
latency (median of eight paired ratios). The two other primary results
are inconclusive. This is a measurement at
`d51baa81a324c35dc5de6ef97db63570fa047e2d`, not a later merge,
a claim about GEMV in isolation, or a reason to change defaults.

## What ran

The region reads contiguous A and x, computes y = Ax, reads v late,
computes vᵀy, publishes the scalar, takes an owning observation and
completes. Strict binary32 with separate product and add, increasing
reduction order and positive-zero seeds. No fusion or retirement.

- H and P: distinct installed shared entries in one host, identical
  source after normalizing the required name. MLIR-native,
  generated-strict, baseline shims, `--optimization none` (H) or
  `--optimization carry-reductions` (P). Only normal GEMV, site 3,
  carried. Of 46 stages per side, only its scheduled MLIR, LLVM IR,
  leaf manifest and the combined LLVM IR and leaves manifest differed.
  DOT, unused transpose, bufferization and control were unchanged.
- C: bounded checked C++ with the same three copies, private y, two
  FP scopes, validation, publication and owned snapshot. Not an SDK
  reimplementation: allocator, ABI, diagnostics and failure handling
  differ. D: direct loops, reusable y scratch, no such obligations.
  C calls the same separately compiled arithmetic as D.
- One Linux x86-64 Ryzen AI 9 HX 370, kernel 7.0.0-56-generic, CPU 10
  (sibling 22), performance governor, single task at boundaries.
  Shared workstation with an exclusive advisory lease for heavy work;
  not a promise of exclusive cores or stable clocks. Scalar Release
  21.1.8 CPU-only installation, Clang 21 C++20 `-O3 -march=x86-64`,
  no LTO, contraction or fast math.

## Whole-call results

Warm repeated disjoint addresses; no cache flush. One HPCD warmup at
1/8 count, then HPCD PDHC DCPH CHDP CHDP DCPH PDHC HPCD. Times include
call, result checks and destruction, retaining one observation per
H/P/C batch. Not compilation, setup, final validation or application
startup. CPU setup and validation differ for D. Median µs per call:

Shape | Calls/batch | H | P | C | D
---|---:|---:|---:|---:|---:
small-19x43 | 65536 | 1.33637 | 1.27978 | 0.99996 | 0.31862
wide-127x769 | 512 | 93.81307 | 90.53926 | 88.24177 | 82.91353
tall-769x127 | 512 | 78.50077 | 63.07191 | 60.57973 | 54.17115

Paired latency ratios (median [minimum, maximum]). Only P/H is primary.
The rest are diagnostic, particularly whole calls versus D's two loops.

Contrast | 19×43 | 127×769 | 769×127
---|---|---|---
P/H | 0.956976 [0.9536, 0.9639] inconclusive | 0.964831 [0.9628, 0.9680] inconclusive | 0.803888 [0.8012, 0.8071] lower
P/C | 1.279222 [1.2398, 1.2876] higher | 1.026379 [1.0241, 1.0287] inconclusive | 1.040095 [1.0273, 1.0461] inconclusive
H/C | 1.336395 [1.2965, 1.3378] higher | 1.063398 [1.0613, 1.0654] higher | 1.295556 [1.2728, 1.2998] higher
P/D | 4.029058 [3.9904, 4.1003] higher | 1.091365 [1.0906, 1.0944] higher | 1.164378 [1.1532, 1.1682] higher
H/D | 4.193809 [4.1729, 4.2934] higher | 1.131419 [1.1274, 1.1348] higher | 1.447613 [1.4371, 1.4518] higher
C/D | 3.152919 [3.1278, 3.2398] higher | 1.063382 [1.0623, 1.0669] higher | 1.118373 [1.1085, 1.1371] higher

Use CLOCK_MONOTONIC_RAW. All eight pairs must be ≤0.95 or all ≥1.05
(lower or higher); otherwise inconclusive. Every measured batch ≥1 ms,
max/min ≤1.20 per arm and cell; thread CPU 90–101% + 2 µs upper slack;
cross-check monotonic, host and parent clocks. Actual minimum measured
batch ≈20.41 ms, worst spread 1.034. No excluded timing rows. This does
not establish equivalence to C even in the two close cases.

In the two loaded libraries the local C-interface wrappers contain
inlined arithmetic. H already keeps a register sum; it stores at every
step in a two-way scalar loop. P seeds +0, processes four scalar steps
per main iteration with a tail and stores once per output. Both have
separate scalar multiply and add. Store traffic, initialization and
unrolling changed together. No attribution to stores alone, SIMD claim,
or extrapolation to transposed GEMV or tensor contractions.

## Validation and reproduction boundary

Timed data are dyadic; the integer oracle bounds every intermediate
and checks the final score. Compare guards, retained inputs, FP state
and last score at batch boundaries, not every timed output. H/P/C
check each status and effect prefix (C uses a publication flag and
snapshot rather than counters). Untimed cases include overlap with
each input, short buffers, bad dimensions, denied publication, sticky
flags, nondefault FP controls and observation ownership. Empty cases
take adapter shortcuts. The timed bundle's cancellation and FMA
discriminators are shorter than P's four-step main loop.

Local retained directory `benchmark_reports/alpha-advancement-20261217/carry-gemv/`.
One timed launch under an exclusive shared-workstation lock. Independent
recalculation covered 512 file pins, 108 rows including warmups, 144
paired ratios and 18 decisions. Local receipt replay passed. Retain the complete SDK, sources, host
and issued artifacts for replay. From that directory on the original host:

```sh
/usr/bin/python3 -IB run.py replay \
  --revision d51baa81a324c35dc5de6ef97db63570fa047e2d \
  --prepared 64cc4a992dbde41ba37281ff0254aef38ed5d076ac17f837c6b406bf23f3955a
```

Receipt | SHA-256
---|---
PLAN.md | `5b02dd695af85a8260c3932284715600f2cec9d9c46acd023f1bab3463529dcd`
SDK receipt | `28359f09d1b4405d761570d04fb833d0777063d051809faa0162cf16dd2ba7d2`
Normalized source | `81126c1ba48267747f9d9faa5ff085c5809d60cc11d57e65afa87331a97d5e94`
stdout.csv | `ba1612d3898873543720ace5e61630f63b2f3a11190468c0e36e2b28ca03642a`
raw.json | `0caca63f2f1d7155bf56f693e71fc6ae3ea7aa085fd5b84303f1feda2b0edc92`
summary.json | `675bd44fe9eaae1538782d60d6ade82b3015081460ffaa5e12b4016a5512f729`

No raw runs ship in Git. New builds need fresh qualification and timings.
Do not pool with the [earlier bilinear comparison](bilinear-20261217.md).
