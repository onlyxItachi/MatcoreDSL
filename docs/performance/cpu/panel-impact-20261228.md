# Input lifetime and traversal in a weighted panel — 28 December 2026 UTC

On the larger shape, changing only the read policy of the ordered chain
reduced median region latency from **193.199 to 37.687 µs**. On the small
shape the primary comparison was **inconclusive**. Even the faster large
variant still took about 1.95× the time of the checked C++ control. This is
one warm, single-threaded consumer experiment, not a default policy.

## What ran

One relocated Release SDK at `74a6ed92ca451f9f41083ef1718f45cb1abb4e4a`
on Linux x86-64, Ryzen AI 9 HX 370, CPU 10, LLVM/Clang/MLIR 21.1.8,
scalar build without OpenBLAS. Five source-issued shared regions from the
same [independent rank-five program](../../../compiler/examples/weighted_panel/panel.mdsl)
apart from entry/header naming. All compute strict rounded FP32 differences,
square, multiply by projected weights, scale, sum axis 2 in increasing order,
publish and observe the compact result, then sum in row-major order and
publish a scalar. No early retirement.

- N: no optimization. T: `fuse-map-chain`. U: T with input-order traversal.
- B: T with input borrowing. L: U with borrowing. Both borrow reads 1 and 2
  through frontier 5, not the weights. L/U (primary) and B/T differ in region
  control but match in generated tensor stages, math object and normalized
  linked arithmetic bodies. U/T and L/B change traversal at frontier 9.
- C: optimized Clang with checked descriptors, ordered failures, FP scopes,
  alias-safe outputs and observation. D: direct disjoint Clang without these
  obligations. Both use the same two noinline streaming leaves, strict FP,
  `-O3 -march=x86-64 -fno-fast-math -ffp-contract=off -fno-lto`.
  Neither models the SDK's complete source, ABI, fault or allocation contract.
  C and D comparisons are descriptive only.

## Warm region latency

Whole external calls including checked status, effects and destruction on the
checked arms, excluding independent result validation. Inputs disjoint with a
one-float offset. Small = 2×3×5×4×7 (8,192 calls/batch); large = 2×3×79×5×37
(96). One 1/8 batch per arm then 14 balanced rows per shape; every arm in each
position and each ordered within-row adjacency twice. Each batch ≥1 ms,
max/min ≤1.20 per arm, thread CPU in [0.90 × wall, 1.01 × wall + 2 µs].
All 14 arm/shape combinations passed these gates.

| Arm | Small median µs/call | Large median µs/call |
| --- | ---: | ---: |
| N | 5.813 | 489.008 |
| T | 4.199 | 231.199 |
| U | 4.362 | 193.199 |
| L | 4.208 | 37.687 |
| B | 4.051 | 75.301 |
| C | 1.444 | 19.355 |
| D | 0.696 | 18.430 |

Same-row wall ratios, median [min, max], **not** ratios of medians.
Call lower only if **every** ratio ≤0.95 (higher if every ratio ≥1.05).
Small L/U cleared the lower margin in only one of 14 pairs.

| Contrast | Small | Large |
| --- | --- | --- |
| L/U | 0.965 [0.949, 0.973] inconclusive | 0.195 [0.188, 0.201] lower |
| B/T | 0.965 [0.959, 0.974] inconclusive | 0.326 [0.320, 0.330] lower |
| U/T | 1.037 [1.033, 1.047] inconclusive | 0.837 [0.831, 0.846] lower |
| L/B | 1.038 [1.031, 1.048] inconclusive | 0.501 [0.492, 0.509] lower |
| T/N | 0.722 [0.713, 0.730] lower | 0.474 [0.465, 0.478] lower |
| U/N | 0.752 [0.736, 0.757] lower | 0.397 [0.390, 0.401] lower |
| L/N | 0.724 [0.715, 0.733] lower | 0.077 [0.075, 0.078] lower |
| B/N | 0.697 [0.692, 0.704] lower | 0.154 [0.151, 0.156] lower |

Loans can change alignment, allocation behavior and locality together. These
numbers cannot isolate copy cost. The [request study](panel-requests-20261228.md)
addresses a different question under instrumentation on a different build.
One full-sized intermediate remains between the two fused groups. Removing
it while retaining both ordered controls is the next experiment, not an
inference from bytes. No hybrid, provider, kernel-only or end-to-end application
comparison here.

## Replay and limitations

Independent oracle orderings, snapshots and guard checks outside timing,
including negative and overlap probes. Independent replay reconciled all
210 rows including warmups, 532 paired ratios and 14 arm gates. Child minor
faults: 1,403,861; major: 0. Three host-wide swap-ins, no swap-outs, unchanged
memory pressure totals; sibling CPU 22 accrued three busy ticks. The shared
workstation lock excludes coordinated heavy batches, not all interference.
There was no zero-swap veto in this plan. One run, no retry; no cold-cache,
full isolation, cross-host or default-selection claim.

Raw runs stay local. In the retained
`benchmark_reports/alpha-advancement-20261217/panel-impact/` with the original
installed SDK and prepared products still present:

```sh
/usr/bin/python3 -IB run.py replay \
  --revision 74a6ed92ca451f9f41083ef1718f45cb1abb4e4a \
  --prepared 59262e49843d7666ca1de62399c13da3e345b32152834a25e3d48ac97270397b
```

SHA-256 identities:

- Plan: `08b8079ff5241a9b83de66b920f9a7ef8556306630992ad07f4716e02a211c75`
- SDK receipt: `ac0c0530ece26f4e81653cfa6a9460f51abbf49c9b6b3d9f6715b2054b75833b`
- Linked walk: `a52762a3e52575de6651916ebdd5bb219e14929243f8b99aeff9777220f2a11d`
- Raw: `d2445ed94b248d34f58a599afd82804e1276a911c4a2b0d0320a4fe79ebc8855`
- Summary: `7dafe40ff9756525f5f3c5f63c176e0505dee3d026b49d09ea4f7163957990d2`
