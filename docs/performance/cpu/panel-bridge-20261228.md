# Eliminating the residual panel across an interior broadcast

**Small: lower warm region latency. Large: inconclusive.** The independent
no-loan, output-order comparison qualified lower at both sizes. It cannot
replace the primary comparison or establish a workload-independent policy.

## Experiment (28 December 2026 UTC)

One fresh relocated scalar Release SDK at
`c74ca85c6f9724da530d17a303e7700bb4286bad` (Linux x86-64, Ryzen AI 9 HX 370,
CPU 10, LLVM/Clang/MLIR 21.1.8, OpenBLAS off). Same [rank-five source](../../../compiler/examples/weighted_panel/panel.mdsl),
FP32 order, effects, comparison interval and external controls as the
[input lifetime study](panel-impact-20261228.md). **Different build and arm
definitions**; compare only within this experiment. No early retirement.

- N: no optimization. T: fuse-map-chain. U: T plus input-order reduction
  and input borrowing. The residual square is materialized at frontier 5.
- B: fuse-broadcast-reduction. L: B plus input-order reduction and borrowing.
  Frontier 9 now computes the squared difference directly, multiplies by
  the projected weight, scales and folds it, preserving the individual
  binary32 roundings and each destination's reduction order.
- L/U (primary): same traversal, weights and read policy, but the input loans
  for X and Y now end at 9 instead of 5. Weights still have their own
  checked read. Calls, allocations and locality may all change together.
  B/T: same fusion question without loans and with output-order reduction.
- C: checked Clang C++ control including FP scopes, overlap-safe publication
  and an owned observation. D: direct disjoint Clang C++. Neither has the
  exact SDK failure and issuance contract. Descriptive comparisons only:
  small L/C was 2.648. Large L/C was 1.348 with an unstable L.

## Measurements

Warm disjoint whole calls, including status and result destruction on checked
paths; postcondition checks excluded. NTULBCD warmup, then 14 balanced
seven-arm rows. Small 2×3×5×4×7: 8,192 calls/batch. Large 2×3×79×5×37:
96. Median µs/call; large max/min spread shown even for unstable arms.

| Arm | Small | Large | Large spread |
| --- | ---: | ---: | ---: |
| N | 5.838 | 488.808 | 1.059 |
| T | 4.163 | 231.883 | 1.039 |
| U | 4.154 | 37.760 | 1.490 |
| L | 3.751 | 26.300 | 1.426 |
| B | 3.771 | 176.064 | 1.093 |
| C | 1.416 | 19.400 | 1.145 |
| D | 0.694 | 18.826 | 1.501 |

Same-row latency ratio median [min, max]. Require both arms to pass:
all measured batches ≥1 ms, thread CPU in [0.90 × wall, 1.01 × wall + 2 µs],
spread ≤1.20. Lower only if every ratio ≤0.95 (higher if every ratio ≥1.05).

| Contrast | Small | Large |
| --- | --- | --- |
| L/U | 0.903 [0.900, 0.911] lower | 0.692 [0.653, 0.753] inconclusive |
| B/T | 0.905 [0.897, 0.910] lower | 0.756 [0.750, 0.822] lower |
| U/T | 0.997 [0.973, 1.002] inconclusive | 0.163 [0.159, 0.234] inconclusive |
| L/B | 0.994 [0.976, 1.007] inconclusive | 0.150 [0.136, 0.207] inconclusive |
| T/N | 0.713 [0.709, 0.724] lower | 0.476 [0.456, 0.487] lower |
| U/N | 0.710 [0.704, 0.717] lower | 0.077 [0.075, 0.109] inconclusive |
| L/N | 0.642 [0.636, 0.651] lower | 0.054 [0.052, 0.073] inconclusive |
| B/N | 0.646 [0.642, 0.652] lower | 0.362 [0.347, 0.380] lower |

**Why retain an inconclusive result even with 14/14 lower pairs?** Large
U, D, L ran consecutively in row 12 and each peaked there. All three
exceeded the spread bound; all other arms passed. No duration or thread-CPU
gate failed. No samples removed, no retry. Over the wider 5.301 s collection
window the host recorded one swap-in, no swap-out or OOM, +12,917/+12,913 µs
some/full memory PSI and three busy ticks on sibling CPU 22. The timed child
had 1,287,925 minor faults, zero major faults. This cannot assign a cause to
a specific row. Even the [separate allocation probe](panel-requests-20261228.md)
cannot turn fewer bytes into a latency claim.

## Replay

Independent read-only verification reconciled 210 rows, 14 arm gates, 532
paired ratios, all 38 decisions, 291 product hashes and five distinct linked
arithmetic bodies against their objects. Original preflight, timing and raw
replay succeeded. No new run is implied. Retain the operator-local installation,
products and ignored
`benchmark_reports/alpha-advancement-20261217/panel-bridge/`. From that directory:

```sh
/usr/bin/python3 -IB run.py replay \
  --revision c74ca85c6f9724da530d17a303e7700bb4286bad \
  --prepared c7db665cab96db5f78acc55445e07386edefdde29f61d5822b5c7e22947bb026
```

SHA-256 identities:

- Plan: `befd8c80b983afa6da7300719fc3b0d419dfac124285c45b97fadc758024b956`
- SDK receipt: `b0478b6c1e07e0caeb3d7e30466b31cfb9f9ef019ba7dddf34fbad95eb75cba7`
- Linked walk: `3902c157b999466498198a87abd986cbda6a166e4d521ba5524100eef3d2ba0a`
- Raw: `5f32bfcafe3f140e57fc6da95f9b9a1124c06f191a89b4dc3e88ce15361c6035`
- Summary: `fbe16005f37315253f2020b97ceb1aaeeddc94ecc07c8bbfaadced2e739f0258`
