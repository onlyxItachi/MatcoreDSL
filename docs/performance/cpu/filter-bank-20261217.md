# Independent filter bank: four realized policies and two C++ controls

On the large input projection plus reuse reduced paired median whole-call
wall latency by **21.99% vs none**, but still took **1.435×** the checked
Clang control. No policy contrast qualified on the small input. On both
sizes every MDSLC policy cost more than the checked control on all twelve
pairs, at the specified threshold. No default recommendation.

## Calls and scope

Source `61f33f9e4c983c9424e054d31c3f0759e1c41ec7`, Linux x86-64
Clang/MLIR/LLVM 21.1.8, scalar Release production SDK. One caller, four
separately issued [score regions](../../../compiler/examples/filter_bank/score.mdsl)
(only name/include renaming), one separate C++ control TU. MLIR-native
generated-strict, baseline shims; issuer-owned -O2 math. Clang caller and
controls -O3 -march=x86-64, no fast math, contraction or LTO, rounding mode
honored. Not identical compiler flags. Warm, disjoint, successful calls.

Ordered contraction across bands, publish and observe rank-five predictions,
then **late** target read. Subtract, square, sum along channels, columns
and rows in that order, publish and observe rank-two loss. FP32, separate
multiply and add, +0 seeds. All four compiler arms retain source frontiers.

- H: none. R: take lhs 8 then self 9. C: project broadcast 7 into a fresh
  result at 8, take self at 9. F: check map at 9, fuse into sum at 10.
- D: optimized C++ with descriptor/footprint validation, private snapshots,
  ordered checked publication and retained observations. Equivalent tested
  external behavior, **not** the full SDK: one FP scope, different ABI and
  diagnostics, fused loops and fewer allocation/failure opportunities.
- N: direct C++ with preconditions, no general validation, read snapshots
  or recoverable failure model. Descriptive only. Both C++ controls retain
  the observed outputs. Neither is a tuned library ceiling.

The [untimed SDK control recipe](../../../compiler/examples/filter_bank/README.md)
reproduces correctness checks only. Not an end-to-end model, a general alias,
FP-error or allocation-fault qualification, or an isolated kernel speed.

## Fixed trial

Ryzen AI 9 HX 370 CPU 10, performance governor, one thread. No parallel
campaign build. Scene/band/row/column/bank/channel 2/5/3/4/3/2 small and
2/8/24/32/8/6 large. One warmup of 512/2 calls per arm, 4,096/12 measured
calls per batch, alternating first size. Arm order HRDCNF RCHFDN CFRNHD
FNCDRH NDFHCR DHNRFC then reverse the list. Include dispatch, storage,
arithmetic, effects, status/frontier checks and destruction. Retain final
observations for postchecks. Caller reset, setup and postchecks excluded.
Output bits and observations checked on **final** calls, not every result.

size | arm | median µs/call | min | max | max/min
--- | --- | --- | --- | --- | ---
small | H | 4.5249 | 4.4812 | 4.5999 | 1.0265
small | R | 4.3323 | 4.2627 | 4.3879 | 1.0294
small | C | 4.5586 | 4.2861 | 4.7182 | 1.1008
small | F | 4.3929 | 4.3243 | 4.6190 | 1.0681
small | N | 0.7002 | 0.6913 | 0.7136 | 1.0323
small | D | 0.8761 | 0.8558 | 0.8946 | 1.0454
large | H | 606.0930 | 598.2209 | 621.8441 | 1.0395
large | R | 499.4729 | 493.4163 | 521.3929 | 1.0567
large | C | 472.8743 | 469.3914 | 488.9330 | 1.0416
large | F | 535.1674 | 528.6929 | 561.3061 | 1.0617
large | N | 224.1720 | 222.4483 | 231.4316 | 1.0404
large | D | 329.0445 | 324.0220 | 337.9511 | 1.0430

Each arm must have spread ≤1.20. Grade lower with all twelve paired ratios
≤0.95, higher with all ≥1.05, otherwise inconclusive. Integer decisions;
four decimal places below. N comparisons are always descriptive.

### Small

pair | min / median / max | grade | twelve paired ratios (block order)
--- | --- | --- | ---
H/D | 5.0458 / 5.1766 / 5.2920 | higher | 5.1585 5.2297 5.1804 5.1729 5.1507 5.2920 5.1969 5.0729 5.0458 5.1824 5.1192 5.2365
R/D | 4.8116 / 4.9309 / 5.0567 | higher | 4.9256 4.9387 4.8947 4.9986 4.9165 5.0567 4.9362 4.8788 4.8116 5.0277 4.9164 4.9812
C/D | 4.7909 / 5.2645 / 5.4001 | higher | 5.0861 5.3643 5.2708 5.3963 5.3113 5.2722 5.2582 4.8703 4.7909 5.0755 5.0294 5.4001
F/D | 4.9136 / 5.0198 / 5.1724 | higher | 5.0070 4.9963 4.9800 5.0326 5.0561 5.0978 5.0895 5.1724 4.9136 4.9847 4.9206 5.0579
R/H | 0.9444 / 0.9547 / 0.9702 | inconclusive | 0.9549 0.9444 0.9449 0.9663 0.9545 0.9555 0.9498 0.9618 0.9536 0.9702 0.9604 0.9512
C/H | 0.9495 / 1.0040 / 1.0432 | inconclusive | 0.9860 1.0257 1.0175 1.0432 1.0312 0.9963 1.0118 0.9601 0.9495 0.9794 0.9825 1.0312
F/H | 0.9554 / 0.9683 / 1.0196 | inconclusive | 0.9706 0.9554 0.9613 0.9729 0.9816 0.9633 0.9793 1.0196 0.9738 0.9618 0.9612 0.9659
C/R | 0.9957 / 1.0539 / 1.0862 | inconclusive | 1.0326 1.0862 1.0768 1.0796 1.0803 1.0426 1.0652 0.9982 0.9957 1.0095 1.0230 1.0841
F/R | 0.9914 / 1.0160 / 1.0602 | inconclusive | 1.0165 1.0117 1.0174 1.0068 1.0284 1.0081 1.0310 1.0602 1.0212 0.9914 1.0009 1.0154
F/C | 0.9314 / 0.9674 / 1.0620 | inconclusive | 0.9844 0.9314 0.9448 0.9326 0.9519 0.9669 0.9679 1.0620 1.0256 0.9821 0.9784 0.9366
H/N | 6.3626 / 6.4566 / 6.5954 | descriptive | 6.5538 6.4457 6.5954 6.4205 6.4271 6.5245 6.5148 6.4675 6.3626 6.3799 6.5077 6.3704
R/N | 6.0598 / 6.1969 / 6.2579 | descriptive | 6.2579 6.0870 6.2317 6.2043 6.1349 6.2345 6.1879 6.2201 6.0673 6.1895 6.2500 6.0598
C/N | 6.0412 / 6.5348 / 6.7106 | descriptive | 6.4619 6.6115 6.7106 6.6979 6.6275 6.5001 6.5915 6.2092 6.0412 6.2484 6.3936 6.5694
F/N | 6.1365 / 6.2702 / 6.5943 | descriptive | 6.3614 6.1580 6.3403 6.2465 6.3090 6.2851 6.3801 6.5943 6.1958 6.1365 6.2554 6.1531
D/N | 1.2165 / 1.2507 / 1.2749 | descriptive | 1.2705 1.2325 1.2731 1.2412 1.2478 1.2329 1.2536 1.2749 1.2610 1.2311 1.2713 1.2165

### Large

pair | min / median / max | grade | twelve paired ratios (block order)
--- | --- | --- | ---
H/D | 1.8050 / 1.8386 / 1.8711 | higher | 1.8562 1.8362 1.8371 1.8361 1.8050 1.8658 1.8400 1.8087 1.8571 1.8649 1.8711 1.8365
R/D | 1.4994 / 1.5159 / 1.5845 | higher | 1.5163 1.5155 1.5151 1.5119 1.4994 1.5111 1.5428 1.5083 1.5299 1.5286 1.5845 1.5206
C/D | 1.4168 / 1.4354 / 1.4960 | higher | 1.4311 1.4305 1.4715 1.4360 1.4346 1.4494 1.4168 1.4304 1.4960 1.4427 1.4486 1.4348
F/D | 1.5977 / 1.6291 / 1.7041 | higher | 1.6301 1.6281 1.6198 1.6263 1.6116 1.6192 1.6609 1.5977 1.7041 1.6390 1.6379 1.6370
R/H | 0.8099 / 0.8250 / 0.8468 | lower | 0.8169 0.8253 0.8247 0.8234 0.8307 0.8099 0.8385 0.8339 0.8238 0.8197 0.8468 0.8280
C/H | 0.7700 / 0.7801 / 0.8056 | lower | 0.7710 0.7790 0.8010 0.7821 0.7948 0.7768 0.7700 0.7908 0.8056 0.7736 0.7742 0.7813
F/H | 0.8678 / 0.8845 / 0.9176 | lower | 0.8782 0.8867 0.8817 0.8857 0.8929 0.8678 0.9026 0.8834 0.9176 0.8789 0.8754 0.8914
C/R | 0.9143 / 0.9461 / 0.9778 | inconclusive | 0.9438 0.9439 0.9713 0.9498 0.9568 0.9591 0.9183 0.9483 0.9778 0.9438 0.9143 0.9436
F/R | 1.0337 / 1.0746 / 1.1138 | inconclusive | 1.0750 1.0743 1.0691 1.0757 1.0748 1.0715 1.0766 1.0593 1.1138 1.0722 1.0337 1.0766
F/C | 1.1007 / 1.1343 / 1.1723 | higher | 1.1390 1.1382 1.1007 1.1325 1.1234 1.1172 1.1723 1.1170 1.1391 1.1360 1.1307 1.1409
H/N | 2.6551 / 2.6950 / 2.7302 | descriptive | 2.6857 2.7109 2.6551 2.6918 2.6796 2.6983 2.6869 2.7062 2.7124 2.7302 2.6812 2.7166
R/N | 2.1853 / 2.2360 / 2.2705 | descriptive | 2.1939 2.2374 2.1896 2.2164 2.2260 2.1853 2.2529 2.2567 2.2346 2.2379 2.2705 2.2493
C/N | 2.0690 / 2.1120 / 2.1850 | descriptive | 2.0706 2.1118 2.1267 2.1052 2.1297 2.0960 2.0690 2.1402 2.1850 2.1122 2.0758 2.1224
F/N | 2.3409 / 2.3915 / 2.4890 | descriptive | 2.3585 2.4037 2.3409 2.3841 2.3926 2.3416 2.4254 2.3905 2.4890 2.3995 2.3470 2.4215
D/N | 1.4329 / 1.4623 / 1.4962 | descriptive | 1.4469 1.4763 1.4452 1.4660 1.4846 1.4462 1.4603 1.4962 1.4606 1.4640 1.4329 1.4792

## Evidence and limits

Untimed 92 checks, including competing failures and overlap. Independent
audit: 62 input, 236 product and 11 infrastructure pins, 12 warmups,
144 measurements (each ≥1 ms), enclosing clock, wait4, CPU checks, 360
ratios and 30 decisions. Trial time via CLOCK_MONOTONIC_RAW; thread CPU
within [90% raw, 101% raw + 2 µs]. No hardware exclusivity claim.
No cost assigned to a single mechanism. The large C/R median below 0.95
is still inconclusive; the maximum is above the threshold.

Local ignored `benchmark_reports/alpha-advancement-20261217/filter-study`
holds the launch, generated libraries, sources and records. Recheck with
`/usr/bin/python3 -IB run.py replay --prepared <preparation-sha256>`
against that retained installation, without remeasurement. SHA-256:

- Plan: `a0d225ed8dd54912b5efde6a03567eec4a60d59afb873f1b57cdc8661b0210c9`
- Preparation: `c4167f61f622d3c1c9514a0da5974c7f30d3041202a7ad624beb21157060a4b1`
- Raw: `ca013a8b2fbccfe2555e7c975659405a85df86f8efa195ffd6d548e20e7df801`
- Summary: `a34554c1b6974e3b7b005ee27c7c7c31daf3ee49503ecf6003e9411cb7af5b3d`
