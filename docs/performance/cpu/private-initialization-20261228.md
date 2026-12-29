# Fresh payload initialization: inconclusive | 28 December 2026 UTC

**Do not promote.** Local Linux x86-64 CPU 10, performance governor,
one thread. Research source `b16ec394eb5059263d13739b3d195ca218ed5016`,
not a mainline allocator comparison. Scalar Release, Clang/MLIR/LLVM
21.1.8. Two relocated installations of that same checkout and allocation
protocol: A value-initializes and B requests default construction for
selected full-write private f32 payloads (`MDSLC_RESEARCH_SINGLE_WRITE`).
Empty-input tensor reductions keep their initialization. The experiment
does not prove full writes for every caller, nor qualify a new allocator.

## What ran

Same residual RMS source as the external-contract study. MLIR-native
generated-strict shared regions, H none and C project-then-reuse.
H and C are separate experiments. Small 2×3×4×17, large 2×96×8×64.
Fresh process per arm and cell. Warm 512/2, then time 4,096/16
disjoint whole calls respectively (checks, allocation, computation,
publication, observation and result destruction; last handles retained).
Exclude startup, reset, independent per-step rounded oracle and final
bit/guard/handle checks. Require caller FP restoration; also exercise
post-publication aliasing and five failure frontiers before/after timing.

12 blocks, rotate the four cells; each block shares one arm order
(AB BA BA AB cycle), balanced but confounded with position. All 96
measurements retained. Per arm median [min,max] raw µs/call. B/A is
the median of matched ratios, not the ratio of arm medians. Require
both raw max/min ≤1.20 and all 12 B/A ≤0.95 or all ≥1.05, plus
clock, CPU, identity and correctness gates. C large is primary.

Cell | A | B | B/A | ≤0.95 | Outcome
--- | --- | --- | ---: | ---: | ---
Hsmall | 6.036 [5.981, 6.124] | 6.026 [5.941, 6.278] | 0.994217 | 0/12 | inconclusive
Hlarge | 1047.844 [977.512, 1272.954] | 999.718 [948.029, 1277.346] | 0.957389 | 6/12 | inconclusive
Csmall | 5.464 [5.393, 5.587] | 5.419 [5.367, 5.463] | 0.988437 | 0/12 | inconclusive
Clarge | 692.703 [655.208, 779.638] | 639.818 [618.189, 852.501] | 0.941999 | 7/12 | inconclusive

Matched B/A in block order:

- Hsmall: 0.98659, 0.99607, 0.99759, 0.99096, 0.98131, 1.01130, 1.00778, 0.99608, 0.98958, 1.03205, 0.99237, 0.99060
- Hlarge: 1.03834, 1.22183, 0.92721, 0.96889, 0.98646, 1.03581, 0.94589, 0.76428, 1.00978, 0.86519, 0.94156, 0.80907
- Csmall: 0.98708, 0.98979, 0.99411, 0.98585, 0.97193, 0.99272, 0.98330, 1.00015, 1.00091, 1.00484, 0.98498, 0.98329
- Clarge: 0.94621, 1.01589, 0.93779, 0.89562, 0.91029, 0.96096, 0.89526, 1.24994, 0.91029, 0.90499, 0.98677, 0.98240

Ten raw C-large pairs favor B but only seven clear 5%. Its B spread
is 1.379 (A 1.190); both H-large arms also fail stability. Keep block
7 (zero based): C large 1.24994 but H large 0.76428. Neither clocks
nor wait accounting invalidated that pair. No explanation based on
specific allocator, memory traffic, system load or clock error follows.

## Reproduction boundary

Retained under the local alpha-advancement-20261217 report root,
`write-crossover`. Follow its PLAN (including the prelaunch corrections)
and use `/usr/bin/python3 -IB replay.py PREPARED LAUNCH RESULT` with
the three digests below. New measurements require fresh roots, new
pins and separate qualification. Do not overwrite this trial. The
earlier `write-study` refused preparation because build histories
differed. The rejected `write-base` receipt was
`28f707d82af542660663ecf569dabee28511ae94d2e820d8fb378637e5569fac`. No timing
transferred. The admitted pair instead used one incrementally reconfigured
production tree. Arm B was installed first; a fresh OFF build supplied
arm A. The two SDK receipts below follow `prepared.json`'s
`provenance.receipts` order, not build order.

The replay checked the installed inventories, per-policy stage parity,
reconstructed caller/bridge and math evidence, actual loader maps, clock
and process accounting. The SDK paths change binding identity even with
equal mathematical stages. Independent read-only recomputation covered
the 96 raw records, 48 pairs, clocks and receipts, not live binaries.
No measurement of initialization in isolation, peak memory or fault costs.
No execution authority follows from this report.

File | SHA-256
--- | ---
PLAN.md | `1ae5c518509d6f4a71fb1f10e8f73a54809a48ce8ca02c21df79b1e684ccad81`
host.cpp | `5f34a593fd67991c0592b02bd110def3e8344e1abab4a5fda1fbc8eb0929c1c0`
contract.py | `dd8cf8e3274bce627f743299a3c5cc0b2c59200a5fe5e8a23829142b4a917bee`
study.py | `947a41cb383a235c295120f8b0ceb39ea22a28fee1b1367d1209107ddae2863e`
replay.py | `8a2779c8ec97fea385a52dbfbb4c08f53747a72b2429d944daf33b78468cda20`
prepare.jsonl | `bff5b5000d19d0cfc97843d9dda03901a52e050fe5dde97400d93acec4b05967`
prepared.json | `b5442c3b967bfeacdd2a6e286ce4c0bdb67ae51d6d6a1bd5f5a7ae833d284fe9`
launch.json | `bd3b99cf4fa8610e49d295e6c0599f9fd152e8db14492599c570d03a62d38677`
result.jsonl | `31aea192bb7269b8e25303572db80204d68aedc31958f92239efa45b6454e19d`
SDK A (`write-repeat`, OFF) receipt | `5e8205de864c3c15cfeaefeaff9ebc6d265c92e34d0c070255e270437e433885`
SDK B (`write-direct`, ON) receipt | `61b466900f83e13e025afb46112b4ad8241c15ef40181e0850c9e95f2ed98dad`
replay envelope | `4654994d90f0f2a6d0402c60ef71c028a41b1f5be70d3747be09f9b7664df7fa`
