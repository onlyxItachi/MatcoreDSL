# Do allocator page policies change the chain result? — 28 December 2026

**Both primary latency comparisons are inconclusive.** Raising a fixed
trim threshold greatly reduced whole-process minor faults, but raw
dispersion for both SDK contrasts exceeded the prospective limit. Do
not set allocator defaults or infer a compiler speedup from the ratios.

## Intervention and caller

Fresh, untraced launches. Same four issued libraries, producer
`27b822478f61861f98fc2d3c2f5fbad3c3c8d904`, reference objects,
[whole-call contract and graph](map-chain-axes-20261228.md).
Only the caller repetition counts changed. No timings from that trial
or the [page traces](materialization-pages-20261228.md) are included.
Linux x86-64 Ryzen AI 9 HX 370, CPU 10, performance governor, single
thread, shared workstation lease, not exclusive hardware. Clang/LLVM/MLIR
21.1.8. Strict f32 sum of (X−Y)² along axis 1; successful disjoint calls,
including final owning observation. N none; P pair; S mapped sum; T map
chain; C checked independent C++. C (-O3) has its own contiguous loops,
two FP scopes and snapshots, not identical diagnostics, ABI, dispatch or
allocation to the SDK (generated -O2). No production-library parity test.

D = process defaults; L = 8 MiB mmap threshold and 128 KiB trim threshold;
R = both 8 MiB. Only R/L compares fixed values differing in a single
tunable. D retains dynamic policy; preflight loader defaults are not the
effective thresholds during execution. See [glibc malloc tunables](https://sourceware.org/glibc/manual/latest/html_node/Memory-Allocation-Tunables.html).
No system setting changed.

Six blocks DLR, RLD, LRD, DRL, RDL, LDR. One fresh process per letter;
controls, warmup (one eighth of the batch), then ten balanced orders per
size. Small 2×3×4×17, 8,192 calls per batch; large 2×95×8×67, 64.
Report median of six within-process medians in µs/call. Compare paired
ratios of process medians, not a ratio of the two displayed estimates.
For each arm, require all 60 nonwarm batches ≥1 ms, raw max/min ≤1.20,
thread CPU between 90% raw and 101% raw + 2 µs, intact supervision and
checksums. Require all six ratios ≤0.95 or all ≥1.05. No exclusions.

Size | Arm | D | L | R | Paired R/L | Range | Spread R / L | Decision
---|---|---:|---:|---:|---:|---:|---:|---
small | N | 1.8977 | 1.8669 | 1.8940 | 1.013322 | 0.9934–1.0593 | 1.2757 / 1.4854 | inconclusive
small | P | 1.8057 | 1.7924 | 1.8002 | 1.005954 | 0.9502–1.0233 | 1.1441 / 1.3253 | inconclusive
small | S | 1.8093 | 1.7960 | 1.8093 | 1.005989 | 0.9885–1.0278 | 1.0758 / 1.3406 | inconclusive
small | T | 1.7099 | 1.7008 | 1.7068 | 1.003961 | 0.9762–1.0099 | 1.0697 / 1.4202 | inconclusive
small | C | 0.8105 | 0.7993 | 0.8025 | 0.996793 | 0.9939–1.0323 | 1.1046 / 1.0544 | inconclusive
large | N | 372.17 | 355.08 | 130.31 | 0.369712 | 0.3486–0.3930 | 1.2123 / 1.2481 | inconclusive
large | P | 282.66 | 278.15 | 111.79 | 0.405609 | 0.3876–0.4238 | 1.2444 / 1.1964 | inconclusive
large | S | 284.92 | 276.85 | 113.37 | 0.408824 | 0.4000–0.4350 | 1.2896 / 1.2023 | inconclusive
large | T | 204.61 | 205.63 | 94.80 | 0.466667 | 0.4426–0.5394 | 1.2444 / 1.1278 | inconclusive
large | C | 210.53 | 205.51 | 45.84 | 0.224816 | 0.2186–0.2367 | 1.1692 / 1.1729 | lower

The co-primary large N and T ratios each clear 0.95 in all six blocks.
Neither qualifies: both N spreads and R's T spread fail. Do not exclude
block 2. Only the large checked C++ **secondary** qualifies across L/R.
No secondary rescues either primary. Of the other descriptive contrasts
only small DT/DN (0.902596, lower), DT/DC (2.122587, higher) and RT/RC
(2.127183, higher) passed. All remaining decisions were inconclusive.

## What changed at the process boundary?

Full-child wait4 medians (six launches each) include controls, both
sizes and all five arms, not per-call counts:

Profile | Minor faults [range] | System CPU seconds | Major faults
---|---|---:|---:
D | 880,288 [880,287–880,290] | 0.484318 | 0
L | 882,023 [882,022–882,025] | 0.4827635 | 0
R | 992 [989–994] | 0.006495 | 0

The intervention affects heap history, page reuse, first touch, and
potentially cache and layout. It supports testing strategies that avoid
private intermediates, not attributing time to a particular fault or
compiler pass. CPU 10 and SMT sibling 22 were not system-isolated.
An independent reader reproduced the 42 decisions and wait4 aggregates;
a separate reduction checked the 1,980 CSV rows (180 warmups), 7,430,400
timed calls, per-arm ordering, process receipts and exact slices.

## Local evidence

Under ignored `benchmark_reports/alpha-advancement-20261217/trim-vs-retain`,
run `/usr/bin/python3 -IB run.py replay PREPARED_SHA256` under the
workstation lease with the pinned trees present. Verify summary separately.
Replay returned the pinned digest. An external display helper then
looked for contrasts at the JSON root instead of under `cells` and failed;
raw and summary checks were performed on the original data. The preparation and measurement in
PLAN.md require fresh destinations. No timed relaunch or outlier removal.

File | SHA-256
---|---
PLAN.md | `3f4d7c91a86c6b91461d90b554559ce73944adc18139f925d746401b60e5dab5`
run.py | `a22f7db3a32e48800e54d8ff1e7d380093b0cccbfdb21328b25b43a91c0e40c7`
prepared.json | `5bbbf7ac96dce38ccdaa44724d96e4f0088e3295d05590de44ec24246b364946`
launch.json | `5bd3f4b0ef13675264fc38835d98734efd043905d8d4233c07b7c6e8a337026f`
done.json | `ff20d764475abd4e2f06dcb5f82fe94c27276c143edb1b55003139ec3f4d0c2d`
summary.json | `23f66335963fad4cf72d61e4a063619b01697b4459ab299d8cec6d07a2c6476a`
../host-profiles/trim-vs-retain/before.json | `591280502f81eed8e8591f2037418a156e75c42f97922e06d6dd83e95c96aec0`
../host-profiles/trim-vs-retain/after.json | `6339c89fe6e4e231da2ac3f3a5d8ef60d6ee03a86f219a2db2991d50ac056398`
