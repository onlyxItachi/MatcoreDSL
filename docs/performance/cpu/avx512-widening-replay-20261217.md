# AVX-512 4×32 replay: both cells inconclusive

Separate from the [native/OpenBLAS audit](native-replay-20261217.md).
Question: can the historical widening change alone reproduce a lower
hot checked latency? No direction qualified, even though the primary
ratios look favorable. Keep both cells. This is not a claim on today's
planner, strict generated FP32, a provider, or Issue #15.

## Frozen experiment

A `e778c64f1d7c527ff6d509599a713c937b151c2e` → direct child B
`89023a37c5d0e720d9a682d388875de77ac5aa0f`.
Clang 21.1.8 Release (-O3, NDEBUG), Ryzen AI 9 HX 370, Linux x86-64,
CPU 10, performance governor. The paired 16-member archives differ only
in cpu_packed_avx512.cpp.o. Common caller object; one warm thread through
`cpu_execute_packed_avx512_v1` with checks, transient A/B packing, hot
caller workspace, status and loop overhead. Excludes setup, caller
allocation, reset and oracle. Finite inputs; native FMA compared with a
double bound and ordered FP32 FMA bits, plus canary and input checks.
Not strict multiply-then-add semantics. Untimed GDB check at M=192, K=256:
N=224 reached 672 × 4×16 (A), 336 × 4×32 (B); N=16 reached 48 × 4×16
each. The check demonstrates reachability, not profiling.

Eight paired passes AB BA BA AB BA AB AB BA (control opposite, alternating
first cell), 32 launches, five warmup and eleven measured batches per
launch (48 calls for N=224; 384 for N=16; CLOCK_MONOTONIC_RAW).
Each arm needed all 88 batches ≥1 ms, thread/raw in [90%,101% +
2 µs] and max/min ≤1.20. Direction required all eight paired medians
≤0.95 or ≥1.05 plus stable control in [0.90,1.10] for an isolated effect.
Retain all rows. Figures are medians of launch medians per call.

N | A µs | B µs | A / B spreads | paired B/A median | outcome
---|---:|---:|---:|---:|---
224 | 257.625 | 240.854 | 1.217 / 1.128 | 0.93488 | inconclusive
16 | 27.113 | 30.404 | 1.337 / 1.374 | 1.12307 | inconclusive

- N=224: 0.931896, 0.939545, 0.937751, 0.938836, 0.937122,
  0.930703, 0.931386, 0.932632.
- N=16: 1.132386, 1.154784, 1.115998, 1.127948, 1.111722,
  1.114245, 1.126800, 1.119334.

The primary A min/max are in the same launch. The unchanged-width
control is not an isolated branch-cost measurement: the same arithmetic
leaf now has a different caller, including an out-of-line compute_block
in B. Sibling CPU 22 was active (137 user+system ticks in ~11.3 s).
No attribution to SMT, frequency or instructions follows. The
[earlier sweep](../../mdslc/agent-reports/m7-avx512-kernel.md) used other
revisions, shapes, CPU and methodology; do not pool those results.

Independent review recomputed 352 measured aggregates and checked 35
frozen hashes. Local, ignored evidence under
`benchmark_reports/alpha-advancement-20261217/widen`. From that directory,
with unchanged local artifacts and workstation lock, verify only:

```sh
/usr/bin/python3 -B run.py replay ced74d8517b2c69e9f832be15c2713922d5ad7ec8bab915fa356329dfdc21a47
```

The argument is the prepared SHA-256. Summary SHA-256
`1a749d72f8567d6b71cfcbf3bd81efe982211079266a36a7f90b796b67e0533e`.
No new measurement, no signed or transferable authority.
