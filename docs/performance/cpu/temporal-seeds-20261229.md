# Borrow the initial state of a dense recurrence

**Borrowing reduced median paired warm-call latency by 8.68% on the
small input and 30.68% on the large input with four-lane packing.**
With the scalar schedule the reductions were 8.71% and 23.38%.
This comparison measures the whole checked call under two input
policies, not the cost of a copy in isolation.

[Reproduction](../../../compiler/benchmarks/temporal/README.md#borrowed-seeds) ·
[Client checks](../../mdslc/agent-reports/temporal-seed-client.md) ·
[Earlier, separate coordinate study](temporal-coordinates-20261229.md)

## Same recurrence, two choices

The four generated entries use [one source](../../../compiler/benchmarks/temporal/advanceR.mdsl)
with only the entry name changed. Each reads X, applies `x = x*x + (-0.5f)`
four times per coordinate, publishes Y and observes Y. The count comes
from the caller. Multiply and add round separately to binary32 at each
step. B and P borrow X through the recurrence at frontier 2 instead of
snapshotting it at frontier 1. The result is still private until publication.

Median ns per warm call:

| Arm | 2×3×4×17 | 2×95×8×67 |
|---|---:|---:|
| R — owned, scalar | 1,340.77 | 357,585.73 |
| B — borrowed, scalar | 1,225.72 | 277,256.28 |
| V — owned, pack four | 914.69 | 235,810.70 |
| P — borrowed, pack four | 832.90 | 164,034.53 |
| C — checked fixed-four Clang C++ | 527.72 | 205,265.12 |
| D — disjoint arithmetic only, Clang C++ | 76.60 | 19,137.13 |

C had a lower median than every generated arm on the small input and all
but P on the large one. D had the lowest median on both. These are
descriptive controls. C includes similar checks, snapshots, FP scope,
publication, status and observation, not identical allocation, provenance
or failure obligations. D omits them. Both call the same separately
compiled [fixed-four loop](../../../compiler/benchmarks/temporal/direct.cpp)
over a flat span (`-O3 -march=x86-64 -fno-fast-math -ffp-contract=off -fno-lto`).
Subtracting D does not isolate orchestration cost.

## Paired results

Median of the 12 within-row raw latency ratios [min, max], not a ratio
of medians. All ten comparisons qualified as lower. P/V and B/R change
only the requested input policy; P/B and V/R change the schedule. P/R
changes both and cannot separate their contributions.

| Pair | Small | Large |
|---|---:|---:|
| P/V | .9132 [.8996, .9236] | .6932 [.6734, .7196] |
| B/R | .9129 [.8458, .9365] | .7662 [.7354, .7952] |
| P/B | .6801 [.6720, .6905] | .5957 [.5794, .6389] |
| V/R | .6803 [.6256, .6952] | .6660 [.6311, .6766] |
| P/R | .6205 [.5683, .6336] | .4620 [.4385, .4699] |

- One measured process, disjoint storage. Each shape starts with PVBRCD
  at one-eighth repetitions, then PVDBCR VBPRDC BRVCPD RCBDVP CDRPBV
  DPCVRB and those rows in reverse row order. Each position and directed
  within-row transition occurs twice. Small: 32,768 calls per measured
  batch; large: 128. All 156 batches retained, including 12 warm-ups.
  No retiming.
- `CLOCK_MONOTONIC_RAW` covers synchronous calls, including checked status,
  result destruction and retention of the last observation where applicable.
  Compilation, setup and full-buffer validation are outside the batches.
  After each batch, not each repetition, the client checks guards and
  compares output bitwise to a step-major binary64 oracle rounded to FP32
  after each operation. It mutates Y before checking the retained snapshot.
  Untimed probes cover overlaps, competing descriptor faults, empty shapes,
  zero, 1/2/9 and invalid high-bit counts, FP restoration and FMA sensitivity.
- Preregistered per arm and shape: each measured batch ≥1 ms, max/min
  ≤1.20, thread time between .90 × raw and 1.01 × raw + 2 µs. Both arms
  must pass and all 12 ratios must be ≤.95 for lower or ≥1.05 for higher;
  otherwise inconclusive. All arms passed. Minimum measured 2.412 ms,
  worst spread 1.1041. Independent raw-row recomputation matched replay.
- Shared AMD Ryzen AI 9 HX 370, Linux x86-64, CPU 10, performance governor
  with boost. The caller recorded an exclusive advisory lock, not machine
  isolation. Over the 26.92 s outer command including compilation and checks,
  SMT sibling 22 added 44 busy ticks at 100 Hz. No change in swap page-in,
  page-out or OOM counters. These are not per-batch readings.

## Exact local record

Issuer `1e5a7ce71884e9e74bc273b19b84f9de6d4fe6f7`; harness
`0aea60ef9142fd00a824492cd54a36db1036f17b`. Relocated scalar CTest
development SDK, uninstrumented Clang/LLVM/MLIR 21.1.8 Release, testing,
ccache and compile-only GPU issuer enabled. No accelerator execution.
Unlike earlier studies, OpenBLAS 0.3.32 was mapped, with OMP and OpenBLAS
set to one thread. Provider SHA-256
`be2e7d119279836105e0361be92c78dbcd8a6e7357e74339bdbb32a5195ee35e`.
No BLAS computation, cross-study comparison, release or dispatch claim.

All 257 campaign file pins and loaded mappings verified. All 51 stages
per arm matched preflight. Within each pair (P/V and B/R), only
`region.executable.mlir` and `region.control.ll` changed for borrowing.
The mapped libraries reach `borrowRanked` in P/B and `readRanked` in V/R.
Each linked tensor body matched its issued object byte for byte. Only P/V
contain packed multiply/add and a scalar row tail; B/R are scalar.
This identifies the linked code, not retired instruction counts.

Local records under `benchmark_reports/alpha-advancement-20261217/temporal-seeds`:

| Record | SHA-256 |
|---|---|
| SDK receipt (separate) | `1915dc8b5bf2c0ae62d27f96f03cfe1438a129ba250109d4ac9e5b587e56a5b1` |
| PLAN.md | `9b614d5437d560d9583566fcaea1eca8bf84d7ad959cd3947007d0ce4c6cb0d8` |
| launch.json | `ee1df3f1cee5b7893122a2c6c93aa580ad3877525069c577b8bd917f18ff91e7` |
| preflight/report.json | `f1dc83eefee207893df4466985977facb54a215cdfda585b5218520c89a07290` |
| campaign/report.json | `03909b571c860bce6a7b368c75b249474fdb4f95b51a997d66657b368d7ab653` |
| campaign/measure.txt | `d3ce89a9cc3c78f5ec9af1f90f7bdeafdbbc1f3fa22c3c8d53e8f6c1ca90973d` |
| qualified.json | `190da326aa38d8cb72801d7b47ac0282be05be21adbdbfe8feff9128e4bfa53f` |
| cross-check.json | `88f90aa8b50d2257ef8cf4ba9ec1bac61a59fdf3536b9912b972a5b85d65014a` |
