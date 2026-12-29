# Exposing four steps to the backend

**Expanding a short recurrence reduced warm call latency on both test shapes.**
With exactly the same literal step, the median paired reduction was 37.1%
on 408 elements and 37.8% on 101,840. The checked C++ control still had
lower median times. This supports an [explicit policy](../../mdslc/ITERATE_SCALAR_V1.md#expand-short-static-steps),
not a default or a speed prediction for other bodies or trip counts.

## Which change mattered?

One external C++ caller, four compiler-issued shared regions and two
Clang controls in each study. Each element starts at the same input and
repeats `x = (x * x) + offset` four times (offset −0.5). Each multiplication
and addition rounds separately to FP32. For the checked arms: one read, one
publication, one owning observation. The caller checks status and destroys the result on
every invocation, retaining the final observation. Numerical comparisons,
checksum and inspection of the retained snapshot happen outside each timed
batch. Disjoint storage for timing; shifted overlap, in-place, empty and
malformed descriptors, denied publication, nondefault FP state, wrong
counts and a contraction discriminator are untimed controls.

- N: [eight explicit operations](../../../compiler/benchmarks/temporal/advanceN.mdsl)
  without optimization. F: the same sites under `fuse-map-chain`.
- L: one literal four-step site. R: the [parameter-count version](../../../compiler/benchmarks/temporal/advanceR.mdsl)
  with 4 supplied at run time. U: L under `unroll-iterate`. U and L
  differ in entry name and compiler request, not the formula or count.
  Count-sensitive controls pass a high bit to the ignored caller count
  and exercise one, invalid and zero on R.
- C: [checked Clang C++](../../../compiler/benchmarks/temporal/checked.cpp)
  with a fixed count, explicit validation, scoped FP, input snapshot,
  separate output, publication, status and owned observation. It is not
  the SDK ABI or an identical allocator, provenance or failure implementation.
  D: [the same arithmetic alone](../../../compiler/benchmarks/temporal/direct.cpp)
  on disjoint buffers with caller-established FP state. Neither is a
  drop-in replacement. Both are context only; D excludes the checks and
  effects. Clang 21.1.8, C++20, separate TUs, `-O3 -march=x86-64
  -fno-fast-math -ffp-contract=off -fno-lto`.

Only ratios **within a study** are paired. N/F have more checked math
sites than L/R/U. Similar successful results do not establish the same
failure prefixes or authorize rewriting one program to the other.

## Results

Median microseconds per warm call. No compile, load or start-up times.

| Study | Elements | N | F | L | R | U | C | D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 408 | 3.977 | 3.175 | 1.290 | 1.305 | — | 0.537 | 0.076 |
| A | 101,840 | 823.558 | 228.846 | 355.661 | 355.272 | — | 207.897 | 19.337 |
| B | 408 | — | 3.194 | 1.300 | 1.334 | 0.818 | 0.545 | 0.077 |
| B | 101,840 | — | 222.726 | 345.124 | 345.701 | 214.589 | 201.730 | 19.096 |

Median [min, max] of the 12 within-row latency ratios; lower favors
the numerator. A tests L/F first, R/L second. B tests U/L first, U/F
second. Other pairs are contextual.

| Study | Ratio | 408 elements | 101,840 elements |
|---|---|---|---|
| A | L/F | 0.407 [0.403, 0.415] lower | 1.559 [1.494, 1.645] higher |
| A | R/L | 1.008 [0.997, 1.023] inconclusive | 0.997 [0.941, 1.053] inconclusive |
| A | F/N | 0.798 [0.791, 0.802] lower | 0.273 [0.228, 0.293] inconclusive |
| A | L/N | 0.325 [0.320, 0.330] lower | 0.422 [0.342, 0.458] inconclusive |
| A | R/N | 0.328 [0.326, 0.330] lower | 0.428 [0.325, 0.457] inconclusive |
| A | R/F | 0.411 [0.409, 0.414] lower | 1.563 [1.424, 1.627] higher |
| B | U/L | 0.629 [0.583, 0.636] lower | 0.622 [0.614, 0.644] lower |
| B | U/F | 0.257 [0.252, 0.259] lower | 0.963 [0.934, 0.994] inconclusive |
| B | R/L | 1.024 [0.965, 1.058] inconclusive | 0.999 [0.985, 1.021] inconclusive |
| B | L/F | 0.408 [0.404, 0.433] lower | 1.546 [1.505, 1.574] higher |
| B | R/F | 0.418 [0.410, 0.433] lower | 1.548 [1.505, 1.586] higher |

A's large N failed spread (1.350). Its three ratios are inconclusive
despite their magnitude. Every B arm met the stability checks. B's large
U/F was below one in all 12 rows, but only one row met the 5% margin.
Neither study resolved R/L; that does not establish equality.

## Why test expansion?

In A, L beat eight fused source maps on the small grid but lost on the
large one. L and R have the same math object. They reach a scalar loop
at count four, below LLVM's eight-step body. F contains a packed path.
A literal in region control did not specialize the separately issued
math body. We therefore tested the existing verifier plus a bounded
SCF transformation against an unchanged source recurrence in B.

The B caller reaches U's public entry, checked site 2 and
`strictIterateTensor`. Its linked `__matcore_strict_tensor_v2` tests
the site, signature 1053, pointers and count four before applying the
body. There is a four-lane path guarded by width and address separation.
Four successive `mulps` / `addps` pairs operate across independent
coordinates. Scalar `mulss` / `addss` paths remain for tails. Fresh
private output and row lengths 17 and 67 are consistent with a packed
prefix plus 1 or 3 residual elements. This is a linked-code observation
and path analysis, **not** a retired-instruction count. Neither the effect
of vectorization alone nor a universal benefit from expansion follows.
The C and D times motivate investigating retained storage and entry costs
separately. They cannot partition the gap.

## Method and replay

Linux 7.0.0-56-generic x86-64, Ryzen AI 9 HX 370, logical CPU 10,
`amd-pstate-epp`, performance governor, boost on. Clang/LLVM/MLIR 21.1.8,
relocated experimental scalar Release SDK, tests/ccache/OpenBLAS off.
Existing hybrid, providers and default policies unchanged. Processes
shared the workstation under an exclusive coordination lock. The outer
windows (including compilation) were 26.27 and 24.11 s. SMT sibling CPU
22 had 49 and 18 busy ticks at 100 Hz. A had seven host-wide swap-ins,
B had none. Neither had swap-outs or OOM kills. No machine isolation or
claim that these events occurred in timed batches.

One timed process per study after a separate correctness process.
Grids [2,3,4,17] and [2,95,8,67] in
that order; 32,768 and 128 calls per measured batch respectively.
One warm-up per arm (one eighth the repetitions), then a six-row balanced
order and the same rows in reverse order. Each arm occupies each position
twice and each directed within-row pair occurs twice. No trial discarded
or retried. Both shapes match the independent step-major FP32 oracle
(bitwise) and hashes `b30415dd2f6eafe6`, `bd1af463eaae8616`.

Each arm requires valid receipts, exact CPU, raw/monotonic clock agreement,
all raw batches ≥1 ms, max/min ≤1.20 and per-batch thread CPU time
between 0.90 × raw and 1.01 × raw + 2 µs. Ratios require both arms;
**lower** only if all 12 ratios ≤0.95, **higher** only if all ≥1.05,
otherwise inconclusive. See the [installed study](../../../compiler/benchmarks/temporal/README.md)
for exact issuance, validation and offline replay.

Original local roots: `benchmark_reports/alpha-advancement-20261217/`,
`temporal-loop` (A) and `temporal-unroll` (B). Each has the prospective
`PLAN.md`, SDK-linked `launch.json`, `campaign/`, host records and offline
checks. Raw measurements are not distributed. The independently reviewed
replay checked 156 rows and 205 stage references per study, 11 mapped
images each, and 256 / 257 file pins respectively. Replay of the original
reports needs their pinned installations, inputs and host files.

- A: compiler `5846ae287e415582faf581bfbd237d164a8d26b2`,
  harness `1be82647186ed2d979beaa8146235d4e4be72b4c`.
  SDK receipt SHA-256 `eac3720564769cd05ebeaf62de2d2e81d97870164b49fe575e6f67eb3e6a9c49`,
  plan `2fccb6b23bc34a2d510cb7aac0619a03e2b905c43485da34c6bbc627f781542e`,
  report `f179c8b7b1925637302fe08a5ea03867fb5d781de71e86571b20eeeeb8474546`,
  measurement text `84948880cf50ce0c64833e3cc70c67cb3980ecad33437cb9536b4da156422b6e`.
- B: compiler `9e6dcd25d1097c4bed0a503a68c99a9957365cce`,
  harness `baf75d3e6e5b39837f0e622ab8f25573fa18e472`.
  SDK receipt SHA-256 `00d91791c12f229979f05692b4e844ebe9b188d25747c3b4b7ee26db9cc7e91e`,
  plan `9d3ed0d1a06dcfa705c3ddd7d22a1c1bd643ad1c3155df57b374747bf7e11a23`,
  report `623c99ad9354a02a6e37721bcb21653b2aff72311775d620c06fe24f895dfe0d`,
  measurement text `bb2d9d4818cd4da80e07659f3969fb3804b183635875d243561737a4c78a9709`.
