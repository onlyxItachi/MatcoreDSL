# Packed mapped reduction: a traversal-order counterfactual

**Recover the lost locality; do not generalize a policy from this result.**
On the large packed Attention Residuals case, changing one mapped reduction's
loop order lowered median paired whole-call latency by 20.98% versus the
regressed policy. A win against the pre-fusion control was *not* established.
This 28 December 2026 UTC experiment follows the
[negative first result](packed-traversal-20261227.md). Arm letters are local
to each study. No pooling, retry or replacement of that trial.

## What changed

Research revision `f60afef461e73a74e07b8a2882b4100daff2c254`. Same packed
[program](../../../compiler/examples/experimental/attention_residuals.mdsl)
through completion except entry names. One relocated Release SDK, scalar CPU,
MLIR-native generated-strict; testing, sanitizer, GPU and BLAS off. All four
callers use `--retire-temporaries`, projection at 9/15/19 and takes at 6/7/12:

| Arm | Research `--optimization` | Map → sum |
|---|---|---|
| H | project-then-reuse | none |
| R | project-broadcast+fuse-inner-sum+reuse-last-use | 4 → 5 |
| P | project-broadcast+fuse-map-sum+reuse-last-use | 4 → 5 and 22 → 23 |
| C | project-broadcast+fuse-map-sum-input-order+reuse-last-use | same; interchange 23 |

At 4 the square disappears. At 22, removing a tensor does **not** save
a second fresh allocation: R already reuses the left operand's storage.
R retires 1 at 22 and 22 at 23. P/C retain the checked frontier at 22,
consume 21 and 1 directly and retire both at 23. H has 16 resets; R/P/C
have 15. Check the actual releases and all 25 branches, not just op counts.

At 23, after One-Shot bufferization and before Linalg-to-loops,
interchange the buffer form of the Linalg generic from B,T,D,S
to S,B,T,D, where S is the ordered reduction. This changes traversal
among outputs, not the increasing-S sequence for any one output. Keep
the +0 seed, separate f32 multiply and add, and fresh private result.
The larger strided inner S traversal advances by 16 KiB in the dense input.
In the issued P/C modules the control agrees and only mathematical body
`__mdsl_tensor_body_8590197781` changes. For dispatch signature
`0x200040415` the linked P path includes scalar mulss/addss at
0x15aa6/0x15aac; C includes packed mulps/addps at 0x15651/0x15661 and
a scalar path. Binary offsets are local to this build. Static code is
not executed-path sampling or attribution to SIMD, caches or stores.

## Method and results

Ryzen AI 9 HX 370, Linux x86-64, Clang/LLVM/MLIR 21.1.8, performance
governor, one process pinned to CPU 10, workstation lock, not exclusive
hardware. Warm disjoint buffers. Call includes checks, snapshots, math,
allocation, publication, observation, status and destruction. Excludes
caller allocation, initialization and oracle. Before and after, check
owned observation after destruction/output overwrite and refusal prefixes
at 3 and 24. Per call check status; after each batch check inputs and
publication bits against source-major reference with explicit f32 rounding
and the same host expf. Not per-iteration content verification, exceptional
input coverage or fault injection.

In S×B×T×D order, 2048 then 64 calls per batch. HRPC warmup at one
eighth; HRCP PCRH RPHC CHPR PCRH HRCP CHPR RPHC. All 72 rows retained.
Medians of measured monotonic wall µs/call:

| Shape | H | R | P | C |
|---|---:|---:|---:|---:|
| 4x1x8x32 | 9.902273 | 9.724625 | 9.621925 | 9.445836 |
| 8x2x32x64 | 116.188211 | 113.576344 | 138.699789 | 109.768922 |

C/P is primary per shape. Require every measured batch ≥1 ms, max/min ≤1.20
per arm and all eight paired wall ratios ≤0.95 or all ≥1.05. Integer gates
before rounding. Minimum measured 6.94 ms, maximum spread <1.023; measured
thread CPU/wall 99.6–100.1% (rounded outwards). No confidence intervals.

| Cell | Change | Median ratio | Min–max | Decision |
|---|---|---:|---:|---|
| 4x1x8x32 | C/P | 0.980624 | 0.97574–0.98898 | inconclusive |
| 4x1x8x32 | R/H | 0.982769 | 0.97669–0.98598 | inconclusive |
| 4x1x8x32 | P/R | 0.988378 | 0.98505–0.99553 | inconclusive |
| 4x1x8x32 | P/H | 0.971747 | 0.97088–0.97478 | inconclusive |
| 4x1x8x32 | C/H | 0.953728 | 0.94807–0.96018 | inconclusive |
| 4x1x8x32 | C/R | 0.972180 | 0.96568–0.97683 | inconclusive |
| 8x2x32x64 | C/P | 0.790182 | 0.77893–0.79980 | lower |
| 8x2x32x64 | R/H | 0.978222 | 0.96326–0.98308 | inconclusive |
| 8x2x32x64 | P/R | 1.227749 | 1.20825–1.23992 | higher |
| 8x2x32x64 | P/H | 1.195397 | 1.18314–1.21092 | higher |
| 8x2x32x64 | C/H | 0.945954 | 0.93007–0.95509 | inconclusive |
| 8x2x32x64 | C/R | 0.965674 | 0.95583–0.97516 | inconclusive |

Two large C/H pairs miss the margin. P/H repeats the direction of the
earlier setback. R/H and C/R do not justify enables or exclusions. A
general cost decision would need independent geometry, alignment, cache
and reuse coverage, not a workload name. No default change.

## Retained local evidence

`benchmark_reports/alpha-advancement-20261217/locality-study/`, not
distributed in Git. Independent reduction of 64 measured batches,
207 stages and all twelve decisions; pinned receipt replay passed.
From the retained directory with frozen inputs:

```sh
/usr/bin/python3 -IB run.py replay --revision f60afef461e73a74e07b8a2882b4100daff2c254 --prepared a58d0bd58f0c1d4eea50e70e95c543114f6fc913d0a2755343b06e204033cc02
```

File | SHA-256
---|---
SDK receipt | `eba52a38107b18def1d987a4451534fc1f4aa2932df200bace39e50a53535a25`
PLAN.md | `04cc5f84b040b520be6ce62e9891ecee5259da9e105999017aabd9d6b5f078a9`
run.py | `f1920bab7883ec0ad654a1496efd660e8e7b549cacf4d41868f2f589f6e93e77`
host.cpp | `cdf45849da4e9c387a9f92c878b942b3cd082a3f8a176a1c5bd080a8c9eaf518`
prepared.json | `a58d0bd58f0c1d4eea50e70e95c543114f6fc913d0a2755343b06e204033cc02`
stdout.csv | `4f139d3a240e2331e09b53c11865ee02263195d7c3fe4d6625274d6e72333603`
raw.json | `fdd0dd16d9fb75a89af4add595fa81a62898889279d258773bc25abbcca0dcff`
summary.json | `2b8db7c7848081781018f0577f38c6ce231e4efb0a5524d82c561ca45ca442c6`
