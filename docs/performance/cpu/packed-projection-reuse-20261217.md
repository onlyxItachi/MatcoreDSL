# Projection and reuse together: bounded evidence

On one installed Linux x86-64 compiler, adding projection to reuse
reduced the median paired **whole-call wall latency** by 12.20% on the
larger packed aggregation. No qualified direction on the small input.
Neither an optimizer default nor a claim about a model, provider or GPU.

## What ran

`7b5a6dca2ba9696c2519a489cece89823ea695b4` (compiler tree
`9ee070f2c59c28160f4fabc3aa8d0f70f20ab70a`), Clang/LLVM/MLIR 21.1.8
scalar Release without OpenBLAS, accelerators, testing or instrumentation.
Four ordinary shared-library entries from the existing
[packed source](../../../compiler/examples/experimental/attention_residuals.mdsl)
through completion, changing the entry name only. MLIR-native,
generated-strict, baseline shims, FP32 with explicit host expf. Each arm
uses the same SDK. Scope: normalization, projection, shifted softmax and
weighted sum on a packed history, not training or a full application.

- H: none. R: reuse-last-use at 6,7,12,16,20,22.
- P: project-broadcast checks 9,15,19 and projects into fresh consumers.
- C: project-then-reuse has P's checks and takes **only** 6,7,12,22.
  Not the sum of isolated savings. The small broadcast input stays live
  through the next operation; projected consumers cannot take their lhs.

Independent review matched 253 pins including 51 stages per arm, public
and private identities, call paths, arithmetic checksums and 72 batch
records. Untimed loader trace, not a timed instruction trace. Same-SDK
Result methods may share resolution. The previous Dec 15 control and math
identities matched but not final DSOs. The prior wrapper-time discrepancy
is **not** repaired retroactively. No pooling or cross-revision inference.

## Complete successful call

Ryzen AI 9 HX 370, performance governor, CPU 10, no simultaneous campaign
build. Warm disjoint buffers, one process/thread. Include validation,
snapshots, allocation, math, publication, observation, status and
destruction. Exclude setup and oracle. Small S×B×T×D 4×1×8×32, large
8×2×32×64, respectively 2048 and 64 calls/batch. HRPC warmup at 1/8 count,
then HRCP PCRH RPHC CHPR PCRH HRCP CHPR RPHC. No exclusions.

Arm | Small µs median | Max/min | Large µs median | Max/min
---|---:|---:|---:|---:
H | 10.336 | 1.013 | 230.247 | 1.045
R | 9.970 | 1.014 | 185.904 | 1.020
P | 10.040 | 1.012 | 205.786 | 1.036
C | 9.786 | 1.008 | 163.186 | 1.031

Contrast | Small paired median [min,max] | Large paired median [min,max]
---|---|---
C/R primary | 0.97944 [0.97370,0.99251] | 0.87805 [0.86336,0.89003]
C/P | 0.97480 [0.96757,0.98102] | 0.79089 [0.77462,0.81355]
C/H | 0.94344 [0.93654,0.95167] | 0.71196 [0.67757,0.72043]

Require ≥1 ms per measured batch, arm spread ≤1.20 and **all eight**
ratios ≤0.95 or ≥1.05. All three comparisons qualify lower only on large.
Thread/wall and nested clock gates passed: total batch, host and outer
wall 1.078199 / 1.084129 / 1.086921 seconds. Sibling CPU 22 was active;
11 involuntary switches, 387,473 minor faults. No core isolation, mechanism
attribution or uncertainty estimate. Status checked on each call, final
bits and inputs per batch. Independent finite oracle rounds per step,
same expf. Untimed checks include retained observations and failures at
3 and 24. Not a qualification for every exceptional value or fault.

## Allocation mechanism — separate, untimed

C++ ordinary and array allocation interposition, warm calls on same
issued libraries and shapes, different simple data (constant ones,
zero query). All requests retired after dropping the Result. These are
requested live bytes, **not** RSS, allocator internals or bandwidth.

Arm | Requests | Small peak bytes | Large peak bytes
---|---:|---:|---:
H | 70 | 38,224 | 1,104,656
R | 52 | 29,072 | 833,872
P | 61 | 33,648 | 969,264
C | 49 | 24,896 | 702,720

Each small Result retained 1,144 bytes, each large 16,504. Total
requested equals peak here. Storage pressure can fall without reducing
small-call latency enough to meet a prespecified threshold.

## Local replay

Ignored `benchmark_reports/alpha-advancement-20261217/packed`: see
PLAN.md and `python3 -IB run.py replay` on the original immutable inputs.
SHA-256: prepared `0a2a307fcf9439c3445cacdb1587f61557fc1e0c9fc33fbeeca7b00274890e47`,
summary `c02e476345aeaa192f170592757ff2b68748c0ed5cbb65968bcbbb38a7867a2b`,
sibling storage-probe/untimed-PACKED-70t5t3c5/result.json
`41613946178167c810746e1be2af47c43e4e3b9b07da4ec38545c1005aa8ad6e`.
The result is local, not a portable SDK payload or signed provenance.
