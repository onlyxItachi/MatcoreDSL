# Retiring private tensors in the packed region — 17 December 2026

**Scope.** One predeclared, local Linux x86-64 study on the #173 candidate
`ec685cf1e460e440d129e8c45847af6ec5df53e8`, not a release result or a
new default. Installed non-instrumented Release SDK, Clang/MLIR/LLVM 21.1.8,
scalar CPU configuration, no OpenBLAS or accelerator, Ryzen AI 9 HX 370,
CPU 10 / performance governor. The [earlier projection/reuse comparison](packed-projection-reuse-20261217.md)
is a separate experiment; no samples are pooled.

## Question and checks

Does dropping compiler-private tensor owners on **successful last-use edges**
change storage and repeated complete-call time? Shared libraries compiled
from [the same packed aggregation](../../../compiler/examples/experimental/attention_residuals.mdsl)
through completion (entry renamed), linked to one installed-header C++ host.
MLIR-native, generated-strict, baseline shims, FP32 plus explicit host expf.

- H: fresh; R: H + `--retire-temporaries` (23 releases).
- P: `--optimization project-then-reuse`; C: P + retirement (16).
  Both project 9/15/19 and take at 6/7/12/22. Neither virtual values nor
  previously transferred owners should be retired again.
- 51 stages per entry. Matched arithmetic inside each pair; checked guard,
  dispatch, publication and failure control including actual reset operands.
  Independent source-major oracle with rounding to float after each operation,
  same expf. Every call checks status. Every batch checks final published
  bits and input preservation. Untimed controls include the owning snapshot
  after output overwrite and result destruction, counters and failure prefixes
  at 3 and 24. No injected allocation failure or general exceptional-value claim.

## What was measured

Warm disjoint buffers, one pinned thread. Checks, snapshots, allocations,
math, publication, observation, status and destruction included. Caller
setup, verification and printing excluded. Per size one HRPC warm-up
(1/8 batch) followed by HRCP PCRH RPHC CHPR PCRH HRCP CHPR RPHC; 72 total
batches including warm-ups, none removed. Medians below in µs/call;
ratios are medians of within-row ratios, **not** ratios of medians.

| S×B×T×D (calls/batch) | H | R | P | C | primary C/P [range] | secondary R/H [range] |
|---|---:|---:|---:|---:|---|---|
| 4×1×8×32 (2048) | 10.515847 | 10.347781 | 9.747427 | 9.923597 | 1.015929 [1.012073,1.024172] | 0.983282 [0.980625,0.990521] |
| 8×2×32×64 (64) | 230.024945 | 161.398523 | 163.490320 | 115.904891 | 0.708004 [0.703050,0.717852] | 0.702185 [0.697342,0.706564] |

Both large contrasts clear the predeclared lower-time gate (all 8 ≤0.95).
Both small contrasts are **inconclusive** (including C trending slower;
higher would require all 8 ≥1.05). Measured minimum 7.401823 ms (gate 1),
maximum within-arm max/min 1.014264 (gate 1.20); thread/wall 0.999154–1.000045
and maximum absolute elapsed difference vs MONOTONIC_RAW 103 ns. Outer
clock and child-accounting checks passed. Neither a pinned process nor the
sampled idle sibling proves exclusive hardware or a cause.

## Separate storage evidence

Untimed ordinary C++ allocation interposition, different inputs. Peak
simultaneously live **requested** bytes:

| elements | H → R (70 requests) | P → C (49 requests) |
|---:|---:|---:|
| 1024 | 38,224 → 16,896 | 24,896 → 12,912 |
| 32768 | 1,104,656 → 524,928 | 702,720 → 394,096 |

Counts and total requested bytes did not decrease within either pair.
Live at return: 1,144 / 16,504 bytes by size. This is lifetime shortening,
not allocation elimination, process RSS or evidence of reduced cache traffic.
For a new experiment use the [installed seven-arm diagnostic](../../../compiler/benchmarks/packed_storage/README.md).
On 27 December two independent issuances reproduced all 14 sets of request
totals and peaks with the retained SDK; this did not rerun the timing.

## Local provenance

The original untimed receipt in `alpha-advancement-20261217/` is
`storage-probe/untimed-PACKED-f23fgik_/result.json` (SHA-256
`4efc86a9b81c744ec04326e4e129114e62a223bf2ca8c4c83b303a4a81ac7ff4`).
The [new diagnostic](../../mdslc/agent-reports/installed-controls-v1.md)
is a separate capture outside the timing directory.

Operator archive `alpha-advancement-20261217/retirement/`, launch
02:29:24 UTC. SHA-256, not a promise these machine-local captures are in Git:

```text
acd68604c14c8969e306e8c03d9b81f27ba5910735e76fde46e0912e427d7131  PLAN.md
20a39b4c46ec448fb5577895a3fa48f594d92055f17261cb7b29ebddbb2199da  prepared.json
125135bb77682cad0e837336c8b4ac23660fc570107027008e4283de5a567598  launch.json
e46c92aa99ba0c5e775c5650bd4a119f66c1b32a4ea068340d9fc2bce9c1db43  raw.json
2c6a4b49ee611fb0c88045e7da1ef12767a855b04ae0b8a7e843dcd25127fc38  summary.json
ea81117c7de5e988f176b8f1e34fd646708c45977dc4b326ff1b25495f7dbb16  requests.json (27 Dec installed diagnostic, separate)
```

An independent recheck on 27 December reproduced the 72 checksum records,
32 paired ratios and gates from the captured integers. All 44 installed files
and 204 stage hashes checked out. Only **250/253** frozen files still
matched: glibc, its loader and libm changed on the host. The recheck is **not**
a clean frozen-environment replay; preserve the original one-shot result
and issue a new series before comparing across environments.
