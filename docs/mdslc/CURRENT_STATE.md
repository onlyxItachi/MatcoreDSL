# MDSLC current state

Latest canonical engineering checkpoint: `25fb987aa413ab245fda58222214b6d931b7ac1b`,
normal merge of [PR #128](https://github.com/onlyxItachi/MatcoreDSL/pull/128).
See the [P6 integration record](agent-reports/source-timing-p6-integration-v1.md)
and the earlier [bounded repairs](agent-reports/bounded-repairs-integration-20261126.md).
The latest source feature remains [PR #105](https://github.com/onlyxItachi/MatcoreDSL/pull/105);
P5's executed producer/SDK remains frozen at `1ad7fe56b5fcb10efe37e523206228e9ef303f6a`.

## Architecture

```text
Ordinary C++ host + explicit closed mathematical regions
  -> Clang/Sema and frozen source/header/toolchain closure
  -> immutable Values, all-MAY-alias Storage and per-operation numerics
  -> ordered checks/effects and exact original Matcore MLIR witness
Sealed Program -> orchestration; private plans -> replay/consumption proofs
Optional forwarding retains guards and invalidates MAY-alias bindings.
Existing 2–8 TU program path remains separate from source-time tile requests.
Original host -> sealed ABI thunk + intrinsically isolated helper LLVM
Built-in GEMM -> Linalg/One-Shot -> CPU schedules or GPU outlining
Explicit old/peeled source tiles -> pinned PIC kit + local DSO/no-clobber bundle
Source/entry/request/profile + actual artifacts -> typed final publication
Strict full/tail tiles retain increasing scalar K and separate f32 mul/add.
LLVM targets retain x64 ISA/AArch64 and bounded NVVM/ROCDL realizations.
Reassociate permission -> separate x64 AVX2/FMA realization
Opt-in strict lhs pair -> qualified CPU / NVVM / ROCDL routes
Private static SPIR-V -> checked shader bytes; no source/runtime candidate
Guarded execution -> ordered publication, owning observations, sticky failure
Matcore owns meaning/legality; upstream MLIR/LLVM own lowering.
Legacy mutating GEMM and separate platform/Python lanes remain intact.
```

## Material change and evidence

[P6](../performance/cpu/source-timing-p6-2026-12-03.md) passed one frozen
source-call wall-latency null/work-control experiment on the recorded Linux x64
host. All scheduling observations remain included; independent artifact and
raw-data audits passed. The producer's 347 local tests, four branch registrations
and 26 final-head hosted jobs passed, with hosted hardware skips recorded as
skips. This qualifies only the declared measurement controls: no source-variant
speedup, default policy or new execution authority. The measured SDK producer
remains `344c254e98ab4b36744c262320c68857b2d5041f`, not the later merge SHA.

[P5](../performance/cpu/source-pattern-p5-2026-11-10.md) is complete but
`INCONCLUSIVE_TIMING`: all 18 ratios null, 78/270 measured aggregates rejected
solely for nonzero involuntary switches, 0/15 pairs qualified. No win/loss ratio
or clock defect follows. P1 remains globally inconclusive with its one bounded
2.45145x old-5x3 loss unchanged; neither campaign is reclassified or repeated.

## Unsupported or unproven

Source-time tiles remain explicit baseline generated-strict, single-TU Linux
x64/AArch64 complete executables with none or checked forwarding, using coherent
Clang/LLVM/MLIR 21.1.8. No -c/program
tile selection, other ISA requests, fused-pair tile composition, executable imports,
cache reuse, post-publication relocation or automatic tuning. Caller lifetime/race,
allocator/runtime/trusted-loading preconditions and huge-empty/K=0 bypass remain.
No new GPU/Vulkan source mapping, residency/asynchrony, general rank-N/views,
Metal/NPU, generated-region Windows, universal interchange or performance policy.
Existing GPU work/failure/sanitizer limits and private SPIR-V authority limits stay.
Experimental API/ABI is not frozen. Issue #15 remains partial/open; #20 design-only/open.

## Exactly one next boundary

**[P7 / Issue #129: one old-versus-peeled 5x3 source-call comparison](https://github.com/onlyxItachi/MatcoreDSL/issues/129).**
P6 justifies attempting a prospective comparison, not claiming its outcome.
Use one fixed workload with independently published same-kind controls, matched
ownership/strict semantics and separately frozen order, materiality and budgets.
Review actual issued code and reconstruct every raw result independently. No
P7 collection, peeling benefit, P1/P5 rescue or automatic policy is yet established.
