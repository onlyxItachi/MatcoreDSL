# MDSLC current state

Latest canonical engineering checkpoint: `ef865b868e1640de1b54656c29262c749bc507cd`,
normal merge of [PR #131](https://github.com/onlyxItachi/MatcoreDSL/pull/131).
See the [P7 integration record](agent-reports/source-pattern-p7-integration-v1.md)
and preceding [P6 method checkpoint](agent-reports/source-timing-p6-integration-v1.md).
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

[P7](../performance/cpu/source-pattern-p7-2026-12-03.md) qualified one fixed
strict M/K/N = 33/35/37 whole-source-call comparison: requested peeled 5x3 had
65.4–66.6% lower latency than old 5x3 across all eight matched contrasts on the
recorded Linux x64 host. All 160 measured aggregates and 32 warmups remain;
independent artifact/raw audits passed. All 26 final-head hosted jobs succeeded,
with actual hardware skips retained. This is one bounded observation, not
isolated peeling causality, a default policy or general performance claim.
[P6](../performance/cpu/source-timing-p6-2026-12-03.md) supplies the preceding
null/work-control method proof. The measured SDK producer remains
`344c254e98ab4b36744c262320c68857b2d5041f`, not either later merge SHA.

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

**[Issue #120: checked whole-static vector element-count admission](https://github.com/onlyxItachi/MatcoreDSL/issues/120).**
The optional inspection recipe creates transient M*N*K vectors, not just final
rank-two vectors. Bound their representability before upstream Transform,
without limiting mathematical tensor shapes or choosing hardware widths.
The separate candidate [PR #132](https://github.com/onlyxItachi/MatcoreDSL/pull/132)
is under qualification; no merge or new execution authority is implied here.
