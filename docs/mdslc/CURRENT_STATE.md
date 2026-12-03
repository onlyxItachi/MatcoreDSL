# MDSLC current state

Latest canonical engineering checkpoint: `457148fbc7813fa3f89f9add203e96c4cbca3f27`,
normal merge of [PR #135](https://github.com/onlyxItachi/MatcoreDSL/pull/135).
See the [install-layout integration record](agent-reports/issue121-integration-v1.md)
and preceding [SASS-gate checkpoint](agent-reports/issue116-integration-v1.md).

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

[#121](https://github.com/onlyxItachi/MatcoreDSL/issues/121) is fixed: installed
Runtime include paths and the planner's relative loader path now follow actual
GNU install directories. Default/nested relocated consumer and C17 packages ran
on Linux and Windows. Independent source review and all 26 final-head hosted
jobs passed; Windows' custom test did not replace the frozen default ZIP.
This is packaging qualification, not new execution authority or an ABI change.

The [P7 result](../performance/cpu/source-pattern-p7-2026-12-03.md)
qualified 65.4–66.6% lower whole-call latency for peeled versus old 5x3 on one
strict 33/35/37 workload/host. It is not isolated peeling causality or a general
ranking. Its measured SDK remains `344c254e98ab4b36744c262320c68857b2d5041f`.

[P5](../performance/cpu/source-pattern-p5-2026-11-10.md) and P1 remain globally
inconclusive; their negative results, source identities and raw evidence are
unchanged. No parity, default-dispatch or general performance policy follows.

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

**[Issue #114: explicit GPU block-index bounds](https://github.com/onlyxItachi/MatcoreDSL/issues/114).**
Qualify rejection of recipe-external inherent bounds in the exact outlined GEMM
classifier. Generic MLIR verification and a discardable-attribute sweep do not
establish that contract. Preserve issued products; no kernel, target, schedule,
numerical permission or runtime-authority change.
