# MDSLC current state

Latest canonical engineering checkpoint: `4970bde07a210d79dd818bb5ce2d4aa72c3e59bc`,
normal merge of [PR #138](https://github.com/onlyxItachi/MatcoreDSL/pull/138),
live-verified on 2026-12-05. It follows #136 and #137 in normal dependency order.
See the [diagnostic repair](agent-reports/issue118-clang-diagnostics-v1.md),
[GPU bound repair](agent-reports/issue114-gpu-index-bounds-v1.md),
and [owner pipeline direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md).

## Architecture

```text
Ordinary C++ host + explicit closed mathematical regions
  -> Clang/Sema and frozen source/header/toolchain closure
  -> immutable Values, all-MAY-alias Storage and per-operation numerics
  -> backend-independent semantic Program and authenticated source evidence
Current hybrid: exact original MLIR witness; emitted C++ orchestration
Proposed MLIR pipeline: separate verified executable region; witness unchanged
Compiler pipeline selection is distinct from hardware/candidate selection.
Private plans -> replay proofs; optional forwarding retains guards/alias invalidation.
Existing 2–8 TU program path remains separate from source-time tile requests.
Original host -> sealed ABI thunk + intrinsically isolated helper LLVM
Built-in GEMM -> Linalg/One-Shot -> CPU schedules or GPU outlining
Explicit old/peeled source tiles -> pinned PIC kit + local DSO/no-clobber bundle
Source/entry/request/profile + actual artifacts -> typed final publication
Strict full/tail tiles retain increasing scalar K and separate f32 mul/add.
LLVM targets retain x64 ISA/AArch64 and bounded NVVM/ROCDL realizations.
Opt-in strict lhs pair -> qualified CPU / NVVM / ROCDL routes
Private static SPIR-V -> checked shader bytes; no source/runtime candidate
Guarded execution -> ordered publication, owning observations, sticky failure
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
Native/provider/hybrid and separate legacy/platform lanes remain intact.
```

## Material change and evidence

The GPU issuer now rejects recipe-external explicit block-index bounds (#114);
closed-region diagnostics preserve Clang physical source locations and related
notes through admission and frozen emission (#118). Both repairs had independent
review and 26/26 successful hosted checks; normal merges preserved their tested
source trees. These are legality/diagnostic repairs, not new arithmetic or target
authority. Earlier [install-layout](agent-reports/issue121-integration-v1.md)
and [strict NVIDIA instruction](agent-reports/issue116-integration-v1.md) repairs
remain qualified.

The owner permits separately verified whole-region MLIR execution while keeping
the original witness immutable. B1 and forwarding are implemented in review
[PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140) and dependent #141,
not yet canonical here. #136's missing hosted scope was independently replayed
at its exact head; the original stuck run remains unresolved, not passed.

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
Canonical execution is still native/hybrid. The MLIR-native review branches
are not yet integrated/qualified against this checkpoint; alternative compiler
integrations remain proposed. Changing a witness authority marker enables none.

## Exactly one next boundary

**Reconcile, qualify and integrate the bounded MLIR-native B1 route in
[PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140).**
It implements the [approved experiment](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md#minimal-experiment-and-falsifiers):
real MLIR control/value flow and both executed structured GEMMs, preserving
source/effect/failure and artifact contracts. Requalify the combined source,
retain controlled latency evidence, and keep native/hybrid defaults unchanged.
The forwarding PR is dependent work, not a second canonical boundary or a
speedup claim.
