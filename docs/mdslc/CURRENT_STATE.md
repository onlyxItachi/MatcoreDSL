# MDSLC current state

Latest canonical engineering checkpoint: `457148fbc7813fa3f89f9add203e96c4cbca3f27`,
normal merge of [PR #135](https://github.com/onlyxItachi/MatcoreDSL/pull/135),
live-verified on 2026-12-03. This documentation reconciliation does not merge
new execution behavior. See the [owner pipeline direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md)
and [P7 checkpoint](agent-reports/source-pattern-p7-integration-v1.md).
The latest source feature remains [PR #105](https://github.com/onlyxItachi/MatcoreDSL/pull/105);
P5's executed producer/SDK remains frozen at `1ad7fe56b5fcb10efe37e523206228e9ef303f6a`.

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

Since the PR #132 checkpoint, [#133](https://github.com/onlyxItachi/MatcoreDSL/pull/133)
hardened strict NVIDIA instruction checking and #135 repaired installed layout
handling. The owner now explicitly permits a separately verified whole-region
MLIR execution pipeline; the original witness stays immutable. Performance is
the objective, not a reward postponed until every future correctness topic ends.
This is a direction update, not evidence that the new pipeline runs.

At reconciliation, #136's documentation retry is still queued; #137 GPU-bound
admission and #138 Clang diagnostics remain open despite their green exact-head
checks. Preserve their integration gates and evidence; do not assume them merged
or use their old next-task pointers to overrule the new architectural direction.

The preceding [P7 result](../performance/cpu/source-pattern-p7-2026-12-03.md)
qualified 65.4–66.6% lower whole-call latency for peeled versus old 5x3 on one
strict 33/35/37 workload/host. It is not isolated peeling causality or a general
ranking. Its measured SDK remains `344c254e98ab4b36744c262320c68857b2d5041f`.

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
Selectable whole-region MLIR execution and alternative compiler integrations
are proposed, not implemented; changing an authority marker cannot enable them.

## Exactly one next boundary

**The [bounded selectable two-GEMM MLIR-native execution experiment](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md#minimal-experiment-and-falsifiers).**
It tests the observed orchestration/structured-payload gap with the same source,
numerics, effects and target recipe. MLIR must own real control/value flow and
both executed mathematical bodies, not wrap the old helper. Include a controlled
whole-call comparison; no performance win, default switch or broader target
authority is presumed. Pending repair integration remains separately gated.
