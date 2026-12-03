# MDSLC current state

Latest canonical engineering checkpoint: `be27ee044c3e1cfa8114a422bffd04cde19d9e70`,
normal merge of [PR #132](https://github.com/onlyxItachi/MatcoreDSL/pull/132).
See the [vector-admission integration record](agent-reports/vector-element-count-integration-v1.md)
and preceding [P7 checkpoint](agent-reports/source-pattern-p7-integration-v1.md).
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

[#120](https://github.com/onlyxItachi/MatcoreDSL/issues/120) is fixed: the optional
whole-static vector inspection recipe bounds the transient M*N*K count before
upstream Transform, which also bounds all three rank-two vector counts.
This is signed-count admission,
not a mathematical shape limit, hardware vector width or execution change.
Independent review and all 26 exact-head hosted jobs passed; new Debug and
ASan+UBSan gates actually ran. Local scratch refusals and hosted skips remain
explicit in the detailed record rather than being relabelled passes.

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

## Exactly one next boundary

**[Issue #116: strict sm89 object-checker immediate-FMA coverage](https://github.com/onlyxItachi/MatcoreDSL/issues/116).**
The single-GEMM test gate misses documented FFMA32I/HFMA2_32I instructions.
Check actual opcode/modifier fields with hardware-independent falsifiers and
retained artifact compatibility. This repairs qualification evidence, not a
known wrong generated result; no kernel, runtime or numerical policy changes.
