# MDSLC current state

Latest canonical engineering checkpoint: `08be6ad3e71650fd0dd54e930d24ccb1025b53a4`,
normal merge of [PR #133](https://github.com/onlyxItachi/MatcoreDSL/pull/133).
See the [SASS-gate integration record](agent-reports/issue116-integration-v1.md)
and preceding [vector admission](agent-reports/vector-element-count-integration-v1.md).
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

[#116](https://github.com/onlyxItachi/MatcoreDSL/issues/116) is fixed: the strict
single-GEMM sm89 object test reads instruction opcode/modifier fields, including
immediate-FMA spellings missed by the previous scan. Six CPU-only test methods,
retained genuine disassembly and independent adversarial checks support this
bounded gate repair. All 26 exact-head hosted jobs passed; ten applicable Linux
suites ran the new test. This is not a complete SASS decoder or new GPU execution.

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

**[Issue #121: effective install-layout qualification](https://github.com/onlyxItachi/MatcoreDSL/issues/121).**
Make relocated consumers and the C17 probe follow the actual configured GNU
install directories, retaining source/build identity and private scratch safety.
Qualify default and nested layouts on Linux and Windows without changing public
ABI, defaults, execution semantics or artifact-publication policy.
