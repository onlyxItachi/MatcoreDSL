# MDSLC current state

Latest canonical engineering checkpoint: `2e1e48f1235dea430d863b1ebf283745210bb0d2`,
normal merge of [PR #146](https://github.com/onlyxItachi/MatcoreDSL/pull/146).
It extends the [B1 route](MLIR_NATIVE_REGION_V1.md) and #143's source schedules
under the [owner direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md).

## Architecture

```text
Ordinary C++ host + explicit closed mathematical regions
  -> Clang/Sema + authenticated frozen source/header/toolchain closure
  -> backend-independent Program: immutable Values, MAY-alias Storage
  -> numerical permissions, ordered checks/publications/observations/failures
Original exact Matcore MLIR witness stays immutable and non-executable.
Compiler pipeline selection is separate from hardware/candidate selection.
Default hybrid -> compiler-emitted C++ orchestration + qualified candidates.
Opt-in mlir-native -> real func/cf control and immutable-value handle SSA
  -> actual Tensor/Linalg GEMM outline -> scalar or requested output tile/peel
  -> eligible private lhs-chain pair -> upstream row-panel tile/fuse
  -> One-Shot/strict LLVM lowering with proven private outputs -> owning math DSO.
Thin checked ABI shell: baseline by default; optimized private helpers opt-in.
Both source GEMM sites retain their own guards, FP scopes and failure frontiers.
Opt-in MLIR forwarding reuses a published Value without dropping read guards.
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Legacy per-call/2–8 TU paths and their contracts remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

The pair leaf now transports only its already proven private E/panel data
disjointness to LLVM. Input aliases and descriptor/base-pointer assumptions are
unchanged. The actual linked body removes redundant running stores, independently
reviewed in the [mechanism report](agent-reports/strict-pair-private-output-linked-mechanism-v1.md).
The [comparison](../performance/cpu/mlir-native-pair-private-outputs-20261206.md)
found no directional separation on the small cell; the larger cell failed
stability. Store removal is not a qualified latency improvement.

Local producer passed 367/367; all 26 exact-head hosted checks succeeded.
Both direct native sanitizer scopes passed 9/9 without skips. Final PR scalar
Release had 352 passes and 19 AVX-512 skips; push scalar passed 371/371.
[Integration ledger](agent-reports/mlir-native-math-integration-20261206.md)
preserves exact heads, composed trees and qualified checks. No default change.

## Unsupported or unproven

Native v1 is single-TU Linux x64, exactly two straight-line strict-f32 GEMMs,
coherent 21.1.8 and baseline ISA. Defaults remain hybrid, `--optimization none`,
scalar math and baseline shims. No source helpers/shape control, program mode,
target-specific SIMD, general DAG fusion, imported IR or automatic fallback
in this route. Pair optimization cannot remove an observable intermediate.
No new GPU, residency, rank-N/view, zero-copy or ABI claim.
Issue #15 remains partial; #20 remains a design proposal.

## Exactly one next boundary

**Qualify source-native selection of the existing strict AVX2 realization.**
[PR #147](https://github.com/onlyxItachi/MatcoreDSL/pull/147) connects the actual
source outline to the separately guarded existing recipe, without combining
pair/tile policies or changing defaults. This tests reuse of qualified HOW
machinery, not a presumption that SIMD is faster for every region.
