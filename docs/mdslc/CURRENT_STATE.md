# MDSLC current state

Latest canonical engineering checkpoint: `14707859ed98a14cfb0393daeae0d1f7bc5e8d99`,
normal merge of [PR #145](https://github.com/onlyxItachi/MatcoreDSL/pull/145).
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
  -> One-Shot/strict LLVM lowering -> source-private math DSO.
Thin checked ABI shell: baseline by default; optimized private helpers opt-in.
Both source GEMM sites retain their own guards, FP scopes and failure frontiers.
Opt-in MLIR forwarding reuses a published Value without dropping read guards.
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Legacy per-call/2–8 TU paths and their contracts remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

Explicit native `--optimization strict-fused-pair` now derives both actual
source GEMM bodies and their carried tensor SSA into the existing checked
row-panel realization. It preserves two original guard/FP/failure frontiers;
only an eligible adjacent pure lhs-chain with no other C use qualifies.
[Contract](MLIR_NATIVE_STRICT_PAIR_V1.md) and
[independent graph review](agent-reports/mlir-native-source-pair-graph-v1.md).

Local producer passed367/367; all26 exact-head hosted checks succeeded and both
direct sanitizer scopes passed9/9 without skips. The final scalar Release scope
had352 passes and19 AVX-512 skips, not371 passes.
[Integration receipt](https://github.com/onlyxItachi/MatcoreDSL/pull/145#issuecomment-7447010735).
The [controlled pair comparison](../performance/cpu/mlir-native-strict-pair-20261205.md)
found higher latency on the larger cell in both pipelines; the small cell was
inconclusive. No default or speedup claim follows. Prior source schedules,
private shims, forwarding and the bounded P7 result remain unchanged.

## Unsupported or unproven

Native v1 is single-TU Linux x64, exactly two straight-line strict-f32 GEMMs,
coherent 21.1.8 and baseline ISA. Defaults remain hybrid, `--optimization none`,
scalar math and baseline shims. No source helpers/shape control, program mode,
target-specific SIMD, general DAG fusion, imported IR or automatic fallback
in this route. Pair optimization cannot remove an observable intermediate.
No new GPU, residency, rank-N/view, zero-copy or ABI claim.
Issue #15 remains partial; #20 remains a design proposal.

## Exactly one next boundary

**Qualify the pair's already proven private-output alias facts in LLVM.**
The current runtime owns disjoint E/panel allocations, but the pair leaf does
not yet transport those facts to LLVM. [PR #146](https://github.com/onlyxItachi/MatcoreDSL/pull/146)
addresses that bounded missed optimization opportunity without adding source
assumptions. Actual store removal and controlled latency remain separate claims.
