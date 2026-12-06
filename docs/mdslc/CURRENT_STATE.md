# MDSLC current state

Latest canonical engineering checkpoint: `b00caf568d1753368729cbc519b77dac17d50399`,
normal merge of [PR #148](https://github.com/onlyxItachi/MatcoreDSL/pull/148).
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
  -> separately forced strict AVX2 outline with original CPU/OS guards
  -> eligible private lhs-chain pair -> upstream row-panel tile/fuse
  -> One-Shot -> both strict M/K/N contractions -> LLVM -> owning math DSO.
Thin checked ABI shell: baseline by default; optimized private helpers opt-in.
Both source GEMM sites retain their own guards, FP scopes and failure frontiers.
Opt-in MLIR forwarding reuses a published Value without dropping read guards.
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Legacy per-call/2–8 TU paths and their contracts remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

Both actual pair contractions now reuse upstream postbuffer generalization and
interchange while preserving strict reductions and source frontiers.
[Four-way timing](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md)
qualified 38.1–40.0% lower hybrid and 39.0–42.0% lower native whole-region latency
versus unfused scalar math at 33/35/37/31 on one host. Small cell inconclusive;
no native-over-hybrid, isolated M/K/N benefit, BLAS parity or default-policy claim.
The separate old/new pair timing was inconclusive; previous negative results remain.

Local producer passed 370/370; all 26 exact-head hosted checks succeeded.
Both direct native sanitizer scopes passed 11/11, broad scopes 237/237; scalar
Release 374/374, required OpenBLAS 373/373. No selected #148 CTest skips.
[Integration ledger](agent-reports/mlir-native-math-integration-20261206.md)
preserves exact heads, composed trees and qualified checks. No default change.

## Unsupported or unproven

Native v1 is single-TU Linux x64, exactly two straight-line strict-f32 GEMMs,
coherent 21.1.8 and a scalar-stock installation. Defaults remain hybrid, `--optimization none`,
scalar math and baseline shims. No source helpers/shape control, program mode,
general DAG fusion, imported IR or automatic fallback
in this route. Pair optimization cannot remove an observable intermediate.
Native AVX2 cannot combine with tile, pair, forwarding or optimized-shim requests.
No new GPU, residency, rank-N/view, zero-copy or ABI claim.
Issue #15 remains partial; #20 remains a design proposal.

## Exactly one next boundary

**Executable typed mathematical expansion of the existing region pipeline.**
The [new owner direction](MATHEMATICAL_EXPANSION_DIRECTION_V1.md) authorizes
removing fixed two-GEMM/rank-two assumptions through real typed, source-bound
execution, starting with small composable slices. It follows the proven execution
foundation; further column-peeling research is independent, not a prerequisite.
