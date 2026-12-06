# MDSLC current state

Latest canonical engineering checkpoint: `236b1ed757b59a3da281599161f87753747ed42f`,
normal merge of [PR #147](https://github.com/onlyxItachi/MatcoreDSL/pull/147).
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

The [native AVX2 route](MLIR_NATIVE_AVX2_V1.md) now connects actual source-bound
structured math to the existing strict recipe and a separately bound owning
artifact. It retains both source frontiers and has no automatic fallback.
The [comparison](../performance/cpu/mlir-native-forced-avx2-20261206.md) found
higher whole-region latency for the small cell; the larger cell failed stability.
SIMD issuance is not a qualified speedup or a reason to change defaults.

Local producer passed 369/369; all 26 exact-head hosted checks succeeded.
Both direct native sanitizer scopes passed 11/11 without skips. Final PR scalar
Release passed 373/373; required-OpenBLAS selected 372 with 353 passes and
19 explicit AVX-512 skips. Those skips are not target qualification.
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

**Finish qualifying and integrating the pair's postbuffer row-contiguous schedule.**
[PR #148](https://github.com/onlyxItachi/MatcoreDSL/pull/148) reuses upstream
generalization/interchange on both actual contractions. It tests the observed
strided scalar pair bottleneck without changing reduction order, source effects
or GPU recipes. Its combined head passed 370/370 local tests; hosted gates remain
pending. [Timing](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md)
qualified a larger-cell fused/unfused win, not an isolated M/K/N improvement;
the separate old/new pair measurement was inconclusive. Neither changes defaults.
