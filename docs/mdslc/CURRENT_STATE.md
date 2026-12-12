# MDSLC current state

Latest canonical engineering checkpoint: [#151](https://github.com/onlyxItachi/MatcoreDSL/pull/151),
normal merge `5630048a642b00575f8a31df3790f0603eeb5500`.

## Architecture

- Clang/Sema authenticates closed mathematical regions and source/toolchain closure.
- Backend-independent Program owns typed immutable values, MAY-alias resources,
  numerical permissions, checks, publication, observation and failure order.
- The original semantic witness is immutable, never execution input.
- Pipeline selection is independent of target selection. Hybrid stays the default.
- Opt-in [MLIR-native](MLIR_NATIVE_REGION_V1.md) derives actual control and
  dataflow, structured math, bufferization as needed, LLVM and an owning DSO.
- Runtime owns checked storage, FP scopes, guarded issuance and completion.
- Baseline admits one or more strict GEMMs with source-derived dependencies.
- The shared neutral verifier checks rank-one values and oriented GEMV.
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

Rank-one dense f32 reads, GEMV, publication and owning observations now run
through the source-bound pipeline. Normal and transpose are explicit.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Admit scalar SSA and DOT: vectors need to contract to a number without
confusing a by-value parameter with mutable output storage. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
