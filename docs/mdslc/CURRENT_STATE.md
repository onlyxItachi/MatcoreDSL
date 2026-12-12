# MDSLC current state

Latest canonical engineering checkpoint: [#154](https://github.com/onlyxItachi/MatcoreDSL/pull/154),
normal merge `ac77f31c40ed3506bd9c9892c117d0f85c4ab376`.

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
- GEMV, DOT, scalar f32 SSA, vector add/multiply and ordered full sum compose.
- Rank-three addition and sum preserve dynamic shape through execution.
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

[Rank-three](RANKED_TENSOR_MATH_V1.md) same-shape addition and ordered full
sum now execute with distinct dynamic axes and checked dense storage.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Connect the same operations to matrix expressions so contractions can feed
maps and reductions directly. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
