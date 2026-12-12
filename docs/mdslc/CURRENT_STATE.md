# MDSLC current state

Latest canonical engineering checkpoint: [#155](https://github.com/onlyxItachi/MatcoreDSL/pull/155),
normal merge `9e240112af2f687a44b65631141757c9875fea93`.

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
- Selected rank-two and rank-three maps and full sums preserve dynamic shape.
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

Matrix + scalar, pointwise matrix multiply and ordered full sum now execute
inside [strict matrix expressions](agent-reports/matrix-expression-realization-20261207.md).
Matrix values keep both axes and do not alias later writes.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Fill the remaining rank-one through rank-three map signatures to let the
same arithmetic compose across these ranks. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
