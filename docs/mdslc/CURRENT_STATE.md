# MDSLC current state

Latest canonical engineering checkpoint: [#152](https://github.com/onlyxItachi/MatcoreDSL/pull/152),
normal merge `d579203d85c225d5d306d7b61b05449671358082`.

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
- Typed dense rank-one GEMV (normal/transpose), DOT and f32 SSA share this path.
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

By-value scalar parameters, strict add/multiply and ordered DOT now compose
with GEMV. Scalar SSA is not rank-zero storage; only explicit publication and
observation cross that boundary.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Add vector elementwise maps and ordered sum: GEMV outputs can then feed
nonlinear expressions before contraction to a scalar. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
