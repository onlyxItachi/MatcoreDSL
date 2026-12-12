# MDSLC current state

Latest canonical engineering checkpoint: [#153](https://github.com/onlyxItachi/MatcoreDSL/pull/153),
normal merge `aff5889964d5aef6f74814a8bb92dfd6c9368a6d`.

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
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

Strict [vector expressions](VECTOR_MAP_REDUCTION_EXECUTION_V1.md) now execute
through authenticated source, including repeated operands, publication and
late reads. The sanitizer gate recognizes only the qualified packed store report.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Carry the same map and reduction laws into higher-rank tensors to preserve
non-matrix axes during composition. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
