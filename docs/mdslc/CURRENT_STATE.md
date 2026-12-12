# MDSLC current state

Latest canonical engineering checkpoint: [#156](https://github.com/onlyxItachi/MatcoreDSL/pull/156),
normal merge `1a52c35141bd1ce96011d262b6a3d143e30f43ae`.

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
- Strict GEMV, DOT, by-value scalar f32, dense rank 1–3 add/multiply and
  ordered full sum compose with existing matrix values.
- Existing two-GEMM schedules, forwarding, AVX2, bounded pair fusion and shims
  retain their specific gates. Other CPU, provider and GPU routes are separate.

## Material change

All rank-one to rank-three dense [add/multiply signatures](agent-reports/dense-map-leaves-20261212.md)
now execute for equal shapes or a scalar RHS, preserving each logical axis.

## Unsupported or unproven

New math: experimental single-TU, straight-line, Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, baseline shims, optimization none.
No general strided views, automatic fusion, imported execution or new target,
ABI, speed or BLAS-parity claim. [Prior timings and limitations](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) stand.

## Exactly one next boundary

Allow a checked scalar snapshot to feed later expressions without confusing
by-value arguments with reads of externally mutable rank-zero storage. See [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
