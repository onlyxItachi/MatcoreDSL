# MDSLC current state

Latest canonical engineering checkpoint: [#160](https://github.com/onlyxItachi/MatcoreDSL/pull/160),
normal merge `072507d09b9bfd6ace5adf833aa720fd404bdb4a`.

## Architecture

- Clang/Sema authenticates the closed C++ region, declarations and source closure.
- The backend-independent Program owns immutable typed values, possible aliasing,
  shape and numerical obligations, ordered failures, publication and observation.
- The original MLIR witness stays immutable. It never authorizes imports.
- Hybrid remains the default. Hardware choice and compiler pipeline are distinct.
- Opt-in MLIR-native lowers checked control flow and structured math to LLVM;
  the runtime owns guarded resources, FP scopes, issuance and completion.
- GEMM, GEMV and DOT compose with f32 scalar SSA and checked rank-zero reads.
- [Dense math](GENERAL_TENSOR_EXECUTION_V1.md) supports ranks 1–8, dynamic extents,
  explicit broadcast, single-axis contraction, ordered reductions and maps.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

[Rank-parametric dense math](GENERAL_TENSOR_EXECUTION_V1.md) now uses one source-issued strict tensor slot. Dynamic axes, shapes, ordered reductions and contractions stay checked.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Issue a separately linkable region library so ordinary C++ translation units can use these computations from an installed SDK.
