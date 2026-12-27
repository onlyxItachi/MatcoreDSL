# MDSLC current state

Latest canonical engineering checkpoint: [#170](https://github.com/onlyxItachi/MatcoreDSL/pull/170),
normal merge `9a90fb2311ff386bae700d4ff7030507c6dbdc59`.

## Architecture

- Clang/Sema authenticates the closed C++ region, declarations and source closure.
- The backend-independent Program owns immutable typed values, possible aliasing,
  shape and numerical obligations, ordered failures, publication and observation.
- The original MLIR witness stays immutable. It never authorizes imports.
- Hybrid remains the default. Hardware choice and compiler pipeline are distinct.
- Opt-in MLIR-native lowers checked control flow and structured math to LLVM;
  the compiler issues the artifacts. Runtime guards resources, FP and completion.
- GEMM, GEMV and DOT compose with f32 scalar SSA and checked rank-zero reads.
- [Dense math](GENERAL_TENSOR_EXECUTION_V1.md) supports ranks 1–8, dynamic extents,
  explicit broadcast, single-axis contraction, ordered reductions and maps.
- Only exp uses explicit host_libm_f32; it is not a general numerical relaxation.
- Selection is eager. Reshape and axis exchange are dense, not zero-copy views.
- [Issued libraries](REGION_SHARED_SDK_V1.md) link with matching ordinary C++ callers.
- Private last-use reuse and broadcast projection are alternative opt-ins.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

The [application guide](WRITING_REGIONS.md), repository skill and
[row distance consumer](../../compiler/examples/row_distance/README.md)
now show separate compilation. Diagnostics identify malformed shapes and flags.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Qualify projection and last-use reuse together on packed aggregation. Extending
a broadcast operand’s lifetime can invalidate a storage take.
