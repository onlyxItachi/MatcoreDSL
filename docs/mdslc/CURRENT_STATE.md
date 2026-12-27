# MDSLC current state

Latest canonical engineering checkpoint: [#172](https://github.com/onlyxItachi/MatcoreDSL/pull/172),
normal merge `4d9645012a5f850bbd6b456e7bcb3df42ef01777`.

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
- Projection and last-use reuse work alone or together. Map/sum fusion is a
  separate opt-in. Neither numerical permissions nor defaults changed.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

An eligible strict binary tensor map followed immediately by its sole-use
ordered sum can skip the mapped tensor. [The issued fused body](agent-reports/mapped-sum-mlir-v1.md)
retains separate arithmetic and both checked frontiers.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Retire private tensor handles after their final successful use. A result that
cannot be fused need not keep its storage alive through region completion.
