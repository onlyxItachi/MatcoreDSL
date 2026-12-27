# MDSLC current state

Latest canonical engineering checkpoint: [#171](https://github.com/onlyxItachi/MatcoreDSL/pull/171),
normal merge `1201ebdf9594540ee200d79322a74955f1935d7a`.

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
- Last-use reuse and broadcast projection are opt-in, separately or together.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

[Projection then reuse](agent-reports/composed-storage-v1.md) now skips eligible
broadcast results and reuses last-use left inputs on other maps. A projected
consumer gets fresh output; a request must realize both parts.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Fuse a sole-use map into its ordered sum. This can remove an intermediate that
cannot be eliminated just by changing its storage lifetime.
