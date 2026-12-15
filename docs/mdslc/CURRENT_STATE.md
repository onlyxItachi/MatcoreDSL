# MDSLC current state

Latest canonical engineering checkpoint: [#163](https://github.com/onlyxItachi/MatcoreDSL/pull/163),
normal merge `e9bce0e674f31d1704d610c73fca6aa253451475`.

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
- Only exp uses explicit host_libm_f32; it is not a general numerical relaxation.
- [Issued libraries](REGION_SHARED_SDK_V1.md) link with matching ordinary C++ callers.
- Private last-use reuse is opt-in.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

Opt-in last-use reuse consumes eligible, uniquely owned private tensor destinations. [MSE](../performance/cpu/last-use-mse-20261212.md) improved on the small case; the large comparison was inconclusive.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Close scalar, comparison and reindexing gaps in the same graph so reduction results and equal-shape alternatives compose without host workarounds.
