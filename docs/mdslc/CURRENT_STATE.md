# MDSLC current state

Latest canonical engineering checkpoint: [#167](https://github.com/onlyxItachi/MatcoreDSL/pull/167),
normal merge `0f38ab1a64b2c6a08d892a45e6af67fccb8044ae`.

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

An [independent filter bank](../../compiler/examples/filter_bank/README.md) now runs through three separately issued libraries with ordinary C++ callers. [Replay and evidence](agent-reports/general-math-candidate-replay.md).

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Qualify projection plus last-use reuse together on packed aggregation. Projection extends an operand lifetime and displaces some storage takes; verify the combined plan and compare it with each separate policy.
