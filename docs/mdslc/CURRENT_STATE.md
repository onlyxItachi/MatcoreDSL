# MDSLC current state

Latest canonical engineering checkpoint: [#185](https://github.com/onlyxItachi/MatcoreDSL/pull/185),
normal merge `a2b58f4e965c9c42fea4b22839c0ff4d5acdbb5d`.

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
  separate opt-in. Private temporary retirement is independent of these policies.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

A [bounded scalar recurrence](ITERATE_SCALAR_V1.md) now has authenticated source, explicit loop-carried state and an executable strict path. A zero count preserves the seed; the compiler does not call a host callback.

## Unsupported or unproven

General math: experimental Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, arbitrary callbacks or nested loops, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Establish when an immutable input can borrow external storage safely, without assuming distinct descriptors are disjoint or changing late-read behavior.
