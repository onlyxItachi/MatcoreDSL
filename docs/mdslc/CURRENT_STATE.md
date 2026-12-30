# MDSLC current state

Latest canonical engineering checkpoint: [#187](https://github.com/onlyxItachi/MatcoreDSL/pull/187),
normal merge `53d1fa0324e11612378615879e2f0b089260b9f0`.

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
- [Scalar iterate](ITERATE_SCALAR_V1.md) carries strict FP32 state through a
  checked add/mul recurrence in one executable TU. Zero steps return the seed.
- Selection is eager. Reshape and axis exchange are dense, not zero-copy views.
- [Issued libraries](REGION_SHARED_SDK_V1.md) link with matching ordinary C++ callers.
- Projection and last-use reuse work alone or together. Map/sum fusion is a
  separate opt-in. Private temporary retirement is independent of these policies.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

[Input borrowing](GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs) and private last-use retirement can now coexist in eligible straight-line programs. They are independent proofs, not blanket permission to recycle live or externally visible storage.

## Unsupported or unproven

General math: experimental Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, arbitrary callbacks or nested loops, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Qualify an opt-in projected broadcast on the edge between two mapped reductions so an intermediate expansion need not acquire physical storage.
