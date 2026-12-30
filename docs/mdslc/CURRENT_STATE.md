# MDSLC current state

Latest canonical engineering checkpoint: [#213](https://github.com/onlyxItachi/MatcoreDSL/pull/213),
normal merge `5640ba52afcd8f0dd4c4830268e17d5b149d49dc`.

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

Linux CI now [verifies LLVM provisioning and separates download costs](agent-reports/llvm-provisioning.md). Two Release jobs test a different mirror order. The first event measured 46 s vs 45 s median setup, not a demonstrated win. No compiler, numerical or timeout change.

## Unsupported or unproven

General math: experimental Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, arbitrary callbacks or nested loops, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Qualify the opt-in projected fold bridge against the installed compiler. Its purpose is to avoid intermediate storage between dependent reductions while preserving checked failures, strict order and publication.
