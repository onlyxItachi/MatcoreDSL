# MDSLC current state

Latest canonical engineering checkpoint: [#157](https://github.com/onlyxItachi/MatcoreDSL/pull/157),
normal merge `61fbb1996622a0fe8f86c1485afcb14ad989df64`.

## Architecture

- Clang/Sema authenticates the closed C++ region, declarations and source closure.
- The backend-independent Program owns immutable typed values, possible aliasing,
  shape and numerical obligations, ordered failures, publication and observation.
- The original MLIR witness stays immutable. It never authorizes imports.
- Hybrid remains the default. Hardware choice and compiler pipeline are distinct.
- Opt-in MLIR-native lowers checked control flow and structured math to LLVM;
  the runtime owns guarded resources, FP scopes, issuance and completion.
- GEMM, GEMV and DOT compose with f32 scalar SSA and checked rank-zero reads.
- Rank 1–3 add/multiply and ordered full sum preserve each logical axis.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

A checked [rank-zero read](agent-reports/scalar-snapshot-semantics-20261212.md) now produces immutable f32 SSA. A later read can see a publication; the old scalar does not change.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Connect rank-two typed views to the existing matrix path so a single typed source surface can span rank zero through three.
