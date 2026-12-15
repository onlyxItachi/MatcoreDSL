# MDSLC current state

Latest canonical engineering checkpoint: [#158](https://github.com/onlyxItachi/MatcoreDSL/pull/158),
normal merge `7f1a402b4298b6b03cfdabcce6b215e214a4adb1`.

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

A typed rank-two resource now enters the existing matrix implementation. The [projection example](../../compiler/examples/experimental/typed_projection.mdsl) combines rank-zero snapshots, vectors, matrices and rank-three data.

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Replace rank-specific growth with a checked, source-issued dense operation slot so ranks four and above need no handwritten kernel kits.
