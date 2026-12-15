# MDSLC current state

Latest canonical engineering checkpoint: [#161](https://github.com/onlyxItachi/MatcoreDSL/pull/161),
normal merge `c3b55a3185b8d39c2856aa148e280e4f5f539a90`.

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
- [Issued libraries](REGION_SHARED_SDK_V1.md) link with matching ordinary C++ callers.
- Pair fusion, CPU schedules, provider and GPU candidates keep separate gates.

## Material change

[Separately issued libraries](REGION_SHARED_SDK_V1.md) link into ordinary C++ hosts, including a [pinned ATen rank-four MSE consumer](../../compiler/examples/aten_mse/README.md).

## Unsupported or unproven

General math: experimental straight-line Linux x86-64, coherent 21.1.8,
scalar installation, generated-strict, one producer TU per region. No dynamic
rank, general strides, cross-DSO optimization, new accelerated target,
API/ABI freeze, release, general speedup or BLAS-parity claim.

## Exactly one next boundary

Add ordered maximum and explicitly permitted exponential to express numerically shifted softmax in packed attention.
