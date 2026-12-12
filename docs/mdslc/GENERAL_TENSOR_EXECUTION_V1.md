# Index-driven region math (experimental, Linux x86-64)

Use the exact LLVM/Clang/MLIR 21.1.8 scalar installation, experimental regions
enabled. Example (also a standalone oracle with a main):

```
mdslc-region compiler/tests/typed_math/general_bound.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict -o new-program
./new-program
```

The frontend admits explicit, contiguous row-major host `tensor_view<float,R>`
reads with R=1..8 compile-time axes and dynamically checked extents. R=0
storage snapshots are distinct from ordinary f32 SSA. R=2 retains the matrix
value. This is neither a strided-view API nor runtime-dynamic rank.

- Add, subtract, multiply, divide: same-shape tensors or a right-hand f32
  scalar. Square root preserves the input shape. No implicit rank promotion.
- `broadcast<I>(x,like,...)` matches x's complete shape to contiguous axes
  starting at I in a strictly higher rank and replicates over other axes.
  The pattern never reads like's elements. Its source value must exist.
- `sum_axis<I>` removes exactly one axis from rank >=2. Full sum folds
  flattened row-major order into f32 SSA. Start at +0.
- `contract<I,J>` removes matching axes I and J, concatenates remaining
  left axes then remaining right axes, and folds products in increasing
  contracted index from +0. Output rank 1..8; use dot for vector-vector.
  One axis, no implicit batch or transpose. No contraction of multiply/add
  into FMA or reassociation. All these operations require strict_f32.

The verified Program owns operand types, axes, shape obligations and ordered
effects. The original MLIR witness remains immutable. In the executable
derivation, the new general kit has **one** strong arithmetic slot beyond
the existing scalar/GEMV/GEMM closure. A private signature encodes operation,
ranks and axes, not extents, schedules or execution authority. Source frontiers
point to distinct checked applications of authenticated bodies. Equal recipes
share code, never values. Each checked invocation binds site and signature.

The session checks shapes, result footprint (including disappearing zero axes),
FP state and private destination before invocation. No noalias from descriptor
identity. This path starts directly at memory-DPS Linalg generic with affine
maps and explicit reduction iterators; upstream loop, SCF, Arith/Math, MemRef
and LLVM conversions lower the actual transported bodies. It does not run
One-Shot Bufferize or a Transform script. Contiguous descriptors are expanded
at the private boundary. No imported IR, dynamic callback or host math fallback.
Conservative materialization remains; no performance claim or general fusion.

[Admission review](agent-reports/general-tensor-admission-v1.md) ·
[Runtime review](agent-reports/general-tensor-runtime-v1.md).
CTest: `general_(unavailable|strong_slot)|native_general_proposal|typed_math_general`.
Independent programs exercise ranks 4, 5 and 8, not all signatures. Tests
check source and installed paths, sealed recipe substitutions, executable
edges, numerical oracles, aliases and failure prefixes. No new accelerator,
hybrid, scalar-schedule variants or public stability guarantees.
