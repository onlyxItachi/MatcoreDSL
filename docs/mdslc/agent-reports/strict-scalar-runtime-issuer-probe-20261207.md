# Strict scalar runtime and issuer: implementation probe, 2026-12-07

Base `d792cdd`, closed Program contract `034e1b8`. Runtime and issuer
`a1f8d5e`, focused unit sources `39ccfa6`, source kit `9b3fb2f`.
Author evidence, not an independent execution qualification.

The candidate's checked DOT/add/mul methods return session status separately
from the f32 out-slot; after guards, private invocation and FP restoration,
success commits the f32 without allocating an immutable value. Rank-zero
external publication is a separately checked effect. The new source-only
archive adds the DOT descriptor wrapper and plain add/mul slots to the three
matrix/vector wrappers; the previous GEMV kit does not import those new slots.
The source owner checks the six strong imports, ten object and final DSO
definitions, and binds all six leaf stages to its distinct scalar manifest.

## Fixed-upstream probe

Two stdin probes ran at low priority, single-threaded, with the local pinned
21.1.8 `mlir-opt` / `mlir-translate`. No C++ was compiled.

1. The canonical tensor body contains a rank-zero `bufferization.alloc_tensor`,
   positive-zero `linalg.fill`, named `linalg.dot` over two dynamic vectors,
   and a final `tensor.extract` returning **f32**. Standard One-Shot with
   function boundary bufferization and identity layout returned two
   `memref<?xf32>` inputs, one `memref.alloc`, fill, dot, rank-zero load
   and scalar return. The stock allocator alone would therefore not meet
   the heap-free contract.
2. For the explicitly supplied bufferized probe, replacing that single
   allocation with the issuer callback's fixed `memref.alloca` (f32, aligned
   4), then applying the issuer's linalg-to-loops / affine / SCF / LLVM
   pipeline, produced a function returning float from two expanded rank-one
   descriptors (10 fields), and a C wrapper returning float from two pointers.
   The core used one f32 stack object and one fixed i64 descriptor-index
   scratch, one f32 multiply and one f32 add. The only call was wrapper to
   core. This does not exercise the actual in-process C++ allocation hook.

The implementation refuses another buffer allocation or copy, verifies the
canonical source/operand flow and resulting stack DAG, and checks the
translated LLVM ABI, operations and bounded stack objects. The scalar
add/mul stems have no tensor boundary: their buffer-stage artifacts are
explicitly labeled `identity_scalar_ssa`, not a claimed bufferization pass.
Runtime tests with strong symbol doubles cannot establish that generated code
ran. This probe supplies no actual source execution, sanitizer, timing, hosted
or cross-target receipt.
