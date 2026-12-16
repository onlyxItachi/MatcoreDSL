# Strict map/sum: MLIR issuer review

Scope: the opt-in adjacent strict tensor binary map and full or single-axis
sum. No scalar RHS, broadcast projection, storage take or numerical permission
change. The source plan and runtime, not the private signature, must establish
exclusive use, equal extents, both ordered checks and a fresh result.

The transported function contains a tensor map, positive-zero fill and
tensor fold. The producer init supplies shape only. The checked fold's
destination is the last argument. There is no disjointness promise between
inputs, including two reads of the same Value. The [21.1.8 Linalg verifier](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/IR/LinalgInterfaces.cpp#L1148-L1153)
requires pure tensor or pure buffer semantics for each operation.

After exact structured replay, [upstream fusion](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/Transforms/ElementwiseOpFusion.cpp#L305-L419)
must replace only the fold result. One-Shot bufferizes this isolated body.
Reject allocations, out-of-place results, changed input maps, iterators, operand
order or any destination other than the caller's checked output. The issuer
records this fused memory-DPS stage separately. Checks on the lowered loops
recover both input coordinates, increasing reduction order and accumulator
address; translated LLVM must keep the two separate f32 operations.

Component review on base `db38e41`: inspected the source and pinned APIs;
`git diff --check` passed. No build, runtime test or timing in this isolated
worktree: it intentionally lacks the companion runtime signatures and
driver integration. Integrated verification must cover non-last axes, repeated
inputs, zero domains, strict rounding, failure prefixes and artifact ownership.
No execution or performance qualification follows from this note.
