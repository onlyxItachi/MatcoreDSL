# Rank-parametric dense source, Program and paired witness

Base: `9dfd29d2bfbf3e7f6b81f174746c072fdbabb824`. This slice is source
admission, semantic verification and inspection, not execution qualification.

* The compiler-owned C++20 declarations use a deduced dense value type and
  static rank 1–8. Dynamic dimensions remain explicit. Rank two keeps the
  existing `Value`, both external matrix spellings remain valid, and rank-zero
  storage still produces f32 SSA only through its dedicated read.
* Admission authenticates the primary function template and resolved implicit
  specialization, annotation, physical ownership, and redeclaration chains.
  Only the required axes are explicit template arguments; the axis values
  come from Sema. Explicit instantiations, specializations, replacement
  overloads and unsupported source types do not establish authority.
* Strict tensor operations include same-shape or scalar-RHS add/mul/sub/div,
  sqrt, full sum, one-axis sum (rank at least two), an explicit contiguous
  projection onto a higher-rank shape, and one-pair contraction retaining
  lhs then rhs free axes. No singleton expansion, vector-vector scalar
  contraction via `contract`, dynamic rank, or implicit reshape.
* The Program and private witness share shape inference. Unknown axis matches
  remain ordered runtime obligations; dropping a zero reduction axis can
  produce a nonempty or overflowing output. The witness keeps its immutable
  inspection marker, order tokens, checked failures and exact pairing.

The integration owner's initial and final Release runs of
(`ir.closed_region_program`, `mlir.closed_region_semantics`,
`frontend.experimental_region_admission`) each passed all three tests. The
second run included the final witness mutations.

## Native review and independent boundary fixture

Review of the integration worktree found a missing matrix-only `extent`
shim and a count-only check on the association of tensor kernels to ordered
source sites. The integration owner moved the shim and compared each literal
frontier during extraction. A separate indexing model agreed with the
free-axis formulas for 476 contractions, 35 one-axis reductions and 112
broadcasts. This is not execution of those signatures.

[`general_bound.mdsl`](../../../compiler/tests/typed_math/general_bound.mdsl)
uses the same rank-eight subtraction signature at sites 4 and 7 with reversed
operands. Both overwrite X; the contraction at site 10 uses the first
immutable result. A flat independent row-by-matrix oracle checks the two
snapshots, output, order-sensitive dot, zero reduction and failure prefixes
including a mismatch with zero output volume. The fixture is a standalone
translation unit for `--region pipeline --pipeline mlir-native --candidate
generated-strict`. Compilation and execution remain with integration. This
agent ran no build and makes no performance, hosted CI or target claim.
