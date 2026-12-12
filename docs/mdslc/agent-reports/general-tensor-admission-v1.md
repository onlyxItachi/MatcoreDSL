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

The integration owner ran the initial Release trio
(`ir.closed_region_program`, `mlir.closed_region_semantics`,
`frontend.experimental_region_admission`): three passed. This first run
predates the final witness mutation cases; final revalidation belongs to
integration. This agent made no separate build, execution, performance,
hosted CI or platform-support claim.
