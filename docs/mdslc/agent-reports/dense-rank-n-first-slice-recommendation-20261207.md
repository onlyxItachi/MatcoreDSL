# Dense rank-N: first executable slice

Design recommendation, not execution evidence. Reviewed vector integration
`c3ebeb282f29826d5096b2b08ea8b7f81cae5999` and the locally installed MLIR
21.1.8 interfaces. Qualify the current rank-one vector slice before starting.

**First slice:** dense row-major f32, static rank **3**, dynamic extents.
Admit equal-shape elementwise Add and whole-tensor strict Sum, with rank-three
read, publication, owning observation and literal-axis extent. Keep Sum's
result genuine f32 SSA. Do not infer new ranks, arbitrary broadcasts, views,
axis reductions, relaxed arithmetic, targets, scheduling or defaults.

**One mechanism, bounded qualification.** Parameterize the existing compiler
recipe by source-verified rank and arithmetic: build the ranked tensor type,
identity indexing maps, iterator list and caller-owned DPS destination from
that rank; reuse the actual scalar Add body and the existing fixed-stack
reduction. Admit only the qualified (rank, operation) combinations. The
neutral Program, exact witness, source-bound symbol/type, moved payload and
issuer replay must agree. Replace rank-one-only `vector_lengths_equal` and
`increasing_axis0` witness claims *for the new rank*; do not rewrite old
witness identities. No per-rank compiler, op interpreter or external callback.

**Why preserve rank in the first physical lowering?** One-Shot already
supports identity-layout ranked memrefs. On the pinned LP64 ABI an M3 is
two pointers, offset, three sizes and three strides (72 bytes, 9 expanded
arguments), versus M1's 40 bytes and 5. This is descriptor metadata, not a
second payload copy. Use a fixed-rank descriptor generated from the qualified
rank, checked sizes/row-major strides, and a new private ABI identity; do not
reinterpret an M3 as M1. Nor should descriptor kind be inferred from rank:
today the frontend and native shell treat rank two as legacy `Storage`.

**Discriminating acceptance tests:**

- `[2,3,4]` vs `[4,3,2]` has 24 elements on both sides but Add must fail
  at its own frontier, before output allocation/issuance. The same applies to
  unequal empty shapes `[2,0,4]` vs `[4,0,2]`. Previously successful
  publications/observations remain visible; no later effect may run.
- `[0,INT64_MAX,2]` has zero elements; do not construct overflowing suffix
  strides or enter a leaf. `[0,UINT64_MAX,2]` still fails the per-axis bound.
  A valid empty map still needs a rank-three owned shape. The current
  `allocateRanked` needs a handle and a shape-suffix allocation even when
  empty; also inject failure at the element allocation when nonempty.
  Check owning observation after changing caller extents/data, late read
  after an overlapping publication, and same immutable input used twice.
- For f32 shape `[1,2,2]`, `[2^24,1,1,-2^24]` gives **0** in a single
  row-major left fold, **1** with row-local partial sums. For
  `[2^24,-2^24,1,1]`, row-major gives **2**, column-major **1**. Start at
  +0, retain caller FP controls and restore before issuing; check the actual
  unit-step lexicographic loops, operand order and single recurrence, not
  merely a reduction iterator attribute. Empty Sum yields positive zero.

**Later physical flattening:** consider it only for a measured need. MLIR
21.1.8's `linalg::collapseOpIterationDims` (`Transforms.h`) requires compatible
contiguous indexing-map dimensions; `memref.collapse_shape` documents that
collapsing noncontiguous dimensions is undefined. For the authenticated dense
case, prove every axis, row-major address/order equivalence, representable
counts and unchanged output destination before recording the transformation.
Keep the logical rank and original extents in values/effects. Calling the old
M1 leaf just because element counts match proves neither source binding nor
legality; a reshape that introduces a copy loses the proposed benefit.

**Existing kit debt:** rank-one vector recipes occupy five slots; their
link-closed bundle already pins eleven imports, twenty core/wrapper functions
and eighty-one stage entries, irrespective of which recipes the source uses.
Two additional wrapped recipes would add two imports, four functions and
fourteen stage entries under the same scheme. These are projected costs, not
executions. Avoid stamping all five recipes and a new issuer per rank. If
further expansion makes companion costs material, separately design and
qualify source-derived subset binding while retaining exact strong imports,
pinned archives, local DSO ownership and source-to-actual-body verification.

Source anchors: [shape/ownership](../../../compiler/lib/runtime/closed_host_v1.cpp),
[existing rank-three storage falsifiers](../../../compiler/tests/closed_host/ranked_gemv_adapter_test.cpp),
[semantic shape law](../../../compiler/lib/ir/ClosedRegionProgram.cpp),
[witness](../../../compiler/lib/mlir/MatcoreClosedRegion.cpp),
[issuer](../../../compiler/lib/mlir/MatcoreCpuScalarCandidate.cpp) and
[kit binding](../../../compiler/tools/mdslc-region/SourcePattern.cpp).
No implementation, build, runtime test or performance measurement was made
for this recommendation.
