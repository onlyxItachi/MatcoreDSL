# Typed GEMV: semantic seam and independent review — 2026-12-07

**Status: implemented in campaign branches; not an executable qualification receipt.**
Base: `b00caf568d1753368729cbc519b77dac17d50399`. Commit IDs below are the
original topic commits, not canonical merges or CI results.

## Delivered

- `a2778a0`, `7456641`: explicit experimental rank-one dense f32 view/value
  overloads, matrix-first GEMV N/T and a distinct checked GEMV witness.
  [Admission](../../../compiler/lib/frontend/ClosedRegionAdmission.cpp) checks
  Clang's resolved declaration and the canonical trusted template primary,
  element, rank and implicit instantiation. An annotation, layout-compatible
  specialization, matching name, or copied header is not source authority.
  Existing matrix `Storage` and `Value` remain their original records. No
  arbitrary template, generic view ABI, source rank-zero storage or scalar
  arithmetic is qualified by these declarations.
- `4f9dcb9`: the existing [Program verifier](../../../compiler/lib/ir/ClosedRegionProgram.cpp)
  and shared type/shape predicates moved into a C++20 target with no LLVM/MLIR
  link dependency. The witness consumes the same predicates. Extents are
  ordered by logical axis; a dynamic extent is not zero. Scalar f32 and a
  rank-zero tensor are distinct semantic types. Independent review found the
  legacy `ValueRows` query could validate for a vector and print like valid
  axis zero. `64827d9` rejects both legacy matrix queries on rank one and
  adds the mutated-Program regression; explicit vector axis zero remains legal.
- `f011136`: native control uses the authenticated frontier ledger without
  emitting a hybrid implementation. Hybrid refuses rank-one resources/GEMV;
  the existing forwarding/pair optimizers refuse unsupported mixed regions.

## Independent source review

Runtime `2a5636660fca3d0e71065e8c7c0875baec98523f`: checked ranked extents
inspect every dimension even if another is zero. GEMV guards logical ranks,
contraction, strict candidate and availability before empty shortcuts. The
result remains private through FP restoration. Publication validates before
copying; observations own data and shape. Public `Shape` and Linux LP64
`uint64_t` need not be the same C++ type: copy extents into private storage;
do not cast an extent-array pointer. Unchanged handle size is not evidence of
cross-version backing-storage interchange.

Issuer `f448213abd4034da5ecbaae14c637d2e664c3bfe`: both orientations use the
single canonical topology owner, positive-zero fill, separate mul/add and a
destination-passing body. The checked One-Shot result must be allocation-free
and return the exact destination before its redundant return is removed.
Expanded rank-(2,1,1) memrefs give 17 fields and a three-pointer C wrapper.
The pinned MLIR headers expose the called APIs. Counting LLVM multiply/add
instructions alone does not establish increasing K or correct wrapper argument
order: compare actual linked code and execution against an independent oracle.

## Evidence boundary and next proposal

`0fba75b`, `9845398`, `7b466ac` add source/admission tests and the build-tree
and relocated [executable oracle](../../../compiler/tests/typed_math/gemv.py).
The cases cover asymmetric N/T, strict rounding/order, dirty FP state,
nonfinite/zero shapes, and a published vector observed before a partially
overlapping late read or capacity failure. This lane checked C++ source/TU
syntax before integration, Python lint, and generation of all three fixtures.
It did **not** run the integrated producer, the std-only link test, the
arithmetic/ELF oracle, or the relocated SDK test. Test doubles and prior
arbitrary-count GEMM evidence do not qualify typed GEMV.

**Proposed, not implemented:** `dot(x,w) → mul(alpha,s) → add(bias,p) →
publish_scalar(q,dst0)`, with by-value f32 parameters. DOT produces immediate
f32 SSA; rank-zero storage appears only at explicit publication and observation.
Use existing DOT topology and ordered strict reduction. Issue scalar data on
the success edge separately from status: zero, signed zero and NaN are values,
not failure sentinels. Falsify with unequal lengths after prior effects,
empty reduction, rounding/FMA discriminators, dirty FP restoration, unusable
destination capacity and final source-owned artifact checks.
