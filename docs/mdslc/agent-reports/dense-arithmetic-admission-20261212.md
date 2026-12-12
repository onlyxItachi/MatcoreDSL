# Dense f32 arithmetic admission — 2026-12-12

Base: `b2796aa7d7bea98e0cb63309ab6f2a115a19e686`. Scope: experimental
source, neutral program and immutable witness only.

- Complete Add and Mul on ranks 1–3 with either a same-rank tensor or a
  scalar f32 RHS. New signatures: matrix Add(tensor), Mul(scalar);
  rank-three Add(scalar), Mul(tensor), Mul(scalar). Matrix still uses
  `Storage`/`Value`. No new descriptor, value class or witness operation.
- The shared type rule preserves the lhs shape, checks each known extent
  and leaves dynamic equality as an obligation. No singleton-axis expansion,
  equal-volume reshaping, scalar lhs, rank-zero lifting or non-vector DOT.
  The strict map and ordered positive-zero all-axis sum contracts are unchanged.
- Added source replay, neutral shape/strictness and witness mutation cases.
  A legal Add/Mul substitution must verify on its own but fail exact pairing,
  including replay against frozen source.

Static checks: `git diff --check` passed. Compared both header declaration sets
and annotation names against the base: all 31 original declarations retained,
36 total, including 12 tensor maps, three sums and one vector DOT. No static
check failures. Build, CTest and CI not run in this agent scope. Integration
must run `frontend.experimental_region_admission`, `ir.closed_region_program`
and `mlir.closed_region_semantics`, then validate execution and the full suite.
No lowering, runtime, authority, default-route or performance claim.
