# Rank-three source admission and independent native review, 2026-12-07

Source-only receipt. Frontend lane base `026e305`; neutral facts `bd3da41`,
physical declarations/witness `53b5140` and `ddac266`, unit tests `a767b4a`.
The existing std-only Program verifier now optionally publishes per-region
value types after the **whole Program** passes. Branch-local types in this
map do not establish dominance. No submitted type table or serialized graph
acquires source or execution authority.

The six new public overloads have exact authenticated declaration identities.
Their C++ view/value records must be the recognized implicit f32 rank-three
instantiations of the physical header, not a user's explicit or partial
specialization. The private lookup remains the package-owned out-of-line Clang
TagDecl definition query. Tensor rank and C++ parameter ABI class remain
distinct; typed rank two is not admitted. Each requested read dimension and
literal extent axis remains independent. Rank-three map requires equality of
every corresponding axis; sum requires increasing lexicographic logical order
(last axis fastest), starting at positive f32 zero. This introduces no rank-three
mul, broadcasting, arbitrary C++/template execution, or general contraction.

Two checks were corrected during source review:

- In native `ff32d2b`, counting dimension getters did not prove each
  getter was used by its own checked Read when several requested axes were
  identical. An orphan call could still have a well-typed but wrong opaque
  pointer. Exact full-proposal comparison already refused the substitution;
  imported proposals never execute. Native `8bc9f33` additionally checks
  use ownership. `14fdb91` reuses the first of three results and redirects
  the two orphans to the session pointer; it must fail at the frontier check.
- For `[n,INT64_MAX,INT64_MAX]`, an overflowing product of known factors
  alone is not a proof that the tensor is invalid: n may be zero. `533f469`
  checks every known axis first, defers the whole product for dynamic shapes,
  and retains static nonempty overflow refusal. `c881624` exercises the same
  compiled source at n=0 (empty positive-zero sum) and n=1 (ordered read
  overflow, no publication). Neither outcome is claimed here as executed.

Other proposed gates: `3608c8b` checks valid-MLIR substitutions;
`3e955c9` and `d672c39` check real source arithmetic, shape/effect/failure
prefixes, aliasing, FENV, relocated ownership and the 95-stage/24-symbol
artifact closure. Rank-three sum returns f32 only on checked success and
must protect external reads under a sanitizer; its scalar stack scratch need
not survive optimization. No build was started by this review lane.
