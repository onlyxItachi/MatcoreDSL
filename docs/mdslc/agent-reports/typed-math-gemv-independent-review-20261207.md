# Strict source GEMV: independent review, 2026-12-07

Reviewed the integrated typed source through `f91da1cbfd45e938e598e6371c680cf3025c9749`
against the scalar graph producer `dc32a2d2f26a1c52f8289a78de6c5629fcc6e8f1`.
This is an independent source and test review of the frontend, native graph
and initial end-to-end oracle. This reviewer contributed the ranked runtime,
GEMV issuer, source relink and subsequent test corrections; those components
are not represented as independently implemented or physically qualified here.

## Findings and dispositions

- **Rank/source authority.** The semantic verifier originally admitted
  legacy row/column queries on vectors. `32a8003` restricts those to matrices;
  a valid vector axis query remains distinct. In the native graph, a typed
  descriptor without a GEMV site could otherwise select legacy policy.
  `40ab331` rejects that combination for both used and unused descriptors.
- **Function references.** A function's SSA use list does not track a
  `func.constant` symbol reference. `40ab331` checks the number of such
  references per frontier and queries the symbol table before transporting
  each GEMV body. Source verification independently binds the checked call's
  matrix/vector values, orientation literal and specific N/T function symbol.
  The proposal tests include N/T substitution, a stale vector and an extra
  unused reference. Bundling both orientations and a companion GEMM to
  satisfy strong private imports does not establish three executed sites.
- **Oracle and binary ownership.** The fixture uses an independent ordered
  f32 reference with separately rounded multiply/add. Pure cases have five
  checked operations and completion at 6; the mixed graph has eleven and
  completion at 12. A late capacity failure at 8 follows publication at 6
  and observation at 7, before the final output. The shifted alias read
  must see the published bytes. `f91da1c` fixes the optimized-shim negative:
  two live GEMMs feed different GEMV sites, so the older GEMM-count guard
  cannot accidentally satisfy it. ELF assertions distinguish the mixed
  graph's reachable GEMM adapter from unused companion definitions; they
  check the owning DSO, canonical runtime dependency, and ASan load/store
  paths from each actual leaf symbol and C wrapper, not merely global imports.

## What was listed, not run

Applied the workflow's complete shell-composed selectors to the two
configured Linux Release/scalar CTest trees with `ctest -N -R`. Direct:
12 graph versus 17 typed. Broad: 235 graph, 236 typed with the old selector,
239 typed with the new selector. No graph test dropped. The four additions
are `generated_cpu.strict_gemv_candidate`, `ir.closed_region_program`,
`runtime.closed_host.ranked_resources_v1` and
`runtime.closed_host.gemv_strong_slot_test_doubles_v1`. The direct gate
also selects both actual-source GEMV driver tests, including relocated install.

The [historical hosted ASan+UBSan job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47582109750/job/145868687964)
ran 237 broad cases at `c1f1fcd`. Compared by name to the 235 local graph
entries, the hosted list adds the row-contiguous SIMD sanitizer control and
MLIR allocator-protocol check; its two private archive controls are named
`archive_observation` instead of `archive_negative`. The new workflow
therefore expects **241 hosted** (237 + four), not 241 local. Neither a
listing nor a strong-slot test double proves generated arithmetic execution.
No typed producer build, actual-source execution, sanitizer run, timing,
hosted result or non-x86 target result is claimed by this review.
