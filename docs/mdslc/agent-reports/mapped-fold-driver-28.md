# Mapped sum input order — driver handoff, 2026-12-28

Base: `b6bcc214477a7960c992c03c4f303f34d087bdc8`. Scope: single-source
`mdslc-region` parsing and private source-pattern issuance. Depends on the
companion typed codegen and MLIR changes; this slice is not standalone.

`--mapped-sum-input-order` modifies `fuse-map-sum` or `fuse-map-chain`; it
does not select fusion or change the default. The baseline scalar MLIR-native
`generated-strict` CPU route accepts executable or shared-region requests,
including independently eligible retirement. The issuer must report at least
one scheduled fused sum over a non-final axis. Duplicate flags, unknown order
values, unrelated optimizations and empty site sets are rejected.

The immutable native issuance supplies both the compiler input selection and
the one-based terminal sites. The source-pattern manifest binds these sites as
`mapped_input_frontiers` and `pattern_parameters=none;mapped-sum-input-order-v1`
before the binding digest only on opt-in. Existing `fused_map_frontiers`
still describes guarded producers. No manifest is read as authority.

Checks: scoped `git diff --check` passed. Compared the manifest-construction
source through the binding input against the base: it matched after excluding
the two opt-in additions. Reviewed the existing experimental-driver CMake
gate, x86 general relink kit, scalar schedule and CPU-only guards. No build,
executable, emitted-byte comparison, timing or CI run in this handoff;
integration owns those checks.
