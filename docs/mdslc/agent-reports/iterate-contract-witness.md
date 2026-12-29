# Whole-state contraction: Program and witness probes

Reviewed `50bcc6429a52fadacb144ffe3e2eb2de9ca9122e`. No production changes.

- `ir.closed_region_program`: test all 2,048 combinations of rank 1–8,
  operand order, matrix axis and three extents drawn independently from
  dynamic, zero, two and three. The oracle compares each known pair of
  state edge, contracted matrix axis and replacement axis. Failure must
  identify the iterate call, not a read. Success must preserve the seed
  type including unknowns. Separately challenge domain tags, step roles,
  invariant rank, effects and body restrictions even at count zero.
- `mlir.closed_region_semantics`: inspect an isolated rank-eight trailing
  contraction and a dead zero-trip leading contraction. Require strict
  reduction and checked obligations. Rebind a rectangular matrix with a
  matching block argument; the dynamic edge must not hide the mismatch.
  Distinguish structurally invalid mutations from independently valid
  changes to input bindings, local operands, axes, source sites and the
  pointwise domain. Valid variants must pair only to their own Program.

Source review and `git diff --check` only here; no confirmed production
defect by inspection. Builds and both CTests are reserved for integration.
These synthetic models do not authenticate source or qualify execution.
