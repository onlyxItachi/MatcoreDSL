# Immutable field: checked graph and private dispatch

Test-only extension of [the proposal test](../../../compiler/tests/typed_math/iterate_proposal_test.cpp)
at base `cae7291b`. Replace the Newton fixture's scalar read with a
rank-three field in the staged source. Frontiers 3, 7 and 10 (unused)
must select the same strict body. The LLVM check follows the live guards,
including the null extra slot and both output exclusions. Inputs may
coincide. The three expanded descriptors must reuse the same extents
from slot 5. Slot 6 has exactly two uses across the shared case: a null
check and one direct i64 load for the final argument, never a shape GEP.

Challenge the checked graph with exchanged seed/field handles and a late
read substituted for the field. Require rejection at source verification,
even though MLIR types match. Separately replace the fixed coordinate
with the carried state in the residual. Reject loan masks and, at the
private lowering boundary, a field mixed with an independently unrolled
sibling under the default schedule. That last refusal requires the
integration change; the base checks the schedule selector alone.

Source review and `git diff --check` only. The integration owner runs
`frontend.mlir_native_iterate_proposal`. No build, execution, timing or
qualification result from this worktree.
