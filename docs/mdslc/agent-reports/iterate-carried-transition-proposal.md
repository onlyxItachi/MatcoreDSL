# Carried transition proposal tests

Test-only delta from `b8cb55717e872a8b7a081cf8ef0171e89a6b47d2`.
[The proposal test](../../../compiler/tests/typed_math/iterate_proposal_test.cpp)
compares unchanged source/control and distinct issued math under `none` and
`carry-reductions`. Its scheduled SSA checks cover ranks 1–3, both matrix
sides and axes, parity and state rotation, operand-specific bounds and
indices, a strict f32 fold from +0, and a single final destination store.
The expected ledger `3,6,7,8,9,10` includes two uses of one transition,
a standalone contraction and two axis sums, but no publication or observation.

Negative cases include a zero-trip non-whole-state sibling, schedule and
lifetime combinations, malformed recipes, altered checked calls and modified
payloads in both proposals and transported outlines. Mutations are not run.

`git diff --check` passed. No build, test execution or timing in this
worktree. Run `frontend.mlir_native_iterate_proposal` with the production
changes at integration; the base revision still refuses this carry.
