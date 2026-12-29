# Whole-state contraction: proposal and outline tests

Base: `6ce3c81863e56b86d1c0cbf52ca60b920cfd4f7b`. The existing
`frontend.mlir_native_iterate_proposal` test now admits three rank-two
steps with identical function types. A dynamic left-transposed product,
a two-trip left product and a dead zero-trip right product must keep
their own tag-30 axes, body, count and input identities. Substituting
the checked callee and matching body together must fail at the source
frontier, as must swapping the owners or changing the dead site's count.

The test checks the actual state, matrix, destination rotation and
`A[k,i] * state[k,j]` indexing. It challenges both the source proposal
and transported outline with changed trip count, stale state, incorrect
destination rotation, seed reread, matrix transpose and missing per-trip
fill. Each counterexample must pass generic MLIR verification before
the specific rejection. No altered module is executed.

Additional refusals cover borrowed or retired values, nondefault
schedules including a separately unrolled sibling, a reserved signature
bit, output consumption, scalar steps and direct unrolling.

Isolated checks: source review and `git diff --check` only. No compilation,
CTest, dispatch execution, numerical or performance result on this branch;
the integration owner runs the test on the combined revision.
