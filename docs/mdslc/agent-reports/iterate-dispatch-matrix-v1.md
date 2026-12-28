# Scalar recurrence dispatch checks

Base: `2248d65a3d4a8ff4715d34dd41385515e243bee2`. The existing
[`frontend.mlir_native_iterate_proposal`](../../../compiler/tests/typed_math/iterate_proposal_test.cpp)
test now admits both fixtures. In the [division case](../../../compiler/tests/typed_math/iterate_division.mdsl),
frontiers 3 and 9 must dispatch to `settle` and 6 to `rescale`. The ninth
result is unused, so comparing published floats alone cannot detect a wrong
choice there.

The test follows each actual LLVM switch edge, signature and pointer guards,
guarded loads, internal body call, result store and status return. It also
mutates the ninth checked call and reverses division and subtraction operands
individually in the proposed MLIR. Mutations are verified, never executed.

Local scope: source review and `git diff --check` only. No build or CTest run;
the integration owner must run the existing proposal test with the updated
CMake registration. This is separate from the linked executable and library
oracles.
