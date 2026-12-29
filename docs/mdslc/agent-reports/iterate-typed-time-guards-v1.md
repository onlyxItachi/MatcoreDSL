# Literal iteration: LLVM guard edges

Base `015f252fa88f4594e079acd863c137f63c800e30`. The existing
[proposal test](../../../compiler/tests/typed_math/iterate_proposal_test.cpp)
keeps its generic cases and follows the live LLVM count comparison after
the pointer checks. A mismatch must return failure before any write. The
selected call must consume the same count load. The scalar square selects
two steps at frontier 13. A temporary Newton variant shares the three-step
body at frontiers 3 and 10, with a dynamic count at 7.

Source inspection only. Compilation and `frontend.mlir_native_iterate_proposal`
execution are left to the integration owner.
