# Strict map chain: middle-axis supplement

Test-only change based on `b8f02fd372b80340d1255fedbdba96e16193c9bf`.
The raw [source](../../../compiler/tests/typed_math/map_chain.mdsl) retains
the frontend substitution test's four terminals and fourteen guards.
[The driver harness](../../../compiler/tests/typed_math/map_chain.py) adds
one chain to the same executable, fresh control and relocated shared-library
fixtures. It expects guards f31–33, an axis-4 sum at f34 (prefix division,
multiply; final map add), publication f35 and observation f36. The two
original reads now live through f34 and its output through f35.

The [caller](../../../compiler/tests/typed_math/map_chain.cpp) folds over
the middle of the non-unit extents 2 × 3 × 5, indexing immutable originals
after shifted publications overlap Y. Each output uses a separate increasing
stride-five fold. The first lane adds 2 and 2 to 2^25, each a tie back to
2^25; grouping them would add 4. The next lane doubles the rounded square
of binary32 1/3, one ulp above rounding exact 2/9 once. The caller also
checks owned results after mutation and positive zeros for an empty fold.
Dropping a zero extent can expose 2^62 elements: f34 must fail before the
invalid publication. A short f35 destination separately checks no partial
write and the five earlier successful publication/observation pairs.

Static review and `git diff --check` only. No build, test execution or
benchmark here. Integration checks still required: `frontend.mlir_native_map_chain_proposal`,
`driver.typed_math_map_chain` and `driver.typed_math_map_chain_installed_relocated`.
