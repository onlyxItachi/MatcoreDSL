# Whole-state contraction: source admission and producer binding

Base: `558e5eb69a4d849188b2f3da00dc53e28c691595`. This slice depends on
the matching neutral `Iteration::Domain` and witness changes. It does not
itself qualify execution.

The experimental overload takes a dense seed, a named static
`X step(X, Value) noexcept` definition and an immutable matrix. The
resolved function type distinguishes this from a scalar step with a dense
field even when all outer values have rank two. The step is private to
the main file and cannot escape the admitted operands.

The isolated body binds 1 to state and 2 to the matrix. Its sole result
3 is the yield, whether returned directly or via one immutable local.
With the matrix on the left, contract its axis 0 or 1 with state axis 0;
on the right, contract the final state axis with matrix axis 0 or 1.
The existing qualified primitive, template ownership, strict profile and
source-range checks apply even at count zero. Extent compatibility is a
separate Program and runtime obligation.

Frontend replay compares each original definition's ABI class. Before
retirement, the shared producer requires the matching internal LLVM type:
`float(float, float)` for scalar steps or `void()` for empty dense tokens.
The integration owner reported the latter for ranks 1, 2 and 8 in a Linux
x86-64 Clang probe; this was not a producer link or execution test.

Added cases to `frontend.experimental_region_admission` for all four
orientations, ranks 1, 2 and 8, mixed domains, repeated steps, stale ABI
evidence and well-formed refusals (including forged specializations,
effects, escaped references and nonconforming bodies). Source review and
`git diff --check` only on this branch. Builds, CTest and linked
qualification are reserved for the integrated revision.
