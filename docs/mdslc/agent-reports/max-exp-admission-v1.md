# Ordered maximum and explicitly permitted host exponential

Base: `b1e31dfca29d2b271051fadf4efe88188eb82005`. This report covers Clang
admission, the frontend-neutral Program and its immutable inspection witness.

- `max(x, Numerics::strict_f32)` folds dense rank 1–8 inputs in row-major
  order to f32 SSA. `max_axis<A>` on rank 2–8 drops exactly the selected
  axis, folding in increasing index order. Both start at negative infinity
  and propagate NaNs; positive zero wins a tie against negative zero.
- `exp(x, Numerics::host_libm_f32)` preserves tensor shape. This permission
  is local to that operation. It means host binary32 expf under nearest-even
  mode, with gradual underflow and caller errno and FP state preservation.
  It does not imply correct rounding, cross-host equality, fast math,
  contraction or reassociation. No other operation admits this permission.
- The source tests exercise mixed profiles, matrix interoperability, invalid
  rank/axis combinations, wrong profiles and explicit template specializations.
  The Program tests span every legal axis and challenge overflow exposed by
  removing a zero dimension. Witness mutations target the identity, NaN and
  signed-zero contracts, order, axis, and the host expf and errno obligations.

Local validation: scoped `git diff --check`. Compilation, test execution and
native artifact qualification belong to integration; these inspection changes
do not grant execution authority.
