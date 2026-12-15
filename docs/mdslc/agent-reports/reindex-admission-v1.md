# Structural tensor admission and original witness

Scope: experimental header, authenticated Clang admission, neutral Program,
original admission MLIR and their focused tests. Based on `a8bd4a5`.

- `swap_axes<I,J>` requires two distinct valid axes. The result exchanges
  those extents, including unknown extents, and keeps the input rank.
- `reshape_like(x, like, ...)` preserves the row-major sequence of `x`.
  The second tensor supplies shape, not data. Its producing operation remains
  ordered. Known unequal counts reject at the source site; unknown counts
  require a runtime check. A known zero fixes the count at zero, even with
  dynamic axes or a preceding product that would overflow.
- Both operations require `strict_f32`. The original witness records
  representation preservation, including signed zeros and NaN payloads,
  without rounding or further numerical permissions.

Added source tests for rank changes, forged specializations, invalid axes,
profiles, mismatched counts and source pairing. Program tests sweep axis pairs
at ranks 2–8 and challenge dynamic, empty and overflowing shapes. Witness
mutations target count, result type, operand identity, axes and obligations.

No local builds or tests run in this lane; execution and qualification belong
to integration. No code generation, runtime or performance claim here.
