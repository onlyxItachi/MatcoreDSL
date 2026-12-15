# Eager f32 comparison and selection: admission and original witness

Based on `21b1d0c`. Scope is the experimental header, Clang admission,
neutral Program, original MLIR witness and their focused C++ tests.

- `select_cmp<Predicate::less>(x, y, t, f, Numerics::strict_f32)` takes
  four bound dense f32 tensors of one rank (1–8). The explicit enumerator
  must match the authenticated implicit specialization. A folded cast or
  user conversion to the same enum value does not suffice.
- Program checks all four edges for dominance and agreement on every known
  extent, even when the first operand has a dynamic extent. It keeps the
  first operand's type; runtime must check all four shapes. The two choice
  edges are forbidden on every other operation.
- The original witness records an eager pointwise operation, not a mask
  value or a branch. Predicate order is `olt, ole, oeq, une, ogt, oge`:
  only `not_equal` is true for unordered inputs. The selected f32 bits,
  including signed zeros and NaN payloads, must survive without rounding.

Added tests for all six predicates, ranks 1–8, repeated operands, forged
declarations and conversions, mismatched shapes and malformed witnesses.
Exact pairing is also challenged with valid but different operands and
predicates. No build or test execution in this lane; integration owns those
results, code generation, runtime and execution qualification.
