# Iteration field: Program and original witness

Test-only changes based on `3bdcce2e4968e23a44bf28453effc08aa2430f0a`.
The new positive cases require the field implementation, reviewed at
`001f464ab03ce408ba505a72e43406bcfe5522e5`.

- `ir.closed_region_program`: use a shared immutable value or two distinct
  reads at ranks 1–8. Reverse the operands to check that only the seed
  determines the static result. Vary every known axis, including zero;
  reject mismatches even for empty domains and unused zero-trip results.
  Separately check rank mismatch, equal-product transposition and a known
  conflict after a dynamic axis, with both reads valid in a control.
- `mlir.closed_region_semantics`: round-trip the paired field witness and
  check the scalar step, operand identities and exact carried type. Remove
  or replace each new obligation independently, exchange whole dictionaries
  with a common-scalar witness, and corrupt shapes, rank or step type. Two
  legal programs with opposite, equally typed field bindings must each pair
  with their own witness and reject the other.

Source review and `git diff --check` only. No build, CTest, timing or
execution performed in this test worktree; integration owns those checks.
These synthetic records do not establish source authentication, actual
runtime guard order, numerical behavior or execution authority.
