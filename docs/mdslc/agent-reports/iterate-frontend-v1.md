# Beta iteration: authenticated C++ admission

Base `2a687a01`. This lane owns the experimental declaration, source
admission and host bindings only. It depends on the matching neutral
Iteration records and verifier. It does not enable a pipeline or target.

```cpp
namespace m = matcore::mdsl;
static float step(float s, float c) noexcept {
  auto square = m::mul(s, s, m::Numerics::strict_f32);
  return m::add(square, c, m::Numerics::strict_f32);
}
// In an authenticated region with already bound Shape n and f32 seed/c:
// auto y = m::iterate(n, seed, step, c);
```

- The qualified, annotated intrinsic has no implementation. Count is a
  nonnegative integer literal through INT64_MAX or a direct by-value Shape
  parameter, not an alias, shape query or expression. The dynamic range
  check belongs at the operation. Admission verifies the body even at zero.
- Each top-level call binds an unambiguous, non-template, non-inline
  main-file static function definition directly by reference. No overloads,
  redeclarations, attributes, pointers, default arguments or hidden evaluation.
  Its isolated local IDs are 1 (state), 2 (invariant, possibly unnamed) and
  3 onward for up to eight qualified strict f32 add/multiply operations.
  Each local declaration binds one operation. A terminal return yields a
  local result, optionally by computing the last operation directly. No dead
  operations, unused state, captures, helper expansion, branches or effects.
- Repeated sites may share a definition. The semantic call, definition,
  inner calls and return have physical sites. Frozen replay also compares
  distinct host bindings including mangled names and body spans. A Clang
  traversal checks other references and symbol-alias attributes. Integration
  must also retire every step through the checked LLVM host thunk and reject
  residual uses. Existing Value helper rules remain separate.

Scoped static review and `git diff --check` only. No builds, execution or
timing in this lane. The integration owner handles source fixtures, refusal
tests, host retirement and executable qualification.
