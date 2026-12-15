# Scalar f32 closure: admission, Program and original witness

Base `fc2f171`. Scope: experimental header, authenticated source admission,
neutral Program and original MLIR witness, plus the three focused C++ tests.

- Bound f32 parameters and computed f32 SSA values can feed strict `sub`,
  `div`, `sqrt`, and separately authorized `exp` with `host_libm_f32`.
  There is no implicit scalar-to-tensor lifting on the left, conversion
  from Shape, or reinterpretation of rank-zero external storage.
- Subtraction and division use the existing binary kind. Scalar multiply
  and add retain their dedicated kinds. Square root and exponential retain
  the unary kinds. Input types distinguish the scalar and tensor results.
- The witness distinguishes scalar binary operations from tensor maps;
  scalar calls use no tensor allocation obligation. Scalar exponential
  retains the host expf, errno and floating-point state requirements.

Tests cover a scalar snapshot and reduction feeding a mixed scalar/tensor
chain, exact source pairing, wrong profiles and redeclarations, implicit
conversions, and altered operand, result and obligation records. The old
standalone scalar sqrt and source scalar exp refusals now test the admitted
forms; negative tests still reject malformed operands and rank-zero storage.

Scoped whitespace check only. No local builds or test execution in this
lane. Integration owns code generation, runtime and qualification evidence.
