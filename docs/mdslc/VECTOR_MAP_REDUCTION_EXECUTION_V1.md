# Strict elementwise arithmetic and ordered reduction

Candidate implementation, extending [scalar/DOT execution](SCALAR_EXPRESSION_EXECUTION_V1.md)
under the [owner mathematical-expansion direction](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
Qualification is recorded separately below; this is not a public API freeze.

## Mathematical contract

The same backend-independent Program gains `ElementwiseBinary` with a typed
Add/Mul arithmetic discriminator and `Sum`. These are mathematical operations,
not kernel names or scheduling decisions. The current source execution envelope
is dense rank-one f32 values, with dynamic extents and `strict_f32` only:

- `add(x,y)` / `mul(x,y)` require equal vector lengths and preserve the shape.
- `add(x,s)` / `mul(x,s)` take an ordinary f32 SSA scalar as the right operand.
  This is explicit scalar projection, not arbitrary tensor broadcasting.
- `sum(x)` returns an ordinary f32 SSA scalar. It starts at positive zero and
  performs `accumulator + x[i]` in increasing axis-zero order, with one rounding
  at every addition. Empty input returns positive zero after required checks.

All operations take the existing explicit numerical permission. No reassociation,
FMA contraction, scalar-first commutation, implicit conversion or permission
expansion follows. Rank-zero external storage remains publication/observation
storage, not the representation of the scalar value.

For example, inside an authenticated region, after reading the inputs:

```cpp
auto c = m::gemm(a, b, m::Numerics::strict_f32);
auto y = m::gemv(c, x, m::Orientation::normal, m::Numerics::strict_f32);
auto shifted = m::add(y, bias, m::Numerics::strict_f32);
auto squared = m::mul(shifted, shifted, m::Numerics::strict_f32);
float energy = m::sum(squared, m::Numerics::strict_f32);
float scaled = m::mul(energy, scale, m::Numerics::strict_f32);
m::publish(scaled, output);
```

This is a composition of ordinary operations, not a dedicated energy kernel.
The complete rectangular fixture is [vector_chain.mdsl](../../compiler/tests/typed_math/vector_chain.mdsl).

## Executable derivation and ownership

Clang admits only exact canonical declarations; the shared typed verifier checks
the operands, shape obligations and result types. The immutable original witness
records domain, operand identity, shape and reduction order. It gains no execution
authority. The separate native derivation binds each source frontier to a real
typed function reference and physically moves that structured body into issuance.

Upstream Linalg generic iteration reuses the compiler-issued scalar Arith body.
A scalar operand stays f32 with an empty indexing projection; it is not boxed.
One-Shot Bufferize must preserve the map's caller-owned destination without an
allocation or copy. Reduction uses one fixed internal f32 stack accumulator and
returns f32; it does not allocate a user-visible scalar tensor. Upstream loop,
Arith/MemRef/Func/CF and LLVM lowering produce the actual math artifact.

The checked runtime retains ordered guards, full FP-environment restoration,
private immutable output ownership and sticky failure. A failed operation cannot
issue its Value or write its scalar slot. Publication and owning observation
remain explicit; a later read snapshots the then-current potentially aliased
external storage. Empty/dead computations do not bypass candidate or FP checks.

The separate source-private vector kit binds the frozen source, producer,
toolchain, original witness, executable graph, 81 stages and owning artifacts.
Its 11 strong primitive imports have one adapter owner and 20 defined math
functions including C wrappers. Bundled companions do not imply source use or
execution; tests check actual source callsites and independent numerical results.
This finite additive kit is not a scalable public kernel-registration interface.

## Qualification and limits

Two independent source reviews are recorded in
[frontend/native review](agent-reports/typed-math-vector-source-review-20261207.md)
and [issuer/runtime review](agent-reports/vector-math-issuer-and-independent-native-review-20261207.md).
The full Release target set built. Neutral/runtime tests passed, followed by
actual issuer/proposal checks (2/2, 0.54s) and three real source programs (26.12s,
15 oracle calls: 11 successes and four expected checked failures). The
[retained ELF review](agent-reports/rank-one-vector-retained-elf-audit-20261207.md)
traces the six source-selected chain operations into the owning DSO and
rechecks all 81 stages per bundle. Ordered sum remains serial in the optimized
object; independent map coordinates can use SIMD. This is not timing evidence.
Relocated installation, full regression and hosted sanitizer qualification are
separate remaining gates; do not treat the test doubles as generated execution.

Adversarial tests distinguish vector/scalar operands, swapped same-signature
operations, altered reduction identity/order, unused function references, wrong
source slots, late reads, extent mismatch, failed FP restoration, empty/dead
values and unavailable stock candidates. The source corpus separately checks
strict binary32 arithmetic and visible effect/failure prefixes.

Existing defaults, hybrid/native/provider/GPU routes and original numerical
permissions do not change. The new source vocabulary requires the baseline
Linux x64 MLIR-native route. No arbitrary-rank execution, views, general
broadcasting, transcendental accuracy, fusion, new GPU, performance, zero-copy
or automatic fallback claim follows. Higher ranks must preserve all axes and
qualify their own indexing, allocation and reduction-order semantics.
