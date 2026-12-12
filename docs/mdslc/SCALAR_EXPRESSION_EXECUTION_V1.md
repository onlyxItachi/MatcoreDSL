# Strict scalar expressions and DOT

Status: experimental implementation under qualification; not a canonical
capability or performance receipt. Builds and tests must qualify its actual
source-issued artifact. This extends [typed GEMV](TYPED_GEMV_EXECUTION_V1.md),
without changing existing defaults or execution candidates.

```cpp
#include <matcore/region.h>
namespace m = matcore::mdsl;
using Vector = m::tensor_view<float, 1>;
using Output = m::tensor_view<float, 0>;

MATCORE_REGION m::Result score(Vector X, Vector W, Output Y,
                              m::Shape n, float scale, float bias) noexcept {
  auto x = m::read(X, n);
  auto w = m::read(W, n);
  auto d = m::dot(x, w, m::Numerics::strict_f32);
  auto s = m::mul(d, scale, m::Numerics::strict_f32);
  auto y = m::add(s, bias, m::Numerics::strict_f32);
  m::publish(y, Y);
  m::observe(Y);
  return m::complete();
}
```

`d`, `s`, `y`, `scale` and `bias` are genuine f32 values. `Output` is an
external one-element resource, not the representation of a scalar value.
The source compiler admits canonical operations and explicit by-value float
parameters, not arbitrary C++ arithmetic, conversions, literals, expression
templates or user-supplied executable callbacks. The ordinary C++ host and
experimental CLI remain the same as GEMV; select `--pipeline mlir-native
--candidate generated-strict`. Scalar math is not a silent hybrid extension.

The frontend-neutral Program distinguishes scalar/tensor types. The original
witness remains immutable. Derived MLIR carries f32 SSA through checked success
edges. Each checked math operation retains its failure frontier and restores
the caller's FP state before issuing its result; zero and NaN are data, never
success/failure sentinels. DOT is
a +0 initialized, increasing-index reduction with separate f32 multiply/add.
Scalar multiplication and addition use upstream Arith lowering. DOT uses the
canonical contraction topology and Tensor/Linalg, then One-Shot Bufferize with
one bounded private f32 stack accumulator and an f32 return. That scratch is
an implementation detail, not a source tensor or heap allocation.

The private source relink bundle binds six compiler-issued math entries and
their actual source uses, target/toolchain, stage hashes, object and owning DSO.
Unused companion definitions are not executed source operations. Publication
validates its external rank-zero destination before copying bits. Owning
observation, late alias reads and earlier successful effects survive a later
failure. Tests include GEMV/DOT/scalar composition, cancellation, no-FMA,
signed zero, subnormals, nonfinite and empty values, FP restoration, failure
prefixes, valid-MLIR substitutions, actual ELF reachability and relocated use.

No comparisons, tensor elementwise arithmetic, broadcasting, general reductions,
transcendental accuracy contract, scalar helpers/control flow, generated GPU
math, mixed-region fusion, new dtype or public ABI stability follows. See the
[independent source review](agent-reports/typed-math-scalar-source-review-20261207.md)
and [frontend review](agent-reports/strict-scalar-frontend-independent-review-20261207.md)
for exact reviewed scope and unexecuted-test caveats at those review checkpoints.
