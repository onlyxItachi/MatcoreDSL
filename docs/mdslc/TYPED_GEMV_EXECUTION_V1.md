# Typed values and source-issued GEMV

Status: experimental implementation, Linux x86-64, coherent 21.1.8. The
integration and qualification status belongs to the PR/checkpoint, not this
contract. No performance or new target claim follows.

## Semantic ownership

The closed-region `Program` and its verifier now live in
[`compiler/lib/ir`](../../compiler/lib/ir/ClosedRegionProgram.h), in a C++20
target with no Clang, LLVM or MLIR link dependency. This extracts the existing
authority; it does not introduce another semantic IR or executable importer.
The immutable MLIR witness consumes that same verifier. Matcore IR v1 remains
the separate legacy per-call capture DTO.

`ValueType` distinguishes scalar values from tensors, with an element type and
an ordered extent vector. An absent extent is dynamic, not zero. The carrier
can describe rank-N shapes; this increment admits only existing rank-two f32
matrices and dense rank-one f32 vectors. An `I1` carrier entry is not executable
boolean support. External resources, immutable values and source ordinals are
different identities. Distinct descriptors still provide no disjointness proof.

## Experimental source surface

```cpp
#include <matcore/region.h>
namespace m = matcore::mdsl;
using Vector = m::tensor_view<float, 1>;

MATCORE_REGION m::Result multiply(m::Storage A, Vector X, Vector Y,
                                 m::Shape rows, m::Shape columns) noexcept {
  auto a = m::read(A, rows, columns);
  auto x = m::read(X, columns);
  auto y = m::gemv(a, x, m::Orientation::normal, m::Numerics::strict_f32);
  m::publish(y, Y);
  m::observe(Y);
  return m::complete();
}
```

Compile with `mdslc-region input.mdsl --region multiply --pipeline mlir-native
--candidate generated-strict -o program`. The surrounding ordinary C++ host
provides `main`, live float storage and descriptors. Vector descriptors contain
`data`, `extents[1]`, `capacity_elements`, and `access`; they do not allocate.
The canonical template and its admitted implicit specialization are authenticated
through Clang. Matching names, copied declarations and user specializations
confer no authority. Source-only `tensor_value<float,1>` is not an expression
template or executable runtime proxy. Public experimental syntax remains mutable.

Normal GEMV computes `A[M,K] * x[K] -> y[M]`. Transposed GEMV computes
`transpose(A)[K,M] * x[M] -> y[K]`, without physically transposing the external
resource. `extent(y,0)` queries a logical vector dimension; matrix `rows` and
`columns` queries are refused for vectors. GEMM and either GEMV may compose in
the same straight-line graph. Each product retains a positive-zero accumulator,
increasing reduction index, separate f32 multiply/add and its checked FP scope.

## Executed implementation and failure law

The source-bound control graph carries the actual oriented Tensor/Linalg body.
Index maps use the existing canonical contraction topology. One-Shot Bufferize
must preserve the private destination identity with no hidden allocations or
copies; runtime allocation remains checked before invocation. The transported
body, not an unrelated stock GEMV, reaches LLVM and the output's private DSO.
The relink kit has three strong, adapter-owned imports: GEMM and both GEMVs.
Bundling an unused companion does not establish a source invocation.

Inputs are owning immutable snapshots. Publications validate the full destination
before writing and observations own their snapshots. A later read of overlapping
external storage sees the earlier successful publication. A later shape/capacity
failure retains the earlier observable prefix. Candidate availability, all
dimensions and FP legality are checked even for empty mathematics. Defaults,
old mutating GEMM, hybrid/provider/GPU routes and their failure laws are unchanged.

## Falsification and remaining boundaries

Tests cover rectangular N/T and mixed graphs, order/FMA discriminators, signed
zero, subnormals, nonfinite and empty cases, caller FP restoration, alias-sensitive
late reads, competing failure frontiers, source/symbol/orientation substitutions,
private artifact ownership and relocated source execution. See
[`gemv.py`](../../compiler/tests/typed_math/gemv.py) and the
[independent review](agent-reports/typed-math-gemv-independent-review-20261207.md).
The [allocator incident](agent-reports/ranked-admission-allocator-ownership-20261207.md)
records a hosted failure and its narrow fix; Release success is not ASan evidence.

No arbitrary rank/dtype/strided view, scalar arithmetic, DOT, broadcasting,
helper/control-flow execution, new numerical permission, automatic scheduling,
fusion of mixed math or GPU GEMV is authorized by this increment. The next
dependent slice is true f32 SSA scalar composition and ordered DOT, with rank-zero
external storage only at explicit publication/observation—not boxed scalar values.
