# Independent review: whole-static vector element counts (#120)

**Accepted for the private inspection recipe.** Reviewed implementation
`d1135081a1a28797a7671665cdce19bbef819c90` against parent
`cfcf6157a31dac6585ddc000947933bab804708d`. The change is confined to the
internal shape predicate, its caller, its existing optional test and the
recipe documentation. It does not restrict mathematical GEMM shapes, alter
runtime admission, install a public API or choose vector widths.

## Source review before execution

The traced LLVM tag is `llvmorg-21.1.8` (commit
`2078da43e25a4623cab2d0d60decddf709aaea28`). The earlier Matcore semantic
and certified structured verifiers check individual signed dimensions,
matching axes, source contracts and canonical indexing maps. The upstream
[indexing verifier](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Interfaces/IndexingMapOpInterface.cpp#L64)
checks per-axis endpoints, not a product. None discharges this recipe's
full-volume requirement.

- The [Transform pattern](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/TransformOps/LinalgTransformOps.cpp#L3820)
  supplies no vector sizes. The [canonical input reads](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1423)
  and [elementwise multiply](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Linalg/Transforms/Vectorization.cpp#L1324)
  create fixed M×N×K vectors; reduction returns M×N. Transfer permutations
  preserve volume before the separate M×K and K×N reads appear. Projected
  or full i1 mask types add no larger count; matching static extents need
  no mask value. Checking only the three final rank-two types misses real
  intermediate types.
- Separately, [zero broadcast folding](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/Vector/IR/VectorOps.cpp#L2875)
  leads to [dense raw-buffer validation](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/IR/BuiltinAttributes.cpp#L1076),
  which queries the logical M×N count before recognizing the four-byte f32
  splat. The [count implementation](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/IR/BuiltinTypeInterfaces.cpp#L35)
  multiplies signed i64 before asserting. This establishes a source-level
  representability defect, not a reproduced pre-fix crash or an allocation
  of the entire rank-three vector. Neither a signed byte/bit limit nor a
  machine vector-width policy follows.
- The predicate rejects nonpositive dimensions before division, computes
  M×N only after proving `M <= INT64_MAX/N`, then tests
  `M*N <= INT64_MAX/K`. Equality is accepted. As every factor is positive,
  this single bound covers all pair products and their permutations. The
  derivation checks **all** functions before cloning or calling Transform;
  no partial certificate is published if a later site fails. Generic MLIR
  verification still precedes private checks on submitted *derived* IR:
  this is not a general parser or import firewall.

## Falsifiers and validation

The committed C++ test uses a 192-bit APInt multiplication oracle, exact
for three positive signed-i64 factors (product below 2¹⁸⁹). It permutes
axes, includes nonpositive and byte-limit counterexamples, exact maximum
with nonunit factors, quotient neighbors and maximum cubed. Large accepted
cases reach only the predicate. An arithmetic failure stops the test before
oversized IR cases. Four rejected metadata cases distinguish each pair
overflow from a triple-only overflow; an invalid second site follows a valid
first one. They require the intended diagnostic, a null derived module and
unchanged serialized structured input.

As a separate **arithmetic model**, I compared the quotient rule with Python
unbounded multiplication on 8,533 distinct ordered triples: 3,650 accepted,
4,883 rejected, no disagreement. The set combined a grid of positive
factor/power-of-two boundaries and nonpositive values with permutations of
neighbors of `INT64_MAX//(m*n)`. Checking just the three pair counts would
falsely accept 599; using a strict upper bound would falsely reject 24;
adding a signed f32 byte-size bound would falsely reject 1,161. These are
model counts, not independent runs of the C++ implementation.

**Observed after review:** the integration owner built the opt-in Release
test target and ran `mlir.structured.gemm-vector-readiness-v1` at the
reviewed implementation. I checked the eight-step build log, test log and
JUnit receipt: **1/1 passed, 388 checks, zero failures, no skip** (0.11 s).
Log SHA-256 `f9fbe870b2c4fb5652f00d6abcdd415337d533e689fa3de06b93ce9a570c5604`;
JUnit SHA-256 `8c2a0900bb3dbb785eaafdc4b3eb8090bcbcdcab92f0cab3ec71d2af0af47f71`.
No oversized input was transformed, and I did not launch a build or a native
test. This receipt does not establish a full branch regression pass, hosted
qualification, source-program reachability or performance.

## Proposed hosted coverage (configuration review only)

The workflow change enables the same exact-21.1.8 opt-in in the existing
Debug and ASan+UBSan jobs. Debug requires one exact-name registration before
its full suite. The sanitizer job separately requires that registration and
runs the one test verbosely, preserving the existing 236/2/44/4 gates and
halt-on-error settings. The private predicate and test would be instrumented;
the prebuilt LLVM/MLIR libraries are not thereby rebuilt with sanitizer or
debug assertions. The existing registration-only allocator exception does
not exempt this predicate. No job, product default or installation contract
is added. These are reviewed gates, not claims of hosted execution.
