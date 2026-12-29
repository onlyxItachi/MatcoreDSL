# Owner direction: executable mathematical expansion

Owner authorization, **2026-12-06**, following the qualified MLIR-native
campaign. This records direction, not already implemented capabilities.
The [December 3 pipeline decision](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md)
and all retained numerical, memory, effect/failure and provenance contracts apply.

The objective is one composable, typed, backend-independent mathematical
representation for scalar, vector, matrix and higher-rank tensor computation.
Clang is the current authenticated frontend; MLIR/LLVM is the first execution
pipeline, not the semantic authority. Future frontends/pipelines are not a
reason to implement speculative adapters now.

## Supersession, not retrospective qualification

- Exactly two GEMMs and rank-two values are **existing qualification limits**,
  not permanent architecture requirements. Broaden them only with corresponding
  typed admission, source-bound lowering, real execution and adversarial tests.
- [Issue #20](https://github.com/onlyxItachi/MatcoreDSL/issues/20)'s semantic
  tensor/view research and [#96](https://github.com/onlyxItachi/MatcoreDSL/issues/96)'s
  GEMV groundwork inform this implementation. Their design-only/inspection-only
  scheduling restrictions are superseded by this owner authorization. Neither
  issue is closed or silently rewritten by this decision.
- Column peeling and further GEMM micro-optimization remain independent
  research. Their completion is not a prerequisite for mathematical expansion.
- Original witnesses remain immutable and non-executable; separately issued
  derived representations earn execution authority through their own gates.
  Unsupported source, numerical profiles, layouts, targets or combinations
  continue to fail closed. Old supported programs retain their meaning.

## Implementation priorities

Use small, real source-to-executable slices. Extend the existing semantic layer
and execution route; do not create scalar/vector/matrix-specific compiler worlds.
Separate scalar SSA values from rank-zero tensors, immutable mathematical values
from external storage/views, logical extents/indexing from physical layout, and
numerical permissions from target scheduling. A compact template-oriented C++
surface may evolve; no public syntax, ABI or serialized-format freeze is implied.

The intended progression includes scalar arithmetic/comparisons, rank-one
contractions and reductions, GEMV/DOT, elementwise operations and their composition,
then increasingly general rank-N indexing/contractions. Choose the order from
implementation evidence. A matrix contraction followed by scalar parameterization,
a nonlinear map and scalar reduction is a useful compositional demonstration,
not authorization for a hardcoded workload operator.

Reuse upstream Arith/Math/Tensor/Linalg/SCF/Vector/Transform, bufferization and
LLVM lowering where their semantics match. Preserve strict FP, checks even for
dead results, ordered publication/observation and failure prefixes, aliases and
lifetimes, source closure, ABI and actual artifact ownership. A valid MLIR graph
or populated metadata is not sufficient evidence of these contracts.

Linux x64 is the initial execution platform. Preserve Windows compatibility and
regression CI; new Windows execution, second compiler ecosystems, toolchain
migration, release readiness and mandatory theorem proving are not prerequisites.
Attention Residuals and a genuine ATen region remain future expressiveness
stress tests, not tonight's external integration requirements or special kernels.

Keep exact-head qualification, independent review and normal integration. Work
on independent implementation while hosted CI runs. Record new supported subsets
and refusals in [CURRENT_STATE](CURRENT_STATE.md), without turning intermediate
inspection success into the permanent endpoint.

## Subsequent implementation

The [2026-12-29 owner direction](THREE_LEVEL_INTENT_V1.md) adds algorithmic
intent and a Beta iteration objective. It does not revoke the qualification
requirements above or require all Alpha optimization studies to finish first.

The limitations and priorities above describe the December 6 starting point.
The December 12 owner direction added general composition, installed external
use and reproducible candidate validation. See the [executable envelope](GENERAL_TENSOR_EXECUTION_V1.md)
and [SDK](REGION_SHARED_SDK_V1.md). The packed aggregation and pinned ATen
MSE port are bounded applications of general operations, not built-in kernels
or general model/framework support. The compiler remains experimental; a
candidate checkpoint is not a release or a source/ABI freeze.
