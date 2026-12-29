# Ordered reads and caller storage

Source review at `72529b13`. The [resource decision](../FOUNDATION_RESOURCE_DECISION_V1.md#semantic-contract-selected-for-the-adapter)
requires immutable contents at the read, not a particular allocation.
The [adapter contract](../../../compiler/lib/runtime/closed_host_v1.h)
already excludes arbitrary host effects during allocation, failure and
deallocation. A hook that rewrites an input would break the proof even
on a single thread. The publication counter cannot detect such changes.

[`findLoans`](../../../compiler/lib/codegen/MlirNativeRegion.cpp) checks
all realized uses, including the fused consumer. The [runtime](../../../compiler/lib/runtime/closed_host_v1.cpp)
checks the session and publication count, not pointer disjointness.
[Adapter cases](../../../compiler/tests/closed_host/general_adapter_test.cpp)
distinguish observation from empty, scalar and overlapping publications.
The [driver cases](../../../compiler/tests/typed_math/borrow_inputs.py)
mix owned and borrowed reads and include explicit refusals.

Documentation checks only: local links and `git diff --check`. No compiler,
execution, sanitizer or timing run in this review.
