# Dense iteration: borrowed seed adapter

Base `1a94d601`. The private `SessionAbiV2::strictIterateTensorInput` accepts
the existing `TensorInputV1` at the counted lift only. The [owned
entry](iterate-tensor-runtime-v1.md) delegates to that same body. No class
layout, public API, scalar route, signature tag or leaf ABI change.

The input must be a valid owner distinct from the output slot, or a loan
issued by this live session in its current publication epoch. The caller
and compiler still owe the [lifetime and use restrictions](../GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs).
No loan or payload pointer escapes into a result. Count checks precede
allocation and bypass, including on a huge empty domain.

Positive steps on nonempty inputs use the original seed pointer and a fresh
private destination. A zero-step or empty lift retains an owned seed as
before. For a loan the adapter allocates an owner at the iterate frontier,
copies the exact shape and copies payload bytes only when nonempty. This
can fail at that frontier. The adapter retains the strict FP scope and
issues nothing on failure.

The [adapter probes](../../../compiler/tests/closed_host/general_adapter_test.cpp)
exercise invalid, stale and foreign inputs, high counts, allocation and FP
faults, bit identity across publication, and the private destination under
leaf rejection and reentry. The double checks transport, not arithmetic.
Source review only: inspected the LP64 export with `c++filt` and whitespace
with `git diff --check`. No builds, tests or measurements run by this agent.
Integration gates include `runtime.closed_host.general_unavailable_v1`,
`runtime.closed_host.general_strong_slot_test_doubles_v1` and
`private_runtime.symbol_contract`.
