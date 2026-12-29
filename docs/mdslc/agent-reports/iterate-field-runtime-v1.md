# Owned field iteration: private adapter

Base `3bdcce2e4968e23a44bf28453effc08aa2430f0a`. A nonzero equal RHS
rank on `TensorIterate` selects a same-shape invariant through
`strictIterateTensorField` only. Validate both owners, output-slot
separation and every axis before the signed trip limit, including at
zero count or volume. The operands may coincide. The shared checked
path retains the seed on bypass and issues fresh storage on successful
execution. The private leaf receives both payloads, one seed shape,
one count in `y_dims` and scalar +0. No change to Session or Value layout.

Extended the direct [adapter cases](../../../compiler/tests/closed_host/general_adapter_test.cpp)
for tag separation, competing failures, sticky effects, ownership and
FP/leaf faults. The strong double checks transport, not arithmetic.
Inspected the diff and checked whitespace and export demangling. No build
or tests run by this agent. The integration owner runs
`runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1` and verifies
actual compiler-issued execution separately.
