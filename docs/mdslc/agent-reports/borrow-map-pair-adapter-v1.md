# Read loans at a dense map-pair sink

Static review of `1584895d`. Removing only the blanket `mapPair()` loan
refusal in `strictTensorInputs` leaves projected fusions excluded. The sink
still checks each loan's issuer and publication count, equal dynamic extents
and a tensor slot distinct from either owned input. It allocates private
storage and issues the result only after successful completion and FP checks.
The compiler must keep both read-only roots live through the actual sink,
including any reused root; the producer guard does not extend a loan.

The [adapter doubles](../../../compiler/tests/closed_host/general_adapter_test.cpp)
check overlapping rank-eight payload pointers, both mixed orders, guard and
sink allocations, shape mismatch, alias, wrong slot, projection, stale RHS
and allocation, FP and leaf failures. Static inspection and `git diff --check`
only. Integration with the runtime change must run
`runtime.closed_host.general_{unavailable,strong_slot_test_doubles}_v1`.
No generated arithmetic, source eligibility or performance qualification.
