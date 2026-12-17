# General tensor read loans: private adapter

Scope: runtime and focused adapter tests on `ec685cf1`. The compiler must
prove that all uses are synchronous, nonescaping fresh math (or its mapped
sum guard) before any publication. The new slot does not own the payload;
the session and the caller's live, stable f32 range must outlive its uses.
There is no alias inference, new public API, Value or Session layout change.

The read keeps requested shape and descriptor validation in snapshot order,
copies up to eight extents inline and records count, session and publication
counter. No payload copy or heap metadata. Single assignment, the forced
general kit and the same issuer and epoch are checked. The existing strictly
increasing frontiers bound the publication counter; even disjoint, scalar or
empty publication invalidates all loans. Observations still own snapshots.
Both forms of input share the shape, allocation, FP and issuance paths.
No loan is a publishable, consumable or observable Value.

Added controls in `general_adapter_test.cpp` for competing descriptor failures,
kit/rank/slot errors, overlap and stale operands including an eager arm, shape
lifetime, sNaN bits and caller FP state, empty and oversized reductions,
allocation/FP/leaf failures and direct pointer checks with a strong test
double. Local checks: source review and `git diff --check` only. Build and
execution are reserved for integration, including
`runtime.closed_host.general_{unavailable,strong_slot_test_doubles}_v1`.
No real arithmetic, installed ABI, speed or default-policy claim.
