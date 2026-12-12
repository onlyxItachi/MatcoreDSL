# Rank-zero resource to scalar snapshot — 2026-12-12

Private runtime and unit sources only, `d4be1ad` → `2adab06`.
`SessionAbiV2::readScalar` takes the ordered session guard, requires rank
zero, and uses the shared ranked read validator for dtype, access, capacity
and address range before copying one f32 representation. Rank zero has no
axes and exactly one element. Success retires the read frontier only.
Failure is sticky and never writes the private output slot. The operation
has no candidate, FP arithmetic or owned allocation. It does not change
`readRanked`, external lifetime requirements, or Session layout. The added
export is private; issuance and status-gated scalar consumption are compiler
responsibilities.

The existing ranked adapter test now compares malformed inputs against
rank-zero `readRanked` and explicit diagnostics. It checks both access modes,
late alias reads around publication, the retained failure prefix and slot,
raw FP state and bit patterns including signaling NaN, and a pending first
allocation fault consumed only by the subsequent owning tensor read.

`git diff --cached --check` passed before committing. `c++filt` decoded the
export as the intended LP64 method with final `float&`. No build, test, binary
inspection or CI ran on this change in this lane. Integration must run
`runtime.closed_host.ranked_resources_v1` and, on x86,
`runtime.closed_host.gemv_strong_slot_test_doubles_v1`, plus the real
source, private linkage and regression gates.
