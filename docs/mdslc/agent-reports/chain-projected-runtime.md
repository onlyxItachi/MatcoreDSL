# Projected map-chain runtime handoff

Local research on `8f7459c6`. No default, public API, Value/Session layout,
candidate, numerical profile or source-admission change.

The private tensor slot distinguishes projected map pairs (23), full
mapped sums (24) and axis mapped sums (25). The smaller RHS rank replaces
the dense rank; the producer opcode and sink opcode or reduction axis are
unchanged. Only these tags use the byte at bit 40 for a contiguous projection
offset. The decoder keeps all reserved bits in its final field and checks
before narrowing. The tag alone is not validation or execution authority.

The issuer must keep both original handles live through the terminal site,
bind the same shape source as the first map's LHS, and emit the original
broadcast and dense map guards in order. The adapter holds no pending
producer state. It rechecks the actual small RHS against the full domain,
including any disappearing axis, before the existing result-footprint,
allocation, FP, invocation and issuance path. Earlier guards do not allocate
or issue an intermediate. There is no in-place projected fusion.

Static handoff only: `git diff --check` clean. No build, test execution,
timing or qualification here. Integration should run
`runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1`. Added cases cover
malformed fields and reserved bits, wrong ranks and aligned dimensions,
terminal revalidation after successful guards, output alias and take refusal,
rank-eight input binding, late zeros and overflow, FP and allocation failures,
failed leaf writes and sticky prior publication. The strong-slot double
checks the adapter, not generated arithmetic or source-to-leaf provenance.
