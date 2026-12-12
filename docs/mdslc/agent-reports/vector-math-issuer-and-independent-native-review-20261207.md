# Rank-one map and ordered sum: source review

This report separates the authored implementation from independent review.
Baseline `957fe3b`; frontend-neutral operations supplied by `39e94a1`.

**Authored:** `2bf6d46`, `6f3b900`, `8227fcd`, `03a513a`. The four
rank-one full-index Add/Mul maps and ordered Sum are closed issuer choices,
not imported IR or a runtime opcode. Their Linalg regions clone the actual
strict scalar arithmetic body. A vector-scalar RHS is an f32 argument
projected by an empty indexing map, not a tensor descriptor. Map uses the
caller-owned last destination, exact One-Shot replay and no buffer allocation
or copy. Sum starts at positive zero, accumulates in increasing index order
with accumulator first, and has a true f32 result; one fixed internal f32
stack slot is permitted, no user-visible rank-zero scratch. Post-buffer
and LLVM checks constrain the owner, destination, heap/calls, ABI and
arithmetic. Explicit operand tests supplement upstream operation equivalence.

The ordinary runtime methods cannot dispatch these leaves without their
strong private kit. Policy/legality precede empty shortcuts. Map issues an
owned Value only after checked allocation and FP restoration; sum uses the
existing checked scalar status/out-slot contract. The source-derived vector
kit adds five wrapped leaves to the existing six; its aggregate has 20 core
and ABI functions, with distinct source manifest/binding and non-public
leaves. Companions service the required link closure, not extra source calls.

**Independently reviewed:** `b04fb8a`, native graph/compiler, not authored
here. Traced pure Sum, Sum feeding VS, VV vs VS, dead results, swapped
same-type refs, a duplicate unused ref, and two-GEMM-plus-map policy gates.
Verified source scalar IDs distinguish projections; per-frontier checks pin
the typed function reference, actual operands, output slot, successful edge
and exit-on-failure. SUM has an i32 success result and a plain f32 load only
in the successful successor. Per-recipe call counts are derived from the
authenticated body, all references are consumed, and the referenced functions
are moved (not replaced) into their checked issuers. Combined modules require
the same triple and layout. The whole vector bundle implies ranked math, so
the existing no-optimization restriction and optimized-shim refusal apply.
No source-level blocker found in that change.

**Evidence boundary:** `git diff --check` passed and `c++filt` confirmed the
five added export spellings match the intended methods. Added
`generated_cpu.strict_vector_candidate`,
`runtime.closed_host.vector_unavailable_v1` and
`runtime.closed_host.vector_strong_slot_test_doubles_v1`; no compilation or
test execution in this lane at this checkpoint. The last uses test doubles,
not generated execution. Actual linked normal/ASan ABI, randomized numeric
and trace oracles, registration, ABI regression and physical execution still
require qualification on the integrated producer. No Windows/ARM/GPU,
broadcast beyond scalar RHS, fusion, scheduling, performance or default change
is claimed.
