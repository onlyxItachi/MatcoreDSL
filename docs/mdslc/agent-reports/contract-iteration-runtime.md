# Whole-state contraction iteration: private host adapter

Base: `558e5eb69a4d849188b2f3da00dc53e28c691595`. This change covers
the private adapter and its strong test double, not source admission or
arithmetic lowering.

- `strictIterateContract` accepts only tag 30, state rank 1–8, invariant
  rank 2, side 0 (matrix left) or 1 (matrix right), and matrix reduction
  axis 0 or 1. Both matrix dimensions must equal the first or last state
  extent respectively, before the signed-loop count bound, even on bypass.
  Inputs can be the same immutable owner. No loan, output slot alias,
  pointwise tag, callback or alternate candidate is accepted.
- One checked frontier and FP scope cover the operation. Zero trips or
  an empty state retain the seed. Otherwise the runtime allocates a fresh
  result and, only above one step, a separate state-shaped scratch owner.
  The issued leaf must finish in the result buffer. The adapter never
  copies the last state or exposes a partial result.
- The private leaf takes state, matrix, result, state dimensions, **one**
  u64 count in the second dimensions slot, and positive zero. Multi-step
  execution alone supplies a scratch pointer in the third pointer slot
  of `TensorExtraV2`, with both input slots null. Select and bridge retain
  their original slots and no scratch. No public ABI or default changed.

Local checks: `git diff --check` and demangling the new private export.
No builds or tests ran in this isolated branch. Integration must run
`runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1`. The doubles
cover guard order, reserved bits, aliases, bypass identity, each result
and scratch allocation failure, FP faults, reentry, partial writes,
sticky failures and direct result ownership. They deliberately do not
compute a recurrence; linked numerical and artifact checks are separate.
