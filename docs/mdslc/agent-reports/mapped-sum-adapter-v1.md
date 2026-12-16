# Guarded dense map and fresh sum adapter

The private `SessionAbiV2::checkMap` accepts an ordinary dense strict binary
signature and two immutable equal-shape tensors, including the same handle
twice. It shares the broadcast guard's candidate, logical footprint, FP and
sticky status checks. Success retires the producer without an allocation,
leaf call, value or pending pointer. No Session layout or public API change.

The sum frontier uses the existing general v2 slot. Private opcodes 20 and 21
mean full and axis sum; both ranks must match in 1..8. The entire `axis2`
field must equal the original Add/Mul/Sub/Div opcode. Full sum requires axis
zero and scalar scratch. Axis sum requires rank >= 2, a valid axis and fresh
storage with a handle distinct from both inputs. Both recheck all extents,
including the removed dimension. Dropping the zero in [INT64_MAX,0,INT64_MAX]
fails at the consumer before allocation. Empty folds issue positive zero.

Source identity, single-use adjacency, keeping both inputs live in order and
matching the guard to the issued recipe are compiler obligations, including
empty bypasses with no dispatch. The adapter requires the general kit; a
low-rank add/multiply graph does not necessarily select it by default.

The unavailable and strong-slot tests in `general_adapter_test.cpp` cover
malformed signatures, shape and alias refusals, rank extremes, empty cases,
both FP captures, allocation faults, partial writes, control damage and
preservation of an earlier publication. Strong doubles verify calls, not
arithmetic. Locally checked diff whitespace and demangled the proposed private
export. Builds and execution deferred to integration; no speed or CI claim.
