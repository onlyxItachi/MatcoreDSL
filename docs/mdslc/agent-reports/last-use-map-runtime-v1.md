# Last-use maps: runtime ownership boundary

Base `3c77d22`. The compiler must prove last use of a private SSA value,
including all operand positions, before emitting a consuming call. A reference
count cannot prove that a later source operation will not read the same slot.
The private runtime requires a thread-confined invocation, no outstanding
borrow of the consumed storage and the compiler-issued, matching leaf.

`SessionAbiV2::consumeTensor` accepts only same-shape f32 Add, Sub, Mul or
Div, with either a tensor or scalar RHS. It checks freshness of the output
slot, validity and sole ownership of the left input, signature, extents,
candidate, availability and FP setup before transfer. Separate handles
sharing the left input fail, including retained observations. The same
handle in both operand positions is legal: capture its data once before
moving the only owner. No external caller buffer is used as scratch.

Only the general source kit calls the existing strong tensor entry. The
actual destination pointer equals the left input pointer; the issuing
compiler must match this relation and the source site. A zero-sized map
still validates and transfers the shape under the FP guard but skips the
leaf. There is no replacement allocation or fresh-output fallback.
`strictTensor`, class layouts and public headers are unchanged.

After transfer the old handle stays invalid. A bad leaf status, corrupted
FP controls or sticky failure discards all scratch, even after a partial
write. Only success transfers storage into the result slot. Earlier
publications and observations survive, and later work is skipped on failure.

The existing `runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1` tests now cover
these checks, explicit pointer identity, moved-from lifetime, allocation and
invocation counts, reentry, FP state and effect prefixes. The doubles are
adapter tests, not arithmetic or performance evidence. Static checks only
in this scope: reviewed the diff, demangled the expected Linux LP64 export
and checked whitespace. Build, ELF verification, execution and sanitizer
results belong to the central integration run.
