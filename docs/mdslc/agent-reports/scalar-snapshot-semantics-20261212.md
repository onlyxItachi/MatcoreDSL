# Scalar snapshot admission and witness — 2026-12-12

Base `d4be1ad7e840075ffaaabbf8f8eb77b57860010d`. Source and semantic
slice only. The one new canonical overload is
`float read(tensor_view<float,0>) noexcept`. Its argument is external
rank-zero f32 storage, not an implicit scalar, a one-dimensional vector or
an immutable tensor handle.

`ReadScalar` requires one resource, no extents or mathematical operands
and a new scalar value ID. Ordinary tensor `Read` still excludes rank zero.
`mdsl_admission.read_scalar` consumes the current order and bound resource,
and produces f32 and the next order token. Its epoch, source site and
checked-failure frontier survive even if the value is dead. Copying the
object representation without FP evaluation is required, not proved by
admission; it does not tighten the NaN payload contract of arithmetic.

Added source, neutral and witness cases for old/late values across a
publication, a dead read, malformed rank, conversion, user redeclaration,
forged ordering and obligations. A type-correct stale substitution or removal
of an unused read must still fail exact pairing.

Static checks: both header branches agree on all 37 declarations and Clang
annotation names; the previous 36 declarations and prior operation ordinals
are unchanged. Both neutral verification and witness construction cover all
13 operation kinds. `git diff --check` passed. No build, CTest or CI was run
on this lane. Integration must cover `frontend.experimental_region_admission`,
`ir.closed_region_program`, `mlir.closed_region_semantics`, checked runtime and
source-to-executable behavior including aliases, exceptional bits, FP state,
failure prefixes and artifact ownership. No execution authority is issued here.
