# Scalar closure: checked adapter and independent oracle

Base `fc2f171`. The private `SessionAbiV2::strictScalarMap` accepts only
ScalarSub (16), ScalarDiv (17), ScalarSqrt (18) and ScalarExp (19), with
all other signature bits zero. Tensor APIs reject these codes, even for
rank-zero resources. Only the generated-strict general kit may invoke
the existing strong v2 slot. No new kit, public runtime entry or fallback.

The slot receives a private scalar input address, separate stack result
and scalar RHS (+0 for unary). No tensor RHS, dimensions, extra pointers
or allocations. Issuance requires leaf success, intact FP controls and a
live session. ScalarExp records host-libm f32 and saves caller errno, just
like tensor Exp. All four maps use the existing strict FP scope.

General adapter tests use a strong double to check the call frame,
signed zero and subnormal inputs, profile, preserved state and no heap
allocation. Failure probes include malformed and cross-family signatures,
absent kit, unsupported candidates, callbacks, mismatched return status,
FP damage and reentry after a private write. These do not test the math.

The [independent program](../../../compiler/tests/typed_math/general_unseen_scalar.mdsl)
computes a global RMS gate, reading an immutable rank-four image, reducing
its squared pixels, calculating a scalar gain and scaling that same image.
The oracle rounds each f32 operation separately, calls host sqrtf and expf
under default controls, and compares non-NaNs bitwise. Overlapping scalar
and tensor publications test the original snapshots, late read and owning
observations. Short capacities fail at 9, 15 or 18 with the last completed
effect at 8, 13 or 16 respectively. Success completes at 20.

Source-only checks: demangled the private export, counted frontiers and
checked failure line numbers, cross-checked the twelve input cases for
intended finite and exceptional classes using a separate rounded model,
and reviewed whitespace. No builds or fixture execution here. Expected
stdout: `scalar closure passed`. Integration owner handles actual runs.
