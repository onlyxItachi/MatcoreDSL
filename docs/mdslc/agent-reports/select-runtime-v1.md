# Eager comparison and selection: runtime and oracle

Base `21b1d0c`. The general private strong entry is now
`__matcore_strict_tensor_v2`. Its final argument is a pointer to two
ordered, read-only arm pointers **only** for SelectCmp. Every other
invocation, including a consuming map, passes null. The private
`strictTensor` export changes with its two extra Value arguments.

SelectCmp (15) uses the axis byte for lt/le/eq/ne/gt/ge (0–5), not an
axis index. Rank 1–8, matching RHS rank, zero second axis and clear
reserved bits are mandatory. Both arms must be valid matching tensors;
all four shapes must agree on every extent, even on an empty domain.
Selection allocates fresh private storage. Empty output skips invocation
but keeps the candidate, allocation and FP checks. Consumption is refused.

The two general adapter test configurations cover malformed signatures,
missing, extraneous and invalid arms, mismatched shapes, allocation and
leaf failure, FP control damage, repeated operands and unavailable kits.
The strong double checks argument order and destination independence;
it does not evaluate the comparison.

The [independent program](../../../compiler/tests/typed_math/general_unseen_select.mdsl)
uses twelve hand-classified bit patterns including both signs of zero,
subnormals, infinities and quiet and signaling NaNs. Only not-equal accepts
unordered operands. The oracle checks selected words, all overlapping
publications and seven owning observations. At frontier 5 the map's LHS
is still needed as a selection arm; only frontier 6 can consume its LHS.
The six comparisons occur at 9, 12, 15, 18, 21 and 24, completing at 27.
A short unchosen arm fails at its read (4). Same-count shape mismatches
including an unchosen arm or empty domain fail at 9, and a short output
at 10. Both latter failures preserve the published and observed prefix
through 8.

Source checks: independently cross-checked all 12 truth masks with host
comparisons on decoded f32 inputs, counted 27 operations, demangled the
private export and reviewed whitespace. No builds or execution of the
fixture here. Expected stdout: `select oracle passed`. Build, generated
code and execution checks are assigned to the integration owner.
