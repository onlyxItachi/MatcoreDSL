# Lifted iteration: rank-three caller

Source fixture on `c33e7525`: [iterate_tensor.mdsl](../../../compiler/tests/typed_math/iterate_tensor.mdsl).
Replace the first include **in place** for the separate producer and split
at `// APPEND_ORACLE` as in the scalar division case. The oracle uses the
common strict helpers. Frontier `f` is on line `17 + f`. Expected sites
3, 7 and 10 share `797_mul1_1_sub3_2_add1_1_div4_5_sub1_6`. Expect
`iterate tensor passed` only after the complete caller checks.

Newton updates use a dynamic grid of initial estimates. The first output
overlaps the input by a one-cell shift and overwrites the stored target.
The next update must see the shifted input and the original scalar.
Check surviving storage and owning observations after destruction of the
result. Cases include strict rounding versus FMA and reciprocal substitution,
zero-trip NaN payloads and signed zero, masked division, empty shapes with
maximal counts, and oversized counts even at the dead third site. An
empty grid must keep the earlier observations on failure too.

Author checks: source and whitespace only. No build, execution or performance
claim. Dense admission, lowering and test registration belong to the integration
work; the fixture on this base alone does not establish support.
