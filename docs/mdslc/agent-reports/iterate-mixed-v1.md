# Mixed scalar and rank-eight decay

Base `00a72c466`. In [iterate_mixed.mdsl](../../../compiler/tests/typed_math/iterate_mixed.mdsl),
replace `// APPEND_ORACLE` with sibling `strict_oracle.h`. Region `pipeline`
uses the same source step for two independently counted stages. Expect
`28_mul1_2_sub1_3` at frontier 3 (age the rate), `2077_mul1_2_sub1_3` at
6 (decay each charge), an ordered full sum at 9 and completion at 12.
Frontier `f` is on line `17 + f`. Expected stdout: `iterate mixed passed`
and a newline.

The scalar checkpoint overwrites the first input cell before the grid
step. Grid publication and then total publication reuse that address.
The oracle checks surviving writes, owning observations after caller
storage changes, individual binary32 rounding, zero-trip bits and all
eight dynamic axes. Failures at 1, 2, 3, 6, 7 and 10 test the surviving
prefix. The empty grid still checks its count and output shape.

Source and whitespace checks only. Compilation and execution belong to
the integration run. No target qualification or timing claim.
