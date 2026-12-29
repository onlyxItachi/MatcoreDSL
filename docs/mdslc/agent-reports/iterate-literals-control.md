# Mixed-count iteration control

Source review at `5846ae287e415582faf581bfbd237d164a8d26b2` plus the new
[fixture](../../../compiler/tests/typed_math/iterate_literals.mdsl).
Each scalar/grid pair uses the same ordered `sub2_1_mul1_3_add1_4` step.
The scalar frontiers 2, 9, 11, 13, 15 and 21 have counts 1, 3, 8, 9,
dynamic and 0 respectively; the next frontier in each pair is rank two.
Only 1, 3 and 8 should specialize under the proposed unroll policy.

The oracle checks shifted publication and reread, saved snapshots, original
seed bits, separate rounding, caller FP restoration and failures at 15, 16
and 19. Run both policies with the adjacent `strict_oracle.h`; expected
stdout is `iterate literals passed`. No builds or executions by the control
author; qualification is delegated to the integration run.
