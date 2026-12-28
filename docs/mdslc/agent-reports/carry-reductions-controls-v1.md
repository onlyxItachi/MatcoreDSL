# Carry reductions — source and caller controls

[Harness](../../../compiler/tests/typed_math/carry_reductions.py) against
`ec685cf1` plus the experimental issuer. Use `--driver PATH` for the full
matrix or `--install-build DIR` for relocated positive pairs.

Compare the same source under defaults and explicit carry. Only the issued
schedule, per-leaf LLVM/manifest and their aggregate stages should change.
Check the bound source sites, checked calls, strict SCF recurrence and LLVM
phi, linked entry-to-adapter-to-kernel edges, actual loader resolution and
producer instrumentation. ELF edges establish reachability, not call counts.

- Existing independent GEMV oracles: N or T alone (3), GEMM → N → overlapping
  late read → T (5,9). Unused companions must retain baseline bytes.
- New shared producer and ordinary C++ caller: contraction and ordered sums
  (3,6,7,8,12,13), four distinct carried bodies. Preserve maximum and full
  rank-three sum. Exercise partial overlap, owning observations, empty axes,
  cancellation, separate rounding, caller FP state, shape and capacity failures.
- Refuse unsupported mode combinations and otherwise executable fixed-kit
  or ineligible graphs. Never publish refused output.

The original harness contribution was source review only. Driver, suite
and performance qualification belong to integration.

## Integration falsification, 28 December 2026

A multiplication and an addition can survive while the recurrence is
wrong. For example, a loop can feed the product back instead of its sum.
The [test](../../../compiler/tests/typed_math/carry_reductions.py) now
follows the printed f32 values from loads through the add and back to
the phi and final store, in the leaf and linked math. It checks the
pinned pre-optimization LLVM spelling, not arbitrary imported IR.

Offline control: take copies of LLVM emitted by the installed Release
SDK at `d51baa81a324c35dc5de6ef97db63570fa047e2d`. Use normal GEMV,
a rank-four self-contraction, and its axis sum, before and after linking.
For each of the six bodies separately, substitute the incoming term for
the add result on the backedge, change the seed to −0, or store +0.
For the four product bodies also repeat the left load in the multiply.
`llvm-as-21 -disable-output` accepted all six originals and all 22
single mutations. At `860b0efe`, `carried_values` accepted the six
originals and rejected all 22 mutations. No mutation was issued or run.
This is a value-flow regression check, not a proof of every index,
loop bound, optimizer pass or machine instruction.
Local mutation receipt SHA-256:
`775f56827c4bf3075bc21a5a8fc00873789610d80a44ecc9029e25d2a8015241`.
