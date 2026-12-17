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

Source review only in this worktree; no build, driver, test execution or
performance measurement. Execution and qualification belong to integration.
