# Projected strict map chains: tensor issuer

Based on `8f7459c6`. This change to `GeneralTensor.cpp` needs the matching
private projected-pair, full-sum and axis-sum signatures and source planner.
The planner owns the source binding, sole-use proof, prefix and ordered
guards. The session must validate the projected extents and the fresh
destination. A leaf signature is not evidence of those checks.

The first tensor-SSA binary map indexes the original smaller RHS directly.
Each following map uses the preceding rounded scalar twice. The existing
two-to-eight operation recipe still ends in a self-map or strict sum.
There is no separate broadcast in the outline. Sink-first upstream Linalg
fusion must preserve exactly the RHS slice of the **input** map, not a
slice of the output or loop list. For example, summing axis 1 of rank 4
uses x indices `(d0,d3,d1,d2)`; a rank-2 RHS starting at axis 1 must use
`(d3,d1)`. One-Shot must yield two read descriptors of their own ranks and
the checked output, with no intermediate allocation or copy.

SCF checks that slice against the actual x load, including which descriptor
dimensions may supply loop bounds. The existing strict arithmetic, fill and
effect checks remain. LLVM uses independent descriptor widths. A projected
rank-1 offset can be invariant in the innermost loop, so the projected RHS
check follows its specific selected induction variables and stride fields
in the pre-optimization identity-memref lowering. A different upstream form
can cause refusal. This is not a general LLVM address-equivalence proof.

Issuer review only: inspected the installed 21.1.8 interfaces and a prior
dense mapped-sum LLVM leaf; `git diff --check` was clean. No build, test,
timing or CI run by this agent. Integration should cover projections with
and without the reduction IV, noncommuting first operands, empty and
maximal prefixes, wrong-IV and wrong-stride mutations, and existing dense
and single-projection controls.
