# Native source-derived strict two-GEMM pair

Implementation handoff based on `c50c0952d4ff605c1898f9ad4981cb9bd24c959c`.
The scope is the existing eligible adjacent pure strict lhs chain only. The
native issuer first checks the unfused source/CFG with both typed mathematical
references. The compound rewrite requires the actual first-success block
argument to have its unique use as the second lhs, and the third original
Read to dominate the first. It clones both actual fills/matmuls with upstream
`IRMapping`, connects the first tensor result to the second lhs and creates the
private C tensor destination. The checked compound function operand identifies
that four-tensor body; it moves into the separately verified fixed row-panel
issuer. No imported/prebuilt replacement body is selected.

The compound call passes the two original frontier numbers, session, original
A/B/D handles and E's owner to `Session::gemmStrictFusedPair`. The existing
adapter owns both capability/extent/FP guard retirements and its checked
workspace and completion contract. The C stack slot and C success branch
are removed; no C value is exposed and E is issued only on success. Actual
CFG/source checks cover the plan's read IDs and dominance, both frontiers,
ordered failure successors, exact E owner, unaffected operations and final
completion. Original admission witness, source FP permissions, defaults,
other candidates/targets, and all original visible effects remain separate.
There is no combination with single-GEMM tile/peel scheduling.

`compiler/tests/mlir_native/fused_proposal_test.cpp` checks the typed body
binding and isolated body equivalence, unchanged witness, five valid-MLIR
falsifiers (wrong f2, noncommuting inputs, E owner, E success edge, and C
tensor dependency), rejection of an observed intermediate, and refusal of
combined single-output tiling. Lane-local validation: static diff inspection
and `git diff --check`. No build, execution or performance was run by this
lane; integration owns those results.
