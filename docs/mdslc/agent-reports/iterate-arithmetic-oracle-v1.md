# Independent scalar recurrence arithmetic tests

Test-only base: `a86230555181901bbbad4d95bdb077e252f5a7a2`.
The existing build-tree and relocated
[driver tests](../../../compiler/tests/typed_math/iterate.py) now include
[two division steps](../../../compiler/tests/typed_math/iterate_division.mdsl).
Both use division followed by subtraction, but compute `s − c/s` and
`s/c − c`. The second must still use the original invariant after the
first publishes into its storage. One more checked site uses the first
body with different operands and a dead result.

The reference rounds each binary32 operation separately. In particular,
for `s=3, c=5`, the first update gives `0x3faaaaab`; multiplying by the
rounded reciprocal instead gives `0x3faaaaaa`. Cases include signed zeros,
zero-trip signaling NaN identity, subnormals, infinities, zero divisors,
caller FP restoration and the surviving publication/observation prefix
when the invariant read or any count fails. Arithmetic NaNs are compared
by classification, not by payload.

The artifact check reconstructs local operand order from each actual
LLVM loop in both `tensor.ll` and `math.ll`, checking the seed, invariant,
backedge, return and dispatch call. It also requires scalar division then
subtraction in the same reachable linked function. That instruction check
alone does not prove machine dataflow; the independent executable oracle
checks the observable result.

Local review: Python syntax passed. The updated artifact reader accepted
three previously issued, uninstrumented add/multiply bundles
(`iterate`, `iterate_unseen`, `iterate_total`). In-memory synthetic LLVM
checks accepted both intended operand orders in both module forms and
rejected 24 mutations (swapped operands, incorrect backedge or return,
reciprocal permission, disconnected call). These are reader checks only.
No compilation, executable run or CTest was performed in this test branch.
Run `driver.typed_math_iterate` and its `_installed_relocated` counterpart
on the integrated implementation.
