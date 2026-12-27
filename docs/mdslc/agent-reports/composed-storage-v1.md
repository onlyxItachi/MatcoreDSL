# Disjoint projection and reuse: transfer check

Base b6536f3; da887d5 carries the earlier research from c011b18 without
treating its local timing as qualification. This is one source-selected
HOW decision. No changes to the admitted Program, mathematical witness,
private adapter ABI or defaults. A separate adversarial review checked
that the projected producer and consumer are adjacent, the consumer writes
fresh, and other takes require last use of the **original** operand. A
non-adjacent projection would not satisfy that argument.

In the Release scalar test profile on Linux x86-64 (21.1.8), the focused
`frontend.mlir_native_{general,reuse}_proposal` and `driver.typed_math_reuse`
tests passed (3/3). The latter executes the combined policy on the packed
graph, the energy oracle and a separate live small-operand graph. For the
last case the source guards stay at 6 and 8, only site 10 takes a dead
lhs, a dynamic mismatch fails at the original producer, and a short
destination retains the preceding effects. Replaying a stale physical
operand at the projected consumer must fail control verification. This
evidence does not establish profitability, allocation counts, absence
of memory traffic, or eligibility of other compositions.
