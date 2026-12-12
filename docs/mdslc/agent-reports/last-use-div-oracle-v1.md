# Last-use division: one signature, three destination relations

The [independent program](../../../compiler/tests/typed_math/general_unseen_div.mdsl)
uses only strict binary f32 division on dynamic rank-four tensors. For
`--optimization reuse-last-use` the expected sites are:

| Frontier | Expression | Issued signature | Reason |
|---:|---|---|---|
| 3 | x / x | `263172` | x is live at 5; both input positions are read-only. |
| 5 | x / y | `263172_lhs` | Last use of x; y is a distinct snapshot, even for identical caller views. |
| 7 | ratio / ratio | `263172_self` | Both operand positions read the same old element. |

Without the optimization all three sites must be fresh. The oracle checks
ordinary, exceptional and subnormal results bitwise except NaN sign/payload.
Self-division is checked by classification, not a second division: finite
nonzero inputs give one; zero, infinity and NaN give NaN. The noncommutative
quotient uses a separately rounded scalar f32 division of original inputs.
Publication at 4 overlaps the input ranges. The caller also checks guards,
rounding mode, exception flags and the entire completed prefix.

The wrong-shape cases exchange unequal trailing extents without changing
the element count, including when the count is zero. They must fail at 5
with only publication 4 retained. Short final capacity fails at 8 with
publications 4 and 6 retained. Success completes at 9. Expected stdout:
`division oracle passed`.

Static review only: checked source lines, frontier numbering and whitespace.
No builds or executions in this scope; the integration owner registers the
program and checks actual artifacts and behavior.
