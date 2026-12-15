# Rank-two view execution controls — 2026-12-12

Test sources `4f47fcc`. The mixed region uses interleaved shape, Storage
and view parameters. First overwrites X, Late reads at offset +1, and Out
writes at −1. The original immutable X is still used. Of 14 calls, three
expect success (overlap, disjoint, huge empty), eleven expect failure at
read f5 or publication f7, retaining one publication and observation through
f4. The test checks raw f32 results, caller FP state, guard precedence,
source lines, neighbor bytes and observations after mutation. Both build
and relocated tests check this graph, its absolute matrix shim arguments
and the dense artifact closure.

The build-tree control uses a body eligible for both forwarding and strict
pair fusion with Storage. Each request must actually issue its bridge.
Substituting a used or unused view requires two ordinary baseline GEMMs and
must reject both optimizations, tiles, peeled tiles, AVX2, optimized shims
and hybrid. A relaxed first product must also be refused. All 15 refusals
require the intended diagnostic, clean sanitizer output and no published
executable or bundle.

Source checks only: Python AST and scoped `git diff --cached --check` passed.
Independent f32 arithmetic gave [5, 14] for the pair, and [−4, −12] versus
[−2, −6] for the first two overlapping versus stale products. No builds,
generated executable, installed run or CI in this lane. Integration owns
`driver.typed_math_view2` and `driver.typed_math_view2_installed_relocated`.
