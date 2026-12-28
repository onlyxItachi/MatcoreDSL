# Lifted iterate: rank sweep

Base: `fe7478acc7a93505180a47d4edd54637274dcf5b`. Consumer test only.

[The generator](../../../compiler/tests/typed_math/iterate_ranks.py) issues one
source executable per invocation. One region covers ranks 1–8 with every
extent greater than one. Rank two reads a `Storage` seed, publishes an
increment through an overlapping `tensor_view`, then decrements the **original**
seed and publishes through `Storage`. The two observations must differ at
positive counts. Rebinding either step to the other's same-rank recipe or
reading back the first publication changes the result.

The ordinary C++ oracle checks 0, 1 and 5 steps, every coordinate and extent,
zero-trip signed zero and NaN payload, destination guards, completion, effect
counts, and caller FP state. Nine expected recipes go to the existing artifact
checker; the two matrix sites are frontiers 6 and 9. The final observation
is frontier 35 and completion is 36.

Validation here: Python in-memory syntax check passed. No driver invocation,
C++ compilation, execution or artifact inspection in this lane. The integration
owner wires the runner and checks retired step symbols `8increase` and
`8decrease`; runtime and installed-SDK evidence belong to that run.
