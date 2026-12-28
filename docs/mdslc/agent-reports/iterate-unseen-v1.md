# Independent Beta iteration case: cubic damping

Base `ec1623e0`. Designed from the public source contract and test examples,
without reading the code generator or runtime implementation. Stage
[`iterate_unseen.mdsl`](../../../compiler/tests/typed_math/iterate_unseen.mdsl)
by replacing its single `// APPEND_ORACLE` line with sibling `strict_oracle.h`.
The resulting single TU needs region `pipeline`, no input files or arguments.
Expected stdout: `iterate unseen passed` followed by a newline.

The region measures signal energy, takes explicit Euler steps for a cubic
damping law, and scales the original vector by the resulting gain. Ordinary
C++ models each binary32 operation with a separate volatile rounding point.
Cases cover dynamic 0/1/2/multiple steps, signed zero and NaN payload at zero,
empty input, subnormal gain, ordered reduction and a no-FMA discriminator.
The largest valid count is nine in this fixture. A high-bit count must fail
before stepping, after energy publication and observation. A short seed
must win even against that count. Overlapping destinations, an aliased late
seed, short outputs and post-call storage clobbering test surviving writes,
failure sites and owning snapshots.

Static checks only: staged marker and source lines for frontiers 5, 7, 8
and 11 checked against the fixture; `git diff --cached --check` for whitespace.
Compilation and execution belong to the integration lane. No result or
performance claim.
