# Grid transport and the value of a terminal reward

Source-only consumer based on `50bcc6429a52fadacb144ffe3e2eb2de9ca9122e`.
The region-writing skill informed the producer/caller split, strict arithmetic
and failure checks; the proposed whole-state steps go beyond its pointwise lift.

The [producer](../../../compiler/tests/typed_math/iterate_contract_user.mdsl)
models independent populations on a rectangular grid [row, group, column].
Each transition matrix is indexed [origin, destination]. Push mass along
rows then columns, publish and observe the forecast, read a terminal reward,
then propagate expected values back along columns then rows. With the
forecast itself as reward, the score at a starting cell is the expected
forecast density at the endpoint of a second walk.

| Site | Step | Contraction | Rank-3 signature |
| --- | --- | --- | ---: |
| 4 | Forward rows | Y, state; axes 0,0 | 131870 |
| 5 | Forward columns | state, X; axes 2,0 | 16909086 |
| 9 | Backward columns | state, X; axes 2,1 | 4311876382 |
| 10 | Backward rows | Y, state; axes 1,0 | 4295099166 |
| 14 | Unused alternate trial | other, initial; axes 0,0 | 131870 |

The [caller](../../../compiler/tests/typed_math/iterate_contract_user.cpp)
uses a full previous-grid copy at every reference step. For a unit pulse
at column 0 the two-step biased ring gives [9,6,1,0,0]/16 forward and
[9,0,0,1,6]/16 backward. A stale seed gives only one step. An increasing
in-place backward sweep gives 9/32 at column 4 instead of 6/16; a decreasing
sweep leaks into column 1. The separate row discriminator expects +0
instead of a fused −2⁻⁴⁶, 1 instead of a reversed sum's 0, and a surviving
minimum subnormal under the region's strict environment.

Publishing the forecast overwrites both matrices. Only the late reward
read sees the new contents, with an optional one-cell shift. Scores
overwrite most of the forecast. Check the entire backing, original input,
caller FP state and both owning observations after result destruction and
buffer mutation. The 75 calls comprise 10 success cases including zero-trip
bit identity and huge counts on empty grids, 48 shape failures (including
competing invalid counts), 10 count failures, 4 access failures and 3
short reads. Check the source line, completed frontier and effect prefix.

[Harness](../../../compiler/tests/typed_math/iterate_contract_user.py):
`exercise(driver, root, sdk, sanitized)` requests baseline MLIR-native,
generated-strict, optimization none. Standalone appends the caller;
relocated SDK links a separate C++20 object to a shared region.
Author checks: Python AST, source/site review, independent arithmetic and
ring mutation spot checks, staged whitespace. No build, execution, installed
SDK check, performance measurement or qualification here. Integration owns
registration, artifact inspection and execution.
