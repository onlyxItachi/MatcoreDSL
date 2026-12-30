# Independent broadcast-reduction consumer

Test-only handoff on `f27eace0`. The [driver harness](../../../compiler/tests/typed_math/bridge.py)
uses a dynamic rank-three [producer](../../../compiler/tests/typed_math/bridge.mdsl)
and [ordinary C++ oracle](../../../compiler/tests/typed_math/bridge.cpp). Run with
`--driver` for a combined executable or `--install-build` and the usual
`MDSLC_TEST_CXX` for separately linked libraries from the relocated SDK.
Registration and execution belong to integration. The base lacks the policy.

Each mode checks materialized, bridged, bridged with loans and bridged with
loans plus retirement. The installed variants request input-order traversal.
Expect the fold alone at 9; map guards 4,5,7,8; bridge and projection 6;
loans 1:9,2:9 when requested. In the mixed case expect resets 9:3,10:9,13:12.
Bias and the late read stay owned. The latter sees the shifted publication
inside X before a second overlapping write. Both observations must survive
caller overwrite and Result destruction. Competing failures at 1,2,3,4,6,10,
12 and 13 require the exact prefix, source site, unchanged guards and prior
observation if any. Refusals include a changed shape witness, operand
reversal, an intervening observation and later shape uses of either the
pre-broadcast map or grid.

Static checks only: Python import, source-coordinate inspection, separate
binary32 arithmetic reconstruction and whitespace check. For 2×5×7 inputs,
swapping X/Y or indexing bias as [d,t] instead of [t,d] each changes all
14 outputs. The cancellation control yields 0 forward versus 1 backward.
No build, C++ execution, SDK install, measurement or qualification here.
