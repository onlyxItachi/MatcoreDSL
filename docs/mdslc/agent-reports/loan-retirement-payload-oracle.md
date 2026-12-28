# Late loan plus early retirement: payload oracle

Test-only handoff on `5c62efd0`. The two existing retirement driver tests
each gain one executable, using the same [host and region](../../../compiler/tests/typed_math/retirement.mdsl)
with `--optimization none --borrow-inputs --retire-temporaries`. The base
driver rejects that combination. Integration owns the implementation and
execution, including the relocated SDK and sanitizer runs.

**Predictions, not measurements.** The f6 publication separates f1 and
f2 from their final uses. The f3 layout is read for dimensions at f10.
Only Late (f10) can borrow through the false arm of f13. Thus the mixed
full-matrix requests are f1,3,4,5,7,8,9,11,12,13,14,16. At f13 the new
selection overlaps x, observation 1, z and twice. Expect 12 allocations
and peak 5, against retirement-only 13 and 6. These count only 3,084-byte
requests during the call, including observations, not the bias, metadata,
RSS or time.

The unchanged host faults request 3 at f4, 5 at f7 and the last at f16
(now request 12). It checks first failure, location and completion prefix,
publications, surviving observations after caller overwrite, and cleanup.
Descriptor/shape failures at f8, f10 and f15 and empty cases run as before.
The [harness](../../../compiler/tests/typed_math/retirement.py) checks both
bound schedules, success-edge resets excluding f10, the f13 mask and SSA
inputs, equal arithmetic and linked private adapter paths.

Local checks: Python `-IB` syntax, `git diff --check`, a separate fixture
lifetime calculation and synthetic call-graph/parser checks (correct sample
accepted; wrong frontier, mask, operand, unreachable shims and missing leaf
rejected). No compiler build, physical execution, benchmark or qualification
claim here. Run `ctest -R '^driver\.typed_math_retirement(_installed_relocated)?$'`
from the integrated scalar build.
