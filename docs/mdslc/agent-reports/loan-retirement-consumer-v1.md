# Combined loans and retirement: shared caller controls

Test-only change against `5c62efd02`. The [loan harness](../../../compiler/tests/typed_math/borrow_inputs.py)
adds one shared frame library to each run: fuse-map-sum, mapped input order,
input loans and temporary retirement. The build-tree and relocated SDK runs
request the two lifetime flags in opposite orders. Each links the existing
independently compiled caller, including shifted overlapping inputs, strict
folds, retained observations and ordered failures.

Expected read:last-use pairs are `1:4,2:4,8:12,9:12,10:12,13:16`. Expected
success:owner resets are `6:4,12:5,14:11,16:14,18:12`. The previous frame
must survive the f6 write as a snapshot; column totals remain live through
the f16 fold. Check both bound lists, LLVM success-block PHIs, MLIR and LLVM
call order and linked reset ownership. Relative to loans alone, source, math
LLVM, leaf manifests and non-reset calls must agree; control and binding
identities must differ.

Reject either repeated flag after composition, unsupported reuse, a lone
loan with no private tensor left to retire, and a read spanning a scalar
publication. No rejected request may publish its output or private bundle.

Author checks: Python syntax via `python3 -IB` and `compile()`, plus
`git diff --check`. No failures in those checks. Integration must run
`driver.typed_math_borrow_inputs` and its `_installed_relocated` counterpart
with the production change. No compiler, executable, sanitizer, allocation
or timing result is claimed here.
