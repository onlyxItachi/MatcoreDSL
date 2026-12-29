# Dense iteration: success-edge lifetime proposals

Base `9a2d60e73469342f518be534ab240adc3d83f8f8`. The
[typed proposal test](../../../compiler/tests/typed_math/iterate_proposal_test.cpp)
uses the existing [Newton fixture](../../../compiler/tests/typed_math/iterate_tensor.mdsl).
The three calls share a body but bind distinct direct counts `n`, `k` and
`last`. For generated-strict, optimization none and default traversal,
the requested private handle retirements are:

- `3:1`: release the seed after the first successful iteration call.
- `4:3`: release its result after successful publication.
- `7:6`: release the late read after the second successful iteration call.

The second published value is still needed by the final checked call at
f10, even though that result is unused. Releasing a handle does not imply
that its backing storage is unshared or freed.

The test requires distinct standard and retirement issuances with identical
math LLVM, separate proposal acceptance and an unchanged source pairing.
Borrowing, combined borrowing and retirement, alternate traversal with
retirement and unroll with retirement must still fail.

Seven mutated copies must pass generic MLIR verification but fail source
frontier checks: missing or duplicate reset; reset before the success split
or delayed past publication; reset of the still-live first result; f10
reuse of the retired late read; and substitution of `k` for `last`. The
stale read must fail at retirement, not only at the later consumer.

Source inspection and `git diff --check` only. No build or tests run here;
`frontend.mlir_native_iterate_proposal` needs the companion compiler change.
No execution, allocation or performance claim.
