# Axis maximum, host exp and packed Attention Residuals: runtime scope

Base `b1e31dfca29d2b271051fadf4efe88188eb82005`. This change covers the
checked runtime, its adapter tests and the independent packed example.
Frontend, source issuance, object imports and integration tests are separate.

## Runtime

- Full maximum produces a scalar; axis maximum removes one axis of a tensor
  of rank at least two. The strict fold uses increasing indices and the
  [maximumf](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/include/mlir/Dialect/Arith/IR/ArithOps.td)
  law (NaN propagation, positive zero wins a signed-zero tie). A zero-length
  reduction produces negative infinity in every surviving cell without a
  leaf call. The surviving shape is checked before allocation. Sums and
  contractions keep positive zero.
- Only the Exp signature reports `host_libm_f32`; the host's f32 exponential
  is not a promise of universal correct rounding or cross-libm bitwise
  equality. Retain the existing FP scope. A separate lifetime guard restores
  the caller's errno even on a rejected result, because a real
  [expf range error](https://man7.org/linux/man-pages/man3/exp.3.html) can
  modify it. Ordinary math has no new numerical permission.

## Packed workload

[Moonshot's report](https://arxiv.org/pdf/2603.15031#page=5), equations
(2)–(6) and figure 2, and the [official pseudocode](https://github.com/MoonshotAI/Attention-Residuals#overview)
define the inter-block aggregation. The caller packs the embedding and
completed block representations, plus the current partial sum when present,
as `[S,B,T,D]`. At the first position in a block the partial sum is absent.
The example uses positive S and D, a caller-derived exactly representable
f32 width, explicit per-channel RMS gain, and epsilon 1e-5. These are
fixture choices, not claims about trained parameters.

[The program](../../../compiler/examples/experimental/attention_residuals.mdsl)
normalizes keys along D, contracts with a learned-query input, computes a
max-shifted softmax along S, and uses those weights with the **original**
values. Broadcasting weights to the history then reducing S retains matched
batch and token axes; a general contraction over S alone would duplicate
those axes. The oracle instead computes one token at a time, with explicit
f32 rounding points and the same requested host expf. This is one packed
aggregation, not dynamic stack construction, the full layer, an online merge,
training, or a performance claim.

## Checks prepared

The two existing general adapter tests now exercise empty identities,
malformed signatures, absent slots, profile separation and a test leaf that
changes errno, FP status or controls. The example includes eight invocations:
non-square, singleton depth, uniform weights, extreme shifted scores,
non-finite inputs, zero token count, a query-shape failure and a late
capacity failure. It checks overlapping publication, result ownership and
FP/errno preservation. Expected stdout: `packed attention residuals passed`.
Only source review and whitespace checks were performed by this agent;
the integration owner runs builds and execution centrally.
