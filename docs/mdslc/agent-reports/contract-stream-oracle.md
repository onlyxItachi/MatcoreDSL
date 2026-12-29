# Station bank: independent strict contraction caller

Fixture based on `2ef3cc63`; no compiler or runtime changes. Use the sources
in `compiler/tests/typed_math/` with `contract_stream_user.h` and
`strict_oracle.h` beside them. Compile `contract_stream_user.mdsl` with
`mdslc-region --region pipeline --pipeline mlir-native --candidate generated-strict`
and the schedule under test. Append the caller `contract_stream_user.cpp`
after the producer for one executable, or issue the producer alone with
`--shared-region` and separately link the caller using C++20, strict FP and
contraction off. Expected stdout: `contract stream oracle passed` plus newline.

| Site | Meaning | Baseline private signature |
| --- | --- | --- |
| 3 | [K,R] × [B,K,C] over axes 0,1 → [R,B,C] | `0x010003020A` |
| 7 | Iterate a left ring transfer over station rows | `0x010002031E` |
| 9 | Iterate a right channel response over the last axis | `0x000102031E` |

The reference folds each dot from +0 with separately rounded products and
adds in increasing K. Three sparse controls isolate cancellation, accidental
FMA and subnormal loss at each site. Other cases cover odd widths, zero K
with nonempty output, empty states, parity and zero trips. Publication 5
overwrites an earlier ring snapshot's **source** and can change the response
read at 8. Publication 10 starts one float later. The caller checks the
backing storage, independently held observations, failure location and
surviving effects, including shape versus count failures after observation 6.

Agent checks: inspected source lines, signatures and runtime guard order;
Git whitespace check. No compilation, execution, benchmarking or hosted
validation here. Driver wiring, schedule evidence and execution are separate
integration work. This caller does not detect a schedule fallback by itself.
