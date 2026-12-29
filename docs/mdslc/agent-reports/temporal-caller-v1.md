# Four-step temporal study: consumer

Base `015670bf`. The [caller](../../../compiler/benchmarks/temporal/consumer.cpp)
checks N/F (explicit maps), L/R (literal/runtime count) and C (checked C++)
against separately rounded binary32 results computed step by step in binary64.
It checks exact and shifted overlaps, competing descriptor errors, source
frontiers, guarded storage, owning observations and FP restoration. D is a
disjoint leaf only: default FP controls, sticky arithmetic flags permitted,
no checked result or observation. It is not an interchangeable SDK call.

Trial zero warms each arm at one eighth length. The twelve measured rows
time successful disjoint calls only. A separate schedule check verified
all 36 arm/position combinations and all 30 within-row directed adjacencies
once per six-row half; the second half reverses row order only.

An independent JS `Math.fround` calculation reproduced the expected FNV-1a
digests `b30415dd2f6eafe6` (408 elements) and `bd1af463eaae8616` (101840).
With offset -0.5, input bits `3f64feac` give `bec79300` after four strict
steps versus `bec79301` with contraction. Source checks only here; the
integration owner handles compilation, execution and timing.
