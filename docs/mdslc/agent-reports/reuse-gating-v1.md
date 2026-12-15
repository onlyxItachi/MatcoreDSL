# Last-use map selection and source liveness

This change adds an explicit `--optimization reuse-last-use` selector to
`mdslc-region`, including its shared producer route. The driver requires
one MLIR-native, generated-strict, baseline, CPU-only invocation. It derives
the general tensor kit from authenticated source; the option does not move
ordinary low-rank add/multiply programs to that kit. Programs, hybrid
emission, compile-only requests, alternate schedules, and combinations with
other optimizations remain outside this route.

The private plan binds the source-ordered list of eligible frontiers and
rechecks it against the original immutable evidence. A strict binary map
may consume its lhs only if neither a later operand nor a deferred read
dimension needs it. Shape control and helpers disqualify the region.
A repeated operand at the same map is not a later use. No eligible site
means refusal. The source-pattern manifest includes the selection and
frontiers for inspection; it cannot grant execution authority. This proof
does not discharge runtime ownership, shape or failure obligations.

`compiler/tests/typed_math/reuse.py` covers option and liveness refusals,
ordinary versus consuming sites with the same original specification,
rank-five residuals, and a separate C++ caller for the rank-four MSE
producer. The caller checks failed publication, overlapping views, special
values and an empty extent. I checked Python syntax and the focused Git diff.
Builds, execution, and sanitizer qualification belong to central integration;
no independent execution or performance result is claimed here.
