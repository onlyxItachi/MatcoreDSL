# Beta scalar iteration: Program and paired inspection witness

Base `2a687a016108e407d172d42736ef14584dd9098b`. Scope: closed Program,
its verifier, the original inspection witness and their synthetic unit tests.
See [three levels of intent](../THREE_LEVEL_INTENT_V1.md).

Each top-level `Iterate` consumes a literal in [0, INT64_MAX] or a Shape
parameter (range check required at the operation), an f32 seed and an f32
invariant. It yields one f32 result. The step is verified even for zero
trips and unused results. Local IDs 1 and 2 denote previous state and
invariant; 1–8 strict add/multiply definitions start at 3. The verifier
uses fresh scalar bindings and requires all definitions and the previous
state to contribute to the yield. An unused invariant is permitted. Neither
captures nor local exports, branches, helpers or effects inside the step
are allowed. Call and definition are main-file sites; body and yield sites
are bounded by the definition. Source authentication still requires Clang.

The private `mdsl_admission.iterate` has one ordered check and no storage
epoch change. Its isolated region binds state then invariant and contains
only pure step operations and the f32 yield. Witness verification reconstructs
local IDs from actual SSA and reuses the step verifier. Exact rebuilding
and pairing remain mandatory: a different well-typed count, binding, body
or source is not the original witness. The inspection marker is unchanged.

The tests exercise count limits, local dominance, live use, malformed fields,
zero-trip checks, repeated calls, retained epochs, parse/print and witness
mutations. `git diff --check` passed locally. No build, executable test or
timing was run by this agent; the integration owner coordinates
`ir.closed_region_program` and `mlir.closed_region_semantics` under the
workstation lock. This slice alone grants no source, artifact or execution
authority and makes no qualification or performance claim.
