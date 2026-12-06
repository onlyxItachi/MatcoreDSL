# Strict scalar expression: independent source review, 2026-12-07

Reviewed integration tree `46b44b6791cbabd78818493532ea90597c7c2b4f`.
This is a source review, **not a scalar build, execution or CI receipt**. The
upstream-lowering probe in `0173847` is not a source-to-executable test.
Earlier passing GEMV cases do not qualify these new operations.

| Boundary | Evidence and conclusion |
| --- | --- |
| Admission, Program, original witness (`db32b74`, `ba8f32c`, `b2f0b76`) | Concrete authenticated DOT/add/mul declarations produce builtin f32, not a proxy or tensor. Imported f32 and produced results share one mathematical-ID space. Rank-zero storage has a physical canonical header definition with no extent array. No source rank-zero read, host arithmetic, implicit scalar promotions, scalar literals, callback, or reassociation. The hybrid emitter also rejects unused scalar parameters; its multi-TU path refuses before historical Storage/Shape-only interface generation. |
| Native graph (`4405a99`) | Each checked scalar call takes its typed mathematical function reference, exact operands, source frontier and distinct private f32 output slot. The i32 status branches to sticky failure or the next block; only the success block loads the actual f32 SSA. An unused final result still has its own check. Parameter binding stays in source order and token/status is not a scalar value. Source-counted function references reach the bodies moved to the separate issuer; bundled unused companions are not executed source operations. |
| Checked runtime and structured issuer (`36306d1`, `8521ee2`, `b82f7bb`) | DOT checks rank and equal vector length; zero reduction issues +0 within the checked FP scope. Arithmetic uses private strong f32-returning functions, not a callback table. The output assignment follows control validation, full FP restoration and sticky-status checks. Rank-zero publication validates one f32 element before copying its bits. Ordered observation snapshots that element and owns it across mutation. The DOT lowering has one fixed f32 accumulation destination; add/mul use register SSA with no tensor allocation. |

Two independent findings changed the implementation. A valid-MLIR success
load could advertise greater alignment than the C++ float slot guarantees.
Exact source re-derivation already refused a substituted graph, but the
frontier check alone did not. `c32461d` compares the load to the upstream
default properties and rejects added discardable attributes. The other
reviewer found sparse formal parameter ordinals could pass standalone Program
and witness verification although native entry indexing requires a permutation.
`4d71f3f` enforces bounds as well as uniqueness; no frontend seal bypass was
observed in either case.

Prepared qualification gates: `6390303` adds valid-MLIR proposal falsifiers;
`82f32dd` checks three source graphs and 15 independent numerical/failure
cases, including late overlap, retained observations and FP state. `8066483`
adds a relocated producer; `46b44b6` checks per-function sanitizer intent and
actual reachable instrumentation. DOT must protect external f32 reads; its
private stack reduction may promote away. Register-only arithmetic need not
emit memory reports. Runnable gates do not establish success until run against
the specific producer. No Windows, performance or public ABI claim.
