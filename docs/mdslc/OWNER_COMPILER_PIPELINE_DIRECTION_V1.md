# Owner decision: independent semantics, selectable compiler pipelines

Status: **OWNER-APPROVED DIRECTION, 2026-12-03; execution pipeline PROPOSED.**
This reconciliation changes instructions and planning, not compiler behavior.
Audited canonical source: `457148fbc7813fa3f89f9add203e96c4cbca3f27` (PR #135).
The owner message titled “MDSLC — Owner Architectural Clarification and
Persistent Memory Reconciliation”, followed by explicit authorization to
proceed, is the decision source. It supersedes a permanent-prohibition reading
of older inspection-only restrictions. It does not retroactively change them.

## Decision and precedence

MDSLC owns mathematical WHAT and the value/resource, numerical, effect,
publication/observation, required-failure and provenance contracts. It must
retain a backend-independent semantic representation. Clang authenticates the
C++ source; it is not an alternative mathematical optimizer.

Compiler pipeline and hardware target are separate axes. The current
native/hybrid route remains. A selectable MLIR-native route may own whole-region
optimization and progressive lowering; future independent compiler integrations
may consume the same MDSLC meaning without passing through MDSLC's MLIR dialect.
Using MLIR internally in another ecosystem does not make MDSLC semantics
MLIR-dependent. No universal interchange or backend support is claimed.

Within project guidance, apply later explicit owner instructions, then this
dated architectural decision and updated AGENTS guidance, then current
implementation contracts. Historical reports, cached next-task prompts and
memory are evidence, not authority to resurrect superseded direction. This
ordering does not override system/developer instructions or silently change an
implemented runtime contract. Resolve mismatches explicitly.

**Performance is the objective. Correctness is the acceptance gate.** Do not
make every future operation, target or correctness research topic a prerequisite
for optimizing an already defined workload. A pipeline must expose useful
optimization opportunities; another verified but permanently opaque wrapper is
not the destination. Speed still requires measurement.

## Historical trace: what the restriction actually meant

Commit and PR references below are historical evidence, not new qualification.
Owner intent is attributed to the current message or explicit recorded approval;
a PR authored by the owner's account is not by itself a verbatim owner instruction.

| Checkpoint | Verified record | Scope and interpretation |
| --- | --- | --- |
| CPU beta, [PR #18](https://github.com/onlyxItachi/MatcoreDSL/pull/18), `6708b48a5647698469a9af191941bd4755adab7b` | [ADR-0009](../adr/0009-mdslc-semantic-compiler-foundation.md) | Explicit GEMM executes through the CPU runtime; recovered C++ and map/sine composition do not. The internal MLIR dialect owns compositional optimization in that pipeline, not every conceivable backend. |
| Corpus re-entry, [PR #19](https://github.com/onlyxItachi/MatcoreDSL/pull/19), `f2e501a` | [Reconciliation](CORPUS_REENTRY_RECONCILIATION_V1.md), findings and next boundary | A disconnected assembly proof and incorrect initial-C accumulation justified a bounded inspection handoff before execution. They did not establish a timeless execution ban. |
| Ordered mutating-call regions, [PR #29](https://github.com/onlyxItachi/MatcoreDSL/pull/29), `63d642d9e4eb4183acf58a4391e1c668e734b9f0`; #31/#33 | [Two GEMMs](TWO_GEMM_REGION_V1.md), [ledger](REGION_GUARD_LEDGER_V1.md), [rhs carry](TWO_GEMM_RHS_V1.md) | Inspection of two legacy mutating calls retains each check/effect frontier. It cannot be smuggled through the old single-call projection. This remains a distinct route. |
| Closed-region feasibility, [PR #35](https://github.com/onlyxItachi/MatcoreDSL/pull/35), `e53f2c6302430f574473ba1a644cc42f1169384a`; real host #37 | [Admission record](CLOSED_REGION_ADMISSION_V1.md), recorded approval following review `cd12496b054963876d4b22f07850ca0f07323fe8` | Owner approved restricted-region architecture and an inspection-only feasibility milestone. Commit `0bc6a9c` introduced `inspection_only_no_execution` for that instrument. |
| Host adapter #39, generated primitive #40, source orchestration [#42](https://github.com/onlyxItachi/MatcoreDSL/pull/42), source-to-generated connection [#48](https://github.com/onlyxItachi/MatcoreDSL/pull/48), original-host thunk #51 | [Resource decision](FOUNDATION_RESOURCE_DECISION_V1.md), [foundation checkpoint](CPU_FOUNDATION_CHECKPOINT_V1.md) | Delegated engineering chose statically compiled C++ orchestration and separately qualified kernels. This was an implementation sequence, not a requirement that orchestration forever be emitted as C++. |
| [PR #59](https://github.com/onlyxItachi/MatcoreDSL/pull/59) | Foundation checkpoint, “MLIR ownership” discussion | Already says future transformed lowering needs a legality-preserving derivation, not a weakened source-pair verifier. The permanent-ban interpretation is not supported by this record. |
| Forwarding [#78](https://github.com/onlyxItachi/MatcoreDSL/pull/78), CPU pair #79/[#80](https://github.com/onlyxItachi/MatcoreDSL/pull/80), GPU pair #85/#86 | [Derived forwarding](PUBLICATION_READ_FORWARDING_V1.md), [strict pair](STRICT_FUSED_PAIR_SOURCE_V1.md), [GPU law](GPU_STRICT_FUSED_PAIR_V1.md) | Issued/replayed plans already preserve the original witness while changing realization. They are precedent for separate derivation, not an existing whole-region MLIR execution pipeline. |

The original exact comparison has a concrete purpose: the
[adversarial admission review](agent-reports/closed-region-adversarial-review-v1.md)
constructs a structurally valid late-read hoist with adjusted dependencies and
epochs. Generic MLIR validity does not make it the authenticated source program.
That original-witness defense must survive.

## Superseded versus retained

| Interpretation or restriction | Disposition |
| --- | --- |
| Whole-region MLIR must never acquire execution authority | **SUPERSEDED as a permanent interpretation.** A separately derived, verified executable representation is authorized after qualification. |
| Every optimized module must print identically to the source witness | **REJECT for execution derivations.** Exact pairing continues to protect the original witness only. |
| Backend independence requires avoiding MLIR or hand-building generic compiler machinery | **REJECT.** Use upstream interfaces, analyses and transformations extensively in the selected pipeline. |
| Finish all correctness research before performance work | **REJECT.** Qualify the affected contract; measure within that envelope. |
| Original `inspection_only_no_execution` marker and paired verifier | **RETAIN.** The existing specimen does not become executable by relabeling it. |
| Imported IR, caller certificates or matching symbols grant execution | **REJECT/RETAIN REFUSAL.** Only authenticated compiler-issued derivations and artifacts may qualify. |
| Strict FP, aliases/lifetimes, late reads, ordered checks, current adapter's strong normal-return host publication, owning observations and sticky failure | **RETAIN.** Reordering must preserve permitted traces, including failure prefixes. No universal transactional guarantee is imposed on future external resources. |
| Existing native/hybrid/provider routes, defaults and target-specific qualification | **RETAIN.** No migration or new target authority occurs in this task. |
| Prior inspection-only specimens, SPIR-V issuer, recovered C++, map/sine and non-GEMM models | **RETAIN their present limits.** This decision does not execute them. |

## Current implementation versus intended architecture

The preliminary diagnosis is verified in code, with an important qualification:
the region witness is rich in explicit dependencies/effects but is not a ready
optimizer dialect whose authority bit can be flipped.

| Source at audited SHA | Observed responsibility |
| --- | --- |
| `compiler/lib/mlir/MatcoreClosedRegion.h:13-109` | Std-only semantic records for Read/Gemm/Publish/Observe/ShapeIf, dimensions, resources, numerical profiles and source sites. No Clang AST object in Program. **But** the header includes MLIR and mixes Program with MLIR result APIs; semantic neutrality is not complete build independence. |
| `MatcoreClosedRegion.cpp:180-224,314-408,718-873` | Manual registered `mdsl_admission` operations; ordered check/resource tokens and tensor values; inspection marker at 725 and 779; exact rebuild/print comparison at 864. No execution lowering or speculation interface. |
| `compiler/lib/frontend/ClosedRegionAdmission.cpp:1304-1333` | Frozen-source replay, entry rebinding and source/witness pairing. The seal, not serialized attributes, supplies source authority. |
| `compiler/lib/codegen/ClosedHostDerivedPlan.cpp` | Recomputes forwarding and pair eligibility in the semantic Program; immutable in-process plans bind original evidence. |
| `compiler/lib/codegen/ClosedHostEmitter.cpp:42-117,198-201` | Emits ordered C++ Session calls, branches, success checks and completion. |
| `compiler/lib/codegen/ExperimentalRegionEmitter.cpp:106-149` | Produces helper entry, source/failure mapping and checked public Result boundary. |
| `compiler/lib/codegen/ExperimentalRegionCompiler.cpp:104-207` | Compiles original frozen host and separately Sema-checked `region-helper.cpp`; verifies ownership and links an authenticated ABI thunk. |
| `compiler/lib/mlir/MatcoreOps.td`, structured/buffer/CPU/GPU issuers | Separate existing `mdsl` operations and isolated candidate routes already use upstream facilities, including DPS/effect interfaces. Do not confuse these with the private admission dialect. |
| Root `src/lowering_pipeline.cpp`, `src/transform_builder.cpp`, `src/jit_runner.cpp`, root CMake | Legacy Python/JIT uses MLIR lowering/Transform infrastructure; root build requires MLIR 18. Reuse ideas only after semantic/toolchain comparison, not wholesale adoption or transfer of execution claims. |

```text
Authenticated C++ / Clang
          |
MDSLC backend-independent semantics + immutable source/admission evidence
          |
compiler pipeline selection (not hardware selection)
          +-- existing native/hybrid: emitted C++ orchestration + candidates
          +-- proposed MLIR-native: derived executable region
          |      -> structured transforms -> buffer/vector/target lowering
          |      -> LLVM/native artifact + checked runtime interaction
          +-- future alternative compiler integration (not implemented)
```

Current hybrid and proposed MLIR routes retain their existing concrete MLIR
witness unchanged. A future independent backend must preserve authenticated
source/semantic evidence and specify its derivation; it need not depend on MLIR
merely to establish that evidence. No alternative authentication mechanism is
implemented by this decision.

Do not replace Program with another JSON optimizer or declare Matcore IR v1
the universal closed-region IR. v1 is the existing per-call capture DTO. A
bounded extraction of existing Program types/verifier from the MLIR-dependent
header/target may establish build independence without creating new semantics.

## Upstream utilization and duplication assessment

Use the pinned 21.1.8 interfaces, not an untested toolchain migration:

| Mechanism | Recommended boundary |
| --- | --- |
| [ODS/op definitions](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/docs/DefiningDialects/Operations.md), SSA, dominance/dataflow | Use upstream typing/verification and analysis for the derived graph. Program/source authentication remains MDSLC-owned; don't duplicate a generic SSA engine. The original manual witness need not be rewritten first. |
| [Side effects/speculation](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/docs/Rationale/SideEffectsAndSpeculation.md) | Model effects with interfaces and explicit dependencies. Memory read/write annotations alone do not encode sticky failure, checked allocation, FP restoration or publication-prefix semantics. Do not label checked GEMM universally pure/speculatable. |
| [Dialect Conversion](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/docs/DialectConversion.md) | Use conversion patterns, type conversion and dynamic legality; require no unlegalized semantic/effect ops at executable publication. A successful conversion proves its declared legality predicates, not full semantic equivalence automatically. |
| Tensor/Linalg, SCF/CF/Affine, Transform, Vector | Expose pure mathematical work and usable indexing/layout facts; reuse existing strict kernel derivation and parameterized schedules. Generic reduction/vector passes must not reassociate strict K or introduce FMA without permission. |
| [One-Shot Bufferize](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/docs/Bufferization.md), allocation/deallocation | Delegate SSA-based in-place/copy analysis where applicable. MDSLC supplies true alias/lifetime facts and fallible allocation/publication law. Private DPS output is not the original external destination; One-Shot alone is neither lifetime management nor a checked allocator. |
| LLVM and target dialects/backends | Retain code generation, register allocation, instruction selection and target scheduling upstream. Provenance, ABI ownership, hardware/OS legality and actual target qualification remain explicit boundary checks. |

Custom source closure/seals, alias-sensitive effect legality, runtime failure
handling and artifact ownership solve real MDSLC problems; they are not
redundant just because MLIR has verifiers. Hand-emitted orchestration and
Program-specific traversal/plan logic constrain the reuse of upstream
cross-operation transformations. That is an architectural limitation and
performance hypothesis, **not a measured overhead finding**. Exact graph replay
is useful for fixed recipes but must not become a second general optimizer or
the only possible evidence for all legal transformed graphs.

For example, a source GEMM input appears in both `check_gemm` and `gemm` in
today's witness. Replacing the semantic use classifier with MLIR `hasOneUse()`
would incorrectly reject a single-consumer pair. Use SSA/dominance machinery,
but distinguish mathematical, guard, dimension and observable uses. This is
domain-specific interpretation, not justification for another generic use-def
implementation.

[StableHLO](https://openxla.org/stablehlo/spec) is a real interchange boundary
for frameworks and compilers, including JAX/XLA workflows. It is not a promise
that MDSLC's strict reduction, aliasing, ordered publication and failure model
maps losslessly. A future adapter must specify supported semantic subsets and
refuse gaps; no vendor adapter or interchange format is implemented/frozen here.

## Bounded implementation roadmap

1. **One selectable, authenticated two-GEMM MLIR-native execution experiment.**
   Establish genuine MLIR-owned control/value flow, then structured visibility
   of the two GEMMs, preserving the original witness and current route.
   Extract existing neutral records only as necessary. A private pipeline
   selector is separate from candidate/target; `--pipeline=mlir` is illustrative,
   not a currently supported option or API decision.
2. **One measured optimization of that same region.** Reuse upstream structured
   scheduling or the already justified pair/forwarding legality, changing one
   identifiable mechanism. Compare with both existing unoptimized and existing
   optimized routes. No new math/target/library is a prerequisite. Reject a
   default-policy change without broader evidence.
3. **Broaden the winning pipeline within existing contracts.** Add admitted
   shape control/helpers/multi-source and another already qualified target only
   as separately measured/validated increments; keep unsupported requests
   explicit. Alternative compiler integrations are later independent adapters,
   not a prerequisite for step 1 and not a speculative common plugin framework.

These are dependent boundaries, not authorization to start all of them during
this reconciliation. The single next engineering boundary is step 1.

## Minimal experiment and falsifiers

Start with the existing `compiler/examples/experimental/two_gemm.mdsl`: strict
rhs-carried products, intermediate publication/observation, then a late D read.
Its deliberate later-capacity failure must retain the first published/snapshotted
result. Add the existing lhs-pair fixture
`compiler/tests/closed_driver/strict_fused_pair.mdsl` as the optimization-ready
control, without enabling fusion in the first comparison.

Scope: one selected region, single TU, Linux x64 baseline, coherent 21.1.8,
strict f32, forced generated-strict, optimization none. Dynamic/rectangular
shapes and zero/empty behavior remain; reject unsupported combinations. No new
source syntax, GPU recipe, public ABI freeze or automatic pipeline/default switch.

- **A: existing route.** Frozen host -> current C++ helper + same qualified
  strict kernel recipe. Preserve its artifacts as the control.
- **B0: diagnostic substep.** A derived `func`/`arith`/`cf` or `scf` graph owns
  ordered per-operation calls, SSA values and status branches. Thin private
  ABI shims may retain Session/Result ownership, source mapping and cleanup.
  Calling the old whole-region helper once is not success; B0 alone does not
  establish structured optimization readiness or a performance benefit.
- **B1: required milestone result.** Expose both compiler-issued GEMMs as
  structured payload in the executable derivation, inside their checked
  preparation/FP/completion boundaries. Use the same strict lowering/schedule
  as A initially, to compare pipeline ownership rather than unrelated kernels.
  Runtime may still own allocation, snapshots, publication and failure handling.
  No AST interpreter, opaque opcode-dispatch loop or duplicated math definition.

The actual lowered structured bodies must reach the owning executable artifact;
a shadow inspection module beside unrelated prebuilt kernels fails B1. Prefer
outlining verified mathematical islands into the existing isolated candidate
artifact lifecycle. Preserve the FP-scope and private-DSO boundaries: do not
inline raw arithmetic into host/thunk code across FP setup/restoration merely
because LLVM can inline it. If a private prepare/run/finalize bridge is needed,
make its checked allocation, bypass, cleanup and no-early-Value-issuance contract
explicit without freezing public ABI. Match schedule/flags/artifact realization,
not just the `generated-strict` candidate name. Each source site remains bound
even if equal bodies are deliberately deduplicated.

In the original witness, `check_gemm` produces an order token while `gemm`
produces a tensor. Actual Session GEMM can still fail during allocation,
candidate execution, FP-scope establishment or control validation. The existing
FP law restores state on normal returns and terminates if mandatory restoration
itself cannot be completed; do not invent a recoverable Result for that case.
**Do not translate “checked shape” into
“infallible pure compute”.** B must keep the whole operation's success/failure
frontier and only expose its value on success. Dead results retain required
checks; neither memory-effect annotations nor hashes discharge this obligation.

Acceptance and falsification:

1. Real source -> selected pipeline -> object -> linked executable. Inspect the
   actual reachable MLIR/LLVM body, both structured products, runtime calls and
   final ownership; no hidden C++ orchestration substitution. Bind source closure,
   entry, Program, pipeline/derivation revision, numerics, target/toolchain and
   artifact bytes. Original witness bytes/pairing remain unchanged.
2. Compare independent strict arithmetic and observable traces: noncommuting
   lhs/rhs carry, alias-sensitive late reads, earlier immutable values after
   publish, owning observations after storage mutation, dynamic/empty/K=0 and
   huge-empty representability, NaN/Inf/subnormals/signed zero, no-FMA and K-order
   discriminators, complete caller FP restoration.
3. Use deterministic competing-invalid-input/descriptor cases at each relevant
   source frontier, including second GEMM validation. Test-only allocation,
   candidate-scratch mutation and FP-control faults use the adapter's actual
   injection seams, not new production behavior or a claim the qualified CPU
   leaf ordinarily fails mid-compute. Check publication preparation and exactly
   one completion; no mandatory-restoration failure is relabeled recoverable.
   Earlier effects survive; later accesses/publications never happen. Execution-
   resource failures need an allowed completed prefix, not necessarily identical
   allocation-event counts across realizations. Never hoist later checks across
   observable effects or eagerly touch untaken/invalid resources.
4. Refuse transformed/imported witness authority, modified source/header/toolchain,
   stale pipeline/request, substituted helper/object/DSO, wrong ABI/target and
   unsupported operations. Typed dynamic legality and explicit status/effect
   dependencies must still reject order-breaking rewrites that generic MLIR
   verification accepts. A copied certificate is not an issuer.
5. Narrow differential/adversarial tests, relevant Release/Debug/sanitizer and
   installed/relocated-source tests, independent review and exact-head CI.
   Keep currently supported native/hybrid/platform paths unchanged. Do not
   manufacture coverage for unavailable hardware or skipped tests.
6. Predeclare a small A/B and B/A comparison with identical sources, shapes,
   numerical profiles, leaf schedule, observation/retention and thread policy.
   Measure end-to-end source-call latency; inspect allocation/copy/call differences
   as mechanisms, not speed claims. Include a boundary-heavy small case and a
   compute-heavy case. Retain regressions and inconclusive results. B1 may prove
   feasibility without a win; it earns no faster-default claim. Step 2 must target
   a measured cost/opportunity rather than launch more generic infrastructure.
   For that next optimization, a 2x2 control (current/MLIR route x optimization
   off/on) can separate an existing optimization's benefit from pipeline effects.

## Reconciliation evidence

See [persistent-context inventory and validation](agent-reports/owner-pipeline-reconciliation-20261203.md).
No compiler source, emitted artifact, execution authority, default behavior,
toolchain, performance result, Issue #15/#20 status or SPIR-V track changed here.

## Subsequent implementation status

The paragraphs above preserve the December 3 decision and reconciliation, not
a permanent description of implementation progress. The bounded B1 experiment
subsequently qualified in [PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140),
followed by the checked forwarding rewrite and controlled measurement in
[PR #141](https://github.com/onlyxItachi/MatcoreDSL/pull/141). The latter establishes
allocation-attempt removal, not a latency win.
Read [CURRENT_STATE](CURRENT_STATE.md) and [the execution contract](MLIR_NATIVE_REGION_V1.md)
for current canonical capabilities, restrictions and the next engineering boundary.
That execution derivation does not relabel the original witness or authorize
arbitrary imported MLIR; the owner direction and retained contracts still apply.
