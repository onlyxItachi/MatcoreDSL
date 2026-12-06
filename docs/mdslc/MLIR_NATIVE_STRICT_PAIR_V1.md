# Source-derived MLIR-native strict pair

Status: source-derived pair qualified and merged in [PR #145](https://github.com/onlyxItachi/MatcoreDSL/pull/145)
at `14707859ed98a14cfb0393daeae0d1f7bc5e8d99`; private-output facts subsequently
qualified in [PR #146](https://github.com/onlyxItachi/MatcoreDSL/pull/146) at
`2e1e48f1235dea430d863b1ebf283745210bb0d2`.
The [integration ledger](agent-reports/mlir-native-math-integration-20261206.md)
records exact heads, hosted checks and merge compositions. Retained local
checkpoints below describe their original producers, not newer qualification.

This increment connects the already qualified [strict pair law](STRICT_FUSED_PAIR_SOURCE_V1.md)
and row-panel Transform recipe to the actual executable
[MLIR-native region](MLIR_NATIVE_REGION_V1.md). It is not a new fusion legality
policy, automatic selection, numerical permission, public ABI or GPU recipe.

## Selected route

```sh
mdslc-region input.mdsl --region named_entry \
  --pipeline mlir-native --candidate generated-strict \
  --optimization strict-fused-pair -o program
```

The existing hybrid route, `none` optimization and default shim profile remain
unchanged. `--native-shims optimized` may separately select the private bridge
optimization. Source output-tile requests cannot combine with this fixed pair
recipe. Native issuance still requires the coherent 21.1.8 Linux x64 scalar
installation, one admitted straight-line region, exactly two strict-f32 GEMMs,
and the existing eligible adjacent lhs chain `C=A*B; E=C*D`.

Inputs must be immutable dominating Read values. C must have no retained other
use, including publication, observation, dimensions or a control-arm use.
The unchanged source-derived plan decides eligibility; generic MLIR verification
alone does not authorize fusion. Ineligible native requests fail rather than
silently executing unfused or importing arbitrary IR. Helpers, shape control,
program mode, rhs-chain fusion and general DAG fusion remain outside this route.

## Real arithmetic visibility and ownership

1. Admit and freeze the original C++ closure and frontend-neutral Program.
   Preserve the original exact paired witness and its inspection-only marker.
2. Build the original two checked calls in executable MLIR. Verify their source
   frontiers, success edges, operand identities and private output owners.
3. Use actual SSA references and dominance to establish the adjacent private
   chain. Clone the two referenced strict Fill/Matmul bodies with upstream
   `IRMapping`, connecting the first tensor result to the second lhs. Introduce
   only C's logical `tensor.empty`; it is not a physical allocation decision.
4. Replace the checked sites with one compound checked call carrying both source
   frontiers. Remove C's external Value slot; E is exposed only on success.
   Independently verify the resulting CFG against the original Program and plan.
5. Move the actual reachable four-tensor pair function into the existing private
   issuer. Apply the same upstream Transform tiling/fusion and One-Shot
   Bufferization recipe. Its checked allocation callback maps the certified
   row panel to runtime-owned workspace; it does not invent an unchecked heap.
6. Lower with the existing strict LLVM recipe. Link its actual object into a
   source-private owning candidate DSO with a separate pair-slot relink kit.
   This kit omits the stock pair, retaining all unrelated candidate definitions.
   The typed checked reference is consumed only by this compiler-owned route.
7. Lower control through upstream Func/CF/Arith-to-LLVM conversion and the thin
   private Session ABI shell. No old whole-region C++ helper substitutes for the
   MLIR control graph, and no unused tensor graph stands beside a stock pair.

The source manifest has its own `matcore-source-mlir-native-fused-pair-v1`
schema/binding domain. It binds source closure, selected entry, derivation,
numerical/optimization request, target/toolchain, kit, runtime and every actual
structured/scheduled/bufferized/LLVM/object artifact. The final compilation seal
also binds host/helper identities and final LLVM bytes. These are inspection
records, not imported-artifact constructors or independent execution authority.

## Failure and numerical law

Reuse `Session::gemmStrictFusedPair`, not a new runtime implementation. Retire
f1's descriptor, full logical intermediate extent, candidate and FP checks first;
then f2's checks and fallible private output/panel preparation. Both FP scopes
remain. There is one shared CPU leaf invocation owned by f2, not two fictitious
invocations. A successful guard retirement is not intermediate materialization.

E issuance follows successful execution and FP restoration. Earlier publication
and owning observations remain valid on any later recoverable failure. Mandatory
FP restoration failure retains the existing terminate law; it is not converted
to a recoverable Result. Qualified CPU leaf execution introduces no new ordinary
mid-compute failure. The generated graph retains checked completion exactly once
on the successful path and no later source access after failure.

Each output keeps increasing scalar reduction order, positive-zero initialization,
separate f32 multiply/add and the rounded f32 intermediate. The row-panel schedule
may interleave independent output work; it cannot reassociate the matrix chain.
Full logical intermediate bounds, huge-empty behavior and zero-K consumer work
remain governed by the existing adapter. Distinct descriptors never imply disjoint
storage. Read snapshots, publication preparation and owning observations are unchanged.

## Acceptance evidence to retain

- `frontend.mlir_native_fused_proposal`: transported body identity, immutable
  witness, upstream-valid frontier/input/owner/SSA mutations, and real compiler
  refusal of stock/unfused/stale instances or substituted final LLVM.
- `frontend.mlir_native_fused_faults`: actual issued control/leaf with the
  test-only adapter, numbered allocation failures, both FP capture failures,
  callback refusal, exact original source locations and retained effect prefix.
  This is not evidence about arbitrary imported IR or optimized production shims.
- `driver.mlir_native_fused`: five actual source executables, independent strict
  arithmetic/FP/failure oracles, matched stock/source pair LLVM and object
  text/relocations, and public-entry-to-local-wrapper reachability.
- `driver.mlir_native_installed_relocated`: relocated SDK issuance/execution,
  actual initialized DSO owners and missing pair-kit refusal while independent
  scalar issuance still works.
- Existing runtime/pair, native/hybrid, source-authentication and installation
  regressions; Debug, sanitizer and supported-platform hosted checks. A skipped
  physical target is not qualified by shared compiler code.

Timing must use a separate identical-source 2x2 hybrid/native × unfused/fused
comparison. C cannot be observed in the fused fixture; retain a different explicit
prefix publication/owning observation and final publication/observation in all
four variants. Do not pool with earlier observable-C forwarding/shim experiments.
Recipe use, less intermediate storage and passing tests are not latency claims.

## PR #148 qualified: interchange both bufferized contractions

Merged at `b00caf568d1753368729cbc519b77dac17d50399` after all 26 exact-head
checks succeeded; the tested and actual merged whole trees match. See the
[integration ledger](agent-reports/mlir-native-math-integration-20261206.md).

[PR #148](https://github.com/onlyxItachi/MatcoreDSL/pull/148) changes the
private baseline x64 pair recipe, not source eligibility. The native issuer
still starts from the two actual source-bound contractions. The existing outer
Transform tiles/fuses the four-row tensor panel; One-Shot Bufferization binds
the panel to checked workspace. Only then does a **second** upstream Transform
generalize both `linalg.matmul` operations and interchange their iterators by
`[0,2,1]`. The stock and source-derived CPU pair use the same inner recipe.
An independent whole-module comparison checks both resulting `linalg.generic`
maps, scalar bodies, buffers, fills and producer-before-consumer order.

The issuer manifest names `both_postbuffer_generalize_mkn_v1` and records
`outer_tensor_transform_sha256`, `pre_inner_bufferized_sha256` and
`postbuffer_inner_transform_sha256`. The scheduled tensor and final bufferized
payloads have separate hashes. The Transform sidecar records the two programs
in order; it is not a single program applied across bufferization or authority
to import either one.

The producer visits panel row/K/output column; the consumer visits panel
row/N/output column **after** the producer finishes the panel. This keeps
each output's increasing K or N, +0 seed, separate f32 multiply/add and
rounded intermediate. Both source/FP frontiers, full logical C extent, private
E/panel aligned data facts (22/29 only), failure prefixes and E issuance are
unchanged. This is not an AVX2-plus-pair mode or a GPU schedule change.
The combined producer passed its own qualification. Its separately registered
[complete fused/unfused comparison](../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md)
qualified a larger-cell improvement, not an isolated schedule benefit; the
old/new schedule comparison remained inconclusive. No default changes.

## Retained local checkpoint

Clean producer `387b65cb1e0111def6b6904a31cd09f74c38b38f`, coherent 21.1.8
Release on Linux x64, OpenBLAS disabled: focused candidate/proposal/fault/public
driver tests passed 4/4 (53.42 s), then the complete standalone suite passed
**367/367, no skips** (1896.31 s). The full suite includes installed/relocated
source execution, baseline native schedules/shims, existing pair and runtime
oracles, raw-leaf ASan controls, and frontend/package/ABI regressions. This is
not a local fully instrumented compiler build or new GPU execution claim.

Logs retained under the campaign's `build-fusion` directory:

- `qualification-first-pair.log`: SHA-256
  `4632dbf1e3289dedd1fe83e6761c0c9ad966aa956d5335500a2f3f12bb59dc49`.
- `qualification-387b65c-all.log`: SHA-256
  `2fd6d4db5e0429b80f84641fc05d9effadbc5c387d357c47aa7aad52a61a86a8`.

The first build exposed a pinned-MLIR builder API mismatch; replacing the unsupported
static constructor with `OpBuilder::create<ConstantIndexOp>` produced this clean
checkpoint. No acceptance assertion was weakened. Later documentation and canonical
merge reconciliation do not change the qualified compiler/test/workflow sources.
The original build and measured artifacts are retained, not rebuilt in place.

The [controlled four-way comparison](../performance/cpu/mlir-native-strict-pair-20261205.md)
found **higher fused whole-region latency** for the larger shape in both pipelines;
the smaller shape was inconclusive. Independent [pre-build source review](agent-reports/mlir-native-pair-prebuild-review-v1.md)
and [receipt/binary reconstruction](agent-reports/mlir-native-pair-timing-independent-review-v1.md)
describe their exact scopes. Exposing the existing private-buffer disjointness to
LLVM is a separate subsequent experiment, not a result or implementation in this
checkpoint. Defaults and automatic selection remain unchanged.

## Subsequently qualified private-output facts

The follow-up issuer verifies the complete raw LLVM graph first, then transfers
the existing private E/workspace disjoint-range contract to **only** their
aligned data arguments 22/29 as LLVM `noalias`. It verifies the resulting graph
again and binds `aligned_E22_workspace29_noalias_v1` into the issuer manifest.
Both builtin and source-derived pairs use this same path. Input-input aliases,
shared allocated bases for disjoint windows and nullable unused empty data stay
legal; descriptor identity is not a storage proof. No argument receives inferred
nonnull, alignment, dereferenceability or descriptor-level disjointness.

Adversarial tests reject stale raw graphs, wrong fields/attributes, wrapper-call
attributes and escaped metadata accesses. Normal and ASan execution exercise
shared input descriptors and one backing allocation with disjoint writable
windows and canaries. The private runtime contract and guards are unchanged.
See [independent contract review](agent-reports/strict-pair-private-output-alias-review-v1.md)
and [controlled result](../performance/cpu/mlir-native-pair-private-outputs-20261206.md):
both actual linked reductions lose their per-term stores, but no latency win
qualified. This follow-up passed its own regression and hosted gates in #146;
the earlier checkpoint's green results were not substituted for its modified issuer.
