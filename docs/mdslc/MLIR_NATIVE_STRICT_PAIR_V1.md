# Source-derived MLIR-native strict pair

Status: implementation candidate, not yet qualified or merged. Local execution,
independent final review and exact-head hosted qualification remain gates.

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
