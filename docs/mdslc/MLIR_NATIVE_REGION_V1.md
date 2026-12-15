# Selectable MLIR-native region experiment v1

Scope: historical B1 implementation, merged through PR #140 and PR #141
at `4b349ca636582e5cce81a1f163c199a576da1c0a`; no demonstrated latency win.
Implements the bounded B1 experiment from the
[owner direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md). Existing default
`hybrid` execution, native/provider/GPU candidates, original witness and runtime
ABI are unchanged.

```sh
mdslc-region compiler/examples/experimental/two_gemm.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict -o NEW_EXECUTABLE
```

For the subsequent executable graph and installed library envelopes see
[general tensor execution](GENERAL_TENSOR_EXECUTION_V1.md) and the
[SDK contract](REGION_SHARED_SDK_V1.md). This page describes the original
specimen and its specific qualification, not a universal admission rule.

The experimental pipeline axis is separate from candidate/hardware selection.
B1 required one authenticated straight-line region containing exactly two
strict-f32 GEMMs, native Linux x64, the coherent 21.1.8 tuple and stock scalar
schedule. Dynamic shapes, lhs/rhs carry, ordered publication/owning observation,
alias-sensitive late reads and checked failures retain their current meanings.
No automatic fallback is allowed. Shape control, source helpers, other numerical
profiles, program mode and `-c` are deliberately refused. The additive
[schedule/shim connection](MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1.md) admits explicit
baseline output-tiled/peeled requests from that scalar installation; it does
not change the original scalar default or its historical qualification.
The separate [forced AVX2 connection](MLIR_NATIVE_AVX2_V1.md) transports that
same authenticated body through the existing strict row-contiguous candidate
recipe. It has its own qualification and hardware gates; pipeline selection
does not itself enable an ISA or change numerical permissions.
This is not a public API/ABI stability commitment.

## Actual execution path

1. Clang authenticates source and the unchanged exact admission witness. The
   frontend-neutral Program remains semantic authority.
2. A private immutable `MlirNativeRegion` derives `func`/`cf` control and opaque
   immutable-value SSA handles. Every checked action branches on success before
   issuing the value. Required calls, failure exits and one completion are
   checked against original source frontiers; upstream validity alone is not
   sufficient.
3. Both GEMM sites have typed function operands referencing the actual strict
   Tensor/Linalg body. Equal dynamic bodies share one outline, not one source
   frontier. Verified outlining moves that very function into One-Shot and the
   existing scalar strict lowering; it does not rebuild unrelated kernel IR.
4. The existing source-time relink kit (without a stock baseline leaf) receives
   this issued object. The new source-bound private DSO keeps its checked
   Session and isolated arithmetic ownership. MLIR control lowers through
   upstream conversions/LLVM translation and links into the private Clang ABI
   shell before authenticated host-thunk isolation.
5. Existing artifact verification and no-clobber publication bind source closure,
   pipeline, plan, structured/control/kernel IR, toolchain, object, DSO and final
   executable. Diagnostic proposals/manifests never become executable imports.

The thin C++ shell owns stack handles, argument adaptation, source diagnostics
and Result retirement; it contains no replacement C++ region sequence. Runtime
Session still owns checked allocation, descriptor validation, FP setup and
restoration, value issuance, publication, observations and sticky failure.
The generated arithmetic body executes inside those existing scopes.

The separately requested `--optimization publication-read-forwarding` now uses
an upstream MLIR call-rewrite pattern on this executable graph. Its permission
comes from the existing source-bound derived plan; actual CFG operands,
publication success dominance and latest all-MAY-alias resource version are
independently checked before and after rewriting. The pattern adds the issued
immutable published Value to the checked read ABI; requested dimensions,
descriptor validation, frontier, output owner and failure branch remain. Every
intervening publication invalidates the prior binding, even through a different
descriptor. Observations remain owning snapshots. This uses upstream
[walk-based rewriting](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/include/mlir/Transforms/WalkPatternRewriteDriver.h)
without generic folding/DCE and does not transform the original witness.
`none` remains the default. The separately requested
[source-derived strict pair](MLIR_NATIVE_STRICT_PAIR_V1.md) connects the existing
bounded pair law and upstream row-panel recipe to the actual two structured
bodies. That document records its separate qualification status; no general
fusion or transformed-witness authority follows.

This establishes real MLIR control plus schedulable structured mathematical
islands, **not** a fully exposed whole-region tensor DAG. Generic cross-GEMM
fusion, storage elision, zero-copy and provider-to-generated equivalence do not
follow. An opaque Value handle is not a tensor data pointer or noalias proof.

## Evidence and limits

Focused Release checks initially passed 3/3: diagnostic valid-MLIR mutations
and artifact/issuer binding negatives; actual MLIR CFG with test-only adapter
allocation/candidate/FP faults; real source-to-executable differential controls.
The ordinary source tests include both carry directions (22 storage cases each),
strict arithmetic/FP cases, generated-code reachability and byte-identical stock
versus source-issued scalar LLVM/object computation. Independent inspection:
[issuer](agent-reports/mlir-native-b1-issuer-v1.md),
[adversarial review](agent-reports/mlir-native-b1-independent-v1.md).
Those initial focused results are historical, not the final qualification.
The reconciled forwarding producer `e17c015` subsequently passed the complete
local Release suite, 362/362 with no skips, including relocated SDK execution.
Both final engineering heads passed 26/26 hosted checks. Direct native execution
ran in scalar Linux x64 Release and assertion-enabled Debug+ASan/UBSan; plain
Debug, Windows and ARM are regression scopes, not native-route execution.
See the [hosted qualification](agent-reports/mlir-native-hosted-qualification-20261205.md)
for exact heads/checkouts, normal merge trees and hardware-dependent skips.

Performance protocol:
[baseline and controlled forwarding comparison](../../compiler/benchmarks/mlir_native/README.md).
The [measurements](../performance/cpu/mlir-native-two-gemm-v1.md) retain the
baseline and four-way negative/inconclusive results. Actual checked execution
proved the repeated read's allocation attempts fell from 2 to 0, preserving
tested effect/failure prefixes; **no latency speedup is established**.
The [integration ledger](agent-reports/mlir-native-integration-20261205.md) retains
the earlier failures/in-progress records and final qualification separately.
Historical measurements keep their original producers; merging their source
does not create new performance receipts for a later checkpoint.
