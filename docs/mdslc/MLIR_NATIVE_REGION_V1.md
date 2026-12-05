# Selectable MLIR-native region experiment v1

Status: implementation candidate, not a canonical merge or performance claim.
Implements the bounded B1 experiment from the
[owner direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md). Existing default
`hybrid` execution, native/provider/GPU candidates, original witness and runtime
ABI are unchanged.

```sh
mdslc-region compiler/examples/experimental/two_gemm.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict -o NEW_EXECUTABLE
```

The experimental pipeline axis is separate from candidate/hardware selection.
It requires one authenticated straight-line region containing exactly two
strict-f32 GEMMs, native Linux x64, the coherent 21.1.8 tuple and stock scalar
schedule. Dynamic shapes, lhs/rhs carry, ordered publication/owning observation,
alias-sensitive late reads and checked failures retain their current meanings.
No automatic fallback is allowed. Shape control, source helpers, other numerical
profiles, source tile requests, program mode and `-c` are deliberately refused.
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
These are bounded local results; complete regression, sanitizer, installed and
hosted qualification remain separate gates in the integration record.

Performance protocol:
[baseline and controlled forwarding comparison](../../compiler/benchmarks/mlir_native/README.md).
No timing result is claimed by this document. The next dependent work is to
measure this source path and use the observed costs to select one transformation,
not to broaden mathematical/target coverage before measuring.
