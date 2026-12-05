# Executable MLIR-native schedules and private ABI shims

Status: merged in [PR #143](https://github.com/onlyxItachi/MatcoreDSL/pull/143)
at `54fafd8c049aea7e41827d9a2bb7d6795b53ac39`. No default changes.

Two independent HOW controls extend the existing source-issued two-GEMM path:

```sh
mdslc-region source.mdsl --region pipeline --pipeline mlir-native \
  --candidate generated-strict --gemm-output-tiles-peel-n 5,3 \
  --native-shims optimized -o NEW_EXECUTABLE
```

`--gemm-output-tiles M,N` and `--gemm-output-tiles-peel-n M,N` retain the existing
bounded 1..64 parameters and upstream Transform recipes. The actual typed
Tensor/Linalg function referenced by both source sites is moved into the existing
issuer, bufferized and scheduled—not replaced by an unrelated prebuilt kernel.
Increasing scalar K, positive-zero initialization, separate f32 multiply/add,
guards, numerical scopes and original effect/failure frontiers are unchanged.
Only the baseline ISA is selected; target-width SIMD is not newly authorized.
Pipeline and schedule are separate typed private choices. Unit-N requests have
distinct recipe/derivation/DSO identities even when arithmetic bytes coincide.

`--native-shims baseline|optimized` is separate from the source semantic
optimization selector and math schedule. Default is baseline. After canonical
helper-byte authentication and Clang emission, optimized removes only `optnone`
and `noinline` from the exact compiler-issued native bridge definitions and the
canonical helper-local Status boolean accessor. The existing final `-O2` uses
LLVM's optimizer. Host frontend options/macros, ordinary host definitions, the
public thunk ABI, helper entry, sanitizer attributes and runtime are untouched.
Helper definitions are internalized before host linking, including same-name
host collisions. No DSO arithmetic can be inlined across that boundary.

The final LLVM `mdsl.native_shims` inspection marker is covered by the existing
immutable final-LLVM publication binding. It is not executable import authority.
The math-instance manifest deliberately does **not** bind the shell profile:
baseline/optimized use byte-identical math/control/DSO bundles. Final executable
identity, not a kernel manifest, distinguishes shell codegen.

## Falsification and evidence

- Same-name host bridge and Status accessor retain original bodies/attributes;
  a frontend `__OPTIMIZE__` change is rejected by a fixture. Restoring only the
  permitted helper attributes reproduces every pre-final LLVM function.
- Wrong pipeline/profile, substituted final LLVM and crossed unit-N tiled/peeled
  source-instance/DSO bindings fail closed.
- Actual native/hybrid scheduled leaves match LLVM, Transform, scheduled payload
  and object instructions. Independent strict/FP, lhs/rhs alias, late failure,
  forwarding and invalidation source oracles execute through the real driver.
- Scalar sanitizer assertions are unchanged. Scheduled assertions compare the
  exact authenticated hybrid object/instrumentation and actual native DSO
  reporter reachability. Existing hybrid negative probes remain separate;
  this connection does not claim a new native raw-leaf fault-injection run.
- Relocated SDK checks cover both schedules with optimized shims, including
  forwarding, actual loader ownership and missing-kit refusal. Hosted sanitizer
  selection explicitly includes both new tests rather than silently skipping them.

The [qualification record](agent-reports/mlir-native-schedules-shims-hosted-20261206.md)
separates exact-head hosted results, hardware skips and the local provenance repair.
[Recorded timing](../performance/cpu/mlir-native-schedules-shims-20261205.md)
does not establish a speedup. Baseline/hybrid defaults, native/provider/GPU
routes, single-TU/two-GEMM admission, immutable witness and no-import contract
remain. No general fusion, ISA schedule, tuning or automatic policy is added.

The next independent optimization is the existing bounded strict lhs-chain
fusion recipe, connected to actual source-derived paired tensor SSA with its
two-frontier adapter—not a broader operation/admission campaign.
