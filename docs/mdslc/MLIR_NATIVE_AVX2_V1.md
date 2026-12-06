# Source-derived MLIR-native strict AVX2

Status: qualified in [PR #147](https://github.com/onlyxItachi/MatcoreDSL/pull/147),
canonical merge `236b1ed757b59a3da281599161f87753747ed42f`.
See the [integration ledger](agent-reports/mlir-native-math-integration-20261206.md)
for exact producer, physical/installed, hosted and skipped-test evidence.
This connects an existing qualified candidate recipe to the actual source-derived
structured outline. It does not introduce another backend or numerical profile.

```sh
mdslc-region input.mdsl --region named_entry \
  --pipeline mlir-native --candidate generated-strict-avx2 \
  --optimization none -o NEW_EXECUTABLE
```

The existing native route's Linux x64, coherent 21.1.8, scalar-stock installation,
single-TU, straight-line two-GEMM admission remains. Both carried orientations
retain their operand order. This increment accepts only baseline shims and
optimization `none`; source output tiles, forwarding, fused pairs, other ISAs,
helpers, shape control, program mode and compile-only output remain refused.
Hybrid/native/provider defaults and the original authenticated witness are unchanged.

## What is reused

Both checked sites reference the actual typed Tensor/Linalg body. The existing
outliner moves that body into One-Shot Bufferization and the existing upstream
row-contiguous M/K/N schedule. AVX2 vectorization operates across independent
columns; each output retains increasing scalar K and separate rounded f32
multiply/add. No contraction or reassociation permission is introduced.
Only the isolated arithmetic leaf/wrapper own AVX2 target attributes, never
the original host, region control or whole runtime.

The original Session validates shapes and the existing CPU/OS AVX2 predicate
before allocation and empty/zero shortcuts. Unsupported hardware fails at its
original source frontier; there is no fallback. FP establishment/restoration,
private output issuance, aliases, publication, owning observation and failure
prefixes retain their existing contracts.

A separate PIC relink kit omits only the stock AVX2 slot. Source issuance must
match the qualified stock AVX2 LLVM and **complete object** byte-for-byte under
the normal or ASan recipe before linking the private owning DSO. Source closure,
policy, derivation, ISA, numerical profile, toolchain, kit and artifact identity
are bound in the existing issuer lifecycle. The distinct source manifest is
`matcore-source-mlir-native-strict-avx2-v1`; it is not an artifact import API.

## Tests and claim boundaries

- `driver.mlir_native_avx2`: real hybrid/native executables, 129-column tails,
  no-FMA and K-order discriminators, owning snapshots and caller FP restoration,
  deliberate host symbol collisions, existing rectangular/empty/failure cases,
  exact artifact parity and refused combinations.
- `frontend.mlir_native_avx2_report`: actual issued control and unmodified
  production source-private DSO in a separate test shell. Reports after both
  Session calls prove requested/actual AVX2 selection, frontiers, one thread and
  value issuance. This is not instrumentation of each public executable.
- `driver.mlir_native_installed_relocated`: source compilation from a moved SDK,
  actual initialized library owners, and missing AVX2-kit refusal.
- Existing strict-ISA, runtime, source-authentication, ABI/package and failure
  regressions remain. Hosted direct native sanitizer discovery requires all
  eleven named tests, including the two new AVX2 tests. Discovery is not a pass;
  unsupported physical AVX2 is a recorded skip, not execution qualification.

See [implementation scope](agent-reports/mlir-native-avx2-source-increment-v1.md)
and [independent source review](agent-reports/mlir-native-avx2-independent-source-review-v1.md).
Neither successful vector lowering nor reaching an AVX2 symbol demonstrates a
speedup. Whole-region comparisons need matched sources, numerical/effect law,
actual candidate ownership and a separately registered measurement protocol.
