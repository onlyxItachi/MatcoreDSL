# Forced native AVX2: source-only candidate

Unqualified stack on `c4826e1`. This increment adds only Linux x64,
single-TU/straight-line strict two-GEMM `--pipeline mlir-native --candidate
generated-strict-avx2 --optimization none`, baseline ABI shims, no source
tiles. It retains the native route's existing scalar-stock configuration
requirement. No default, hybrid realization, runtime guard, public ABI,
numerical permission, relaxed reduction or CPU discovery was changed.

The private outliner still moves the actual function consumed by both checked
applications. Its existing row-contiguous M/K/N Transform and AVX2 refinement
vectorize independent N, never reorder K. Only the leaf owns AVX2 attributes.
The frozen Session shell uses the exact forced candidate: original shape checks
precede its existing processor/OS-state predicate, which precedes allocation
and empty/zero shortcuts. A failed predicate cannot fall back or issue a Value.

The source-only PIC relink kit omits exactly the AVX2 slot; the other kits keep
their old slots. Installed driver identities also pin the stock AVX2 LLVM and
complete object digests after its existing ISA artifact checker. Source-time
compilation uses the existing normal `-O3 -ffp-contract=off` recipe (ASan
adds `-g -fsanitize=address`); the stock object itself is already DSO-linkable.
Mismatching bytes refuse execution. Reproducibility under both build profiles
is a qualification gate, not assumed; do not weaken an executable section,
relocation or owning DSO check to force a match.

Registered controls:

- `driver.mlir_native_avx2`: matched hybrid/native production executables,
  independent 129-column no-FMA/K-order/tail oracle, same-name host collisions,
  retained publications/observations, exact caller FP state, preexisting
  strict rectangular/empty/exceptional/failure corpus, target-bound object
  equality and unsupported combinations.
- `frontend.mlir_native_avx2_report`: separate test shell and actual issued
  control, linked against the unmodified production source-private DSO. Capture
  checked Session reports after both GEMMs; verify actual AVX2, one thread and
  value issuance, or the original first unavailable frontier/no invocation.
  Static reachability of a wrapper in a multi-candidate switch is not proof
  of selection. The probe independently refuses crossed candidate, DSO, shim
  profile and schedule without granting the test shell production authority.
- `driver.mlir_native_installed_relocated`: compile from a moved SDK, check
  real initialized owners and outcomes, refuse a missing AVX2-only kit. The
  build-tree stock capability test classifies physical availability only; its
  artifact never supplies installed compilation inputs. Existing strict-ISA
  raw CPUID/XCR0, ASan wide-access, no-FMA and late-failure tests still apply.

This worktree ran only source inspection, Python CLI loading and whitespace
checks. No configure, compiler build, compiled test, sanitizer, physical
execution, timing or performance claim. The integration owner handles those
gates after the pair experiment.

Independent review found the Debug ASan/UBSan workflow still selected only
the nine pre-AVX2 native tests. Its explicit selector now adds
`frontend.mlir_native_avx2_report` and `driver.mlir_native_avx2`, with an
exact discovery count of eleven. All nine earlier names remain; both new tests
retain CTest's hardware-unavailable skip (77). This is a workflow correction,
not a local or hosted sanitizer result.
