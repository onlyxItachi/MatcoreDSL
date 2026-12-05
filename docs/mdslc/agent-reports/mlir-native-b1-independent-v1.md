# Independent review: is the selectable two-GEMM route B1?

**Bounded finding:** yes for the locally inspected Linux x64 scalar baseline:
the compiled public source entry uses an MLIR-owned checked CFG, and the
structured GEMM referenced at its two source sites is the one actually
lowered into the checked adapter's private ELF. The noncommuting, alias and
failure-prefix oracles executed through both selected public pipelines. This
does not qualify a new default, a new target, unrestricted transforms, or a
speed claim. Issuer reviewed at `8e200cc9a30f517d2ab00fdaf609a5c8d3470712`;
the initial local test used the integration worktree, including uncommitted
driver/CMake/test changes. See the final integration qualification separately.

## Why the structured function is not a shadow

- Each source GEMM uses a typed SSA function operand referencing the actual
  tensor function. In the example, frontier 3 consumes A/B, frontier 7
  consumes late D and successful C in that order. Each success successor gains
  the result handle; each failure edge exits before the next source frontier.
  The emitted control has nine guarded operations and one completion at the
  end of the success chain. The C++ shell owns Session, ABI records, failure
  locations and cleanup; it does not execute the old C++ region schedule.
- The compiler's source-aware CFG walk checks the actual operations and
  branches. During projection the two function operands resolve to the same
  strict body; it is **moved** from that module and then One-Shot-bufferized
  and lowered. The normal scalar issuer is not independently called to create
  another executable kernel for these sites. Deduplication is a property of
  these two equal dynamic mathematical bodies, not of their frontiers.
- Issued math is compiled into a fresh, source-specific DSO against the
  pinned archive that lacks the baseline leaf. The final source executable
  needs this unique candidate, not stock. Disassembly shows a direct-call /
  tail-jump path from the public function to the checked Session GEMM import
  and, inside that DSO, from its owning definition to the local strict C
  wrapper. The disassembler check is static reachability, not a per-PC trace;
  the public executable and source arithmetic oracles are separate evidence.
- The island is available to structured scheduling, but the checked calls
  still exchange opaque immutable ownership handles. No generic cross-GEMM
  tensor fusion, zero-copy intermediate, or cross-call alias proof follows.

## Discriminators

`compiler/tests/mlir_native/proposal_test.cpp` submits upstream-valid mutated
proposals to the diagnostic verifier only. It changes the fill seed, points
one site at another same-signature mathematical function, reverses the second
product's inputs, performs the first observation before publication, and
inverts the checked success predicate. It checks the four typed frontier
diagnostics separately from whole-graph replay, and keeps the original
authenticated witness unchanged. A second test layer exercises the actual
compiler binding refusal for a stale pipeline, missing B1 seal, stock candidate
DSO, and independently re-admitted identical source. All five graph and four
binding mutations passed in the 2026-12-05 Release rerun.

`compiler/tests/mlir_native/fault_test.cpp` compiled the actual issued control
LLVM, issued leaf LLVM and emitted thin shell against the separately compiled
TESTING adapter. Only that shell was instrumented: it configured the adapter
hooks and recorded each real shim entry. It did not enter the production
driver/artifact-publication path. The Release test passed all 17 actual
numbered allocation failures, scratch-mutation and FP-control faults at each
of the two GEMMs, a second-publication preparation failure, and an ordinary
success using the emitted leaf. Checks cover attempted operation kinds and
frontiers (including completion count), caller FP environment, error source
location, exact destination contents and ownership of earlier observations.
The artificial candidate faults do not imply that the real CPU leaf ordinarily
fails mid-computation. No mandatory FP-restoration failure was converted to
a recoverable error. The probe was subsequently tightened to record that the
callback actually changed FP controls and assert that fact outside Session's
exception-to-error boundary; the three-test receipt below predates that
test-only assertion refinement.

`compiler/tests/mlir_native/run.py` independently checks the source fixtures'
own outputs before performing A/B comparison; two matching failures cannot
pass. The first local Release receipt (parent-operated build/test, artifact
and log read back by the reviewer) reported:

| Source | Both public executables |
| --- | --- |
| example | exact two output matrices; separate late-capacity invocation retained first publication/observation |
| lhs storage conformance | 4,885 checks, 0 failures, 22 cases |
| rhs storage conformance | 4,903 checks, 0 failures, 22 cases |
| strict pair | 659 checks, 0 failures, 22 cases, including strict K order, no FMA, full FP restoration and huge-empty guards |

For that run all four fresh leaf objects and the stock object were byte
identical, SHA-256 `07a18b41182f864d2ddbf9332f7c476d02406290c7df4e14dec3cd4286eb95a4`.
The scalar leaf LLVM SHA-256 was
`171063e15ecf94bffdb881f9c7fb93db412731244cf07c74610abfe969ffc540`.
The four source-specific DSO identities differed. The example's structured
module / control LLVM SHA-256 were
`96db6c6304922a8a84e9ee4792f8c14d66204579f8169f43006691dda64c26f9` /
`b8b8225a35733b7f73915d51a5912008ea6ba0c6e1fa36d8a74bb8fde17a5860`.
Initial runner receipt SHA-256:
`38bfc89565b6fa1ec41d1bf384df91ab79c9b996935732ff87c8fbc4af90897a`.
Updated three-test Release run: proposal 7.67 s; faults 2.53 s; execution
44.51 s, including the deferred-source-helper refusal. The runner receipt
SHA-256 was `894d62110fb6408db42ba32d1d327f2e31da93b8dddc8240ffe376005d08631d`.
These are evidence bytes, never execution/import authority.

## Installed/relocated control

`driver.mlir_native_installed_relocated` stages the already-built package in
an exclusive private DESTDIR and renames that SDK before compiling a separate
consumer-source copy. It requires independent expected success and late
capacity failure from both public executables, as well as equivalent traces.
It checks that the source-private manifest binds the relocated headers, relink
kit, exports, stock adapter and canonical Runtime; the final ELF and initialized
glibc loader paths must name the expected owning libraries. Temporarily moving
only the test-owned SDK's relink archive must stop B1 compilation despite the
presence of the producer build. The test restores that archive and rechecks
input/artifact bytes. This test does not relocate or declare portable the
already-issued executable and private bundle, delete the producer, or attest
runtime integrity against a hostile loader. Registration is not a pass: its
result must be recorded by the integration qualification run.
