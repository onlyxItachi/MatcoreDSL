# B1 issuer: isolated strict GEMM and source-ordered control

Implementation on the owner-direction branch based on `b427d799`. This is a
compiler pipeline experiment, not a new target, default, installed public ABI
or extension of the source language. The native authenticated Program and its
exact paired admission witness are unchanged.

* An immutable source-bound issuer builds an executable `func`/`cf` graph for
  a straight-line region with exactly two strict GEMMs. Each checked
  application consumes a typed SSA function reference to the same
  closed-issuer tensor body (positive-zero fill, then `linalg.matmul`).
  Reads/GEMMs yield nullable opaque handles: the success successor issues the
  nonnull immutable Value; failure goes directly to a common return. Effects,
  unsigned dimensions, input order and completion are checked against the
  authenticated source by a separate typed CFG walk before outlining.
* Both actual GEMM references must resolve to that body. The outliner moves
  the body out of this graph, verifies it, and runs the existing isolated
  destination One-Shot/strict scalar-MNK pipeline on **that body**. It rewrites
  the checked applies to the specific private bridge only while issuing the
  isolated leaf; the driver binds that leaf's object into its source-private
  DSO. No submitted graph, manifest, function pointer or matched symbol name
  can select a replacement implementation.
* The thin Sema-checked C++ shell owns stack Value slots, Session, original
  physical failure mapping and Result. The linked MLIR-derived LLVM function
  owns sequencing and success edges. The existing Session adapter continues
  to own validation, candidate/FP scope, fallible allocation, empty/zero-K
  bypass, late reads, snapshot/publication, cleanup and mandatory restoration.
  No arithmetic is inlined through host FP setup/restore. The frozen host and
  checked ABI thunk/private symbolic ownership/pinned source closure retain
  their separate existing responsibilities.
* The issuer is limited to native Linux x64, the baseline scalar build schedule,
  strict f32 and explicit generated-strict; it does not admit shape branches
  or source Value helpers. The original hybrid route remains the default.

Local Release evidence (coherent 21.1.8, 2026-12-05): the source-driver
`two_gemm.mdsl` smoke returned `22 28 49 64 -> 120 156 49 64`; the deliberate
late invalid-capacity case retained the first publication and observation.
The actual source-issued scalar LLVM SHA-256
`171063e15ecf94bffdb881f9c7fb93db412731244cf07c74610abfe969ffc540` and object
`07a18b41182f864d2ddbf9332f7c476d02406290c7df4e14dec3cd4286eb95a4`
matched the build's stock `strict-normal.ll/.o` byte-for-byte. The executable's
dynamic dependency table named its issued private candidate rather than the
stock candidate. Both Release `frontend.mlir_native_proposal` and
`driver.mlir_native_execution` passed (2/2, 47.08 s). Their scope includes
well-typed invalid proposals, independent observable/strict source results
and the real leaf/control artifact path; see the tests for individual cases.
These checks alone do not establish a speedup, sanitizer/installed coverage,
hosted CI, broader platform support, or release qualification.
