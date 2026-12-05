# MLIR-native strict pair: private outline-to-issuer connection

Base: `c50c0952d4ff605c1898f9ad4981cb9bd24c959c`. This is an internal
issuer seam, not a source-execution or performance qualification.

The public built-in issuer constructs its fixed four-tensor function exactly
as before. A separate private `RegionStrictFusedOutlineV1::lower` accepts a
module owned by its sole friend, `MlirNativeRegion`. It consumes the actual
transferred function: a missing body, wrong context or nonmatching structured
graph fails without rebuilding the built-in primitive. The built-in semantic
fixture and manifest still describe **only the private arithmetic recipe**;
neither authenticates a source program or confers execution authority.

Both paths verify the structured graph, then apply the same pinned upstream
row-4 tile-and-fuse Transform to a clone of that graph. One-Shot maps the
single panel to caller-owned storage. The same verified bufferized graph
feeds the existing LLVM lowering, strict arithmetic/ABI checks and pinned
complete normal/ASan LLVM fingerprint. No new fusion eligibility, FP
permission, ISA, dispatch, allocation or default is introduced.

Static checks: `git diff --check` passed. Against the base, byte comparisons
confirmed the recipe and reference IR, structured builder/arithmetic/workspace
checks, Transform application, LLVM verifier, and final lowering/manifest
body are unchanged. **No build, artifact comparison, CTest, execution or
timing was run in this lane.** Integration must compare old and new emitted
artifacts (including sanitized and normal), connect the moved body to the
authenticated checked graph and private DSO, and exercise the source guard,
numerical and failure oracles before claiming native fused execution.
