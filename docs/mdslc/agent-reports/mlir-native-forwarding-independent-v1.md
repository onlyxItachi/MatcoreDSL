# Independent checks: versioned read forwarding on the two-GEMM CFG

Implementation reviewed: `6dbb8be`. The baseline did not establish faster
orchestration or a forwarding speedup; no timings are inferred from these
correctness and allocation tests.

The source-authorized rewrite must keep the read at its original frontier.
Its operands are the real requested extents, resource, successful published
immutable value, output slot and Session. A typed CFG walk checks the exact
frontier and dominance of that value before the existing checked runtime read.
Any intervening publication replaces the current binding, even to another
descriptor; no pointer inequality is treated as disjointness.

- `tests/mlir_native/forward.mdsl` has exactly two strict GEMMs. It publishes
  C, observes it, rereads C at frontier 6, and then reads D at frontier 7.
  Its public host independently requires first C = [19,22;43,50], final
  [44,19;100,43], and owning observations unchanged by host mutation. A
  requested shape mismatch or overflowing extent must fail at 6 before a
  competing bad D capacity; a valid request lets the D error win at 7.
- The companion `invalidate.mdsl` adds a publication through a distinct
  Clobber parameter before rereading C. With identical descriptor data,
  one-element-offset overlap, or disjoint storage, the read must always be
  ordinary. Exact and partial overlap require distinct final matrices
  [4,1;8,3] and [2,19;6,2]; none of these physical overwrites may change
  the already-owned first observation. The four success/failure modes run
  against all three storage relationships, with write bounds checked.
- All four pipeline/optimization combinations run each independent public
  oracle. On the native route the runner inspects the actual checked
  operations, entry-to-adapter linkage, private DSO and unchanged strict
  arithmetic; under an instrumented producer it also checks reachable
  sanitizer reports. A separate relocated-SDK test runs the real forwarded
  source and verifies the initialized owners.
- A diagnostic-only proposal changes the version argument of the sole
  forwarded read to a different dominating Value, same MLIR type and 2x2
  shape. Upstream MLIR must accept it and the source-aware verifier must
  specifically reject that stale immutable value.
- The fault harness separately issues native/none and native/forwarded
  control and strict LLVM against the TESTING adapter. Observers at f6/f7
  measure how many actual allocation attempts belong to the late read.
  Each realization sweeps its own success-path allocation count; failure
  tests check exact source sites, ordered shim calls, surviving effects and
  owned observations. Forwarded f6 must have zero attempts, and the
  measured total reduction must equal the original f6 count. No equivalence
  of the nth allocation failure across realizations is assumed.

These are executable acceptance checks, not a recorded pass. See the exact
integration qualification receipt for actual runs and measured counts.
