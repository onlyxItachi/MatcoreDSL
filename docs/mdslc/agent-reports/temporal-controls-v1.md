# Temporal benchmark: independent C++ controls

Scope: [checked.cpp](../../../compiler/benchmarks/temporal/checked.cpp) and
[direct.cpp](../../../compiler/benchmarks/temporal/direct.cpp), based on
`015670bfe0c775645fb20e7da3ecee280f875df0`. Build as separate C++20 TUs with
Linux x86-64 Clang 21, `-march=x86-64 -O3 -fno-fast-math -ffp-contract=off -fno-lto`.

- D takes disjoint contiguous buffers, a count and a scalar offset. It
  traverses the elements once, rounding a square and then an addition to
  binary32 in each of four dependent steps. The caller supplies nearest-even,
  masked, gradual-underflow FP. D can set sticky flags. It measures neither
  checked-call latency nor a region's publication/observation semantics.
- C snapshots X (1), allocates a private result for nonempty work and
  calls D in one FP scope (2), publishes to Y (3), owns a fresh snapshot
  of Y (4), then completes (5). Exact or shifted X/Y overlap is allowed.
  An allocation failure during observation leaves the publication intact.
  Even empty calls check FP and output access. C checks x87 and MXCSR
  controls around D and terminates on failed caller-state restoration.

Source review against `closed_host_v1.cpp`: the requested read shape wins
over X descriptor errors; Y descriptor errors precede publication shape
mismatch. A zero axis skips products, not the per-axis signed range check.
As with the SDK, buffer lifetime, truthful storage and race freedom are
caller obligations. C uses its own vectors and shared observation, not
the SDK's allocation sequence, source diagnostics or candidate machinery.
C and D share arithmetic and therefore need an independent numerical oracle.

Validation here is source review only. The integration owner supplies the
shared client header and runs compilation, differential checks, artifact
inspection and any measurements. No runtime or performance result claimed.
