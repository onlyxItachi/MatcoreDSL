# Transition benchmark: ordinary C++ controls

Base: `011d0476f7fee03267088d040c3c43f91fd68cd2`. The
[client](../../../compiler/benchmarks/transition/client.h) uses public
descriptor and status types. Compile the two controls separately with Linux
x86-64 Clang 21, C++20, `-O3 -march=x86-64 -fno-fast-math -ffp-contract=off -fno-lto`.

- [D](../../../compiler/benchmarks/transition/direct.cpp) is unchecked.
  Supply valid disjoint X and Y (H×K), A (K×K), one spare row (K floats
  above one trip), and default FP controls. Empty state touches nothing;
  zero trips copy the seed bits. D may change sticky flags.
- Each row is independent under **right** multiplication. D finishes one
  row's trips before starting the next. Each trip starts at +0, traverses
  contracted indices in increasing order and updates contiguous columns
  with separate f32 multiply and add. Odd remaining counts write to Y,
  even counts to scratch. Neither a transposed A nor a matrix power has
  the required semantics. No restrict qualifier or vector ISA is assumed.
- [C](../../../compiler/benchmarks/transition/checked.cpp) snapshots X (1)
  and A (2), so views may overlap. Requested read shape precedes descriptor
  validation. The reads establish both square edge constraints. The signed
  count bound and FP scope apply at iteration (3) even on bypass. C checks
  x87 and MXCSR controls around D and terminates on failed FP restoration.
  It validates Y before comparing publication shape, publishes once (4),
  owns a fresh observation (5) and completes (6). Allocation failure at
  observation leaves publication visible. Truthful storage, lifetime and
  race freedom remain caller obligations.

C and D share arithmetic and need a separate numerical oracle. C models this
one program, not SDK dispatch, source diagnostics or allocation sequences.
Its K-element spare differs from the runtime's H×K spare. Timing C versus
an issued region therefore does not isolate checked-call overhead.

Verification here: source review against `closed_host_v1.cpp` and
`closed_fp_environment_v1.cpp`, and Git whitespace check only. Compilation,
differential checks, linked code inspection and measurement are delegated
to integration. No execution or performance claim.
