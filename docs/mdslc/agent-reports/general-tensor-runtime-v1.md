# Strict tensor adapter: runtime scope

Base `9dfd29d2bfbf3e7f6b81f174746c072fdbabb824`. One private SessionAbiV2
entry accepts rank 1–8 dense f32 operands, scalar or equal-shape binary maps,
sqrt, all/one-axis sums, rank-ascending contiguous-axis broadcast and one-pair
contraction with a rank 1–8 output. This does not change class layout, candidate
defaults, the older strong slots, or the self-contained private helper header's
dependency set.

The spec carries operation, ranks and axes, not dimensions or authority.
The adapter validates its fields, operand presence and shapes independently;
the generated strong leaf must also match the actual frontier and signature.
No fallback or callback. Check surviving output extents before allocation even
when a removed axis is empty. Empty outputs and positive-zero reductions do
not enter the leaf. Scalar SSA uses a private stack slot. Failed invocations or
FP-control changes discard private results after restoring caller FP state;
the session retains earlier publication/observation effects and sticky failure.

The integration owner ran the two focused CTests in the shared Clang 21.1.8
Release build on 2026-12-12; the local CTest log records both passed:

- `runtime.closed_host.general_unavailable_v1` (no matching kit).
- `runtime.closed_host.general_strong_slot_test_double_v1` (link-time doubles,
  checked dynamic dimensions, malformed signatures, shape refusals including
  equal-rank broadcast, empty/overflow geometry, allocation faults, status and
  FP corruption, and earlier effects).

These checks cover adapter behavior, not generated arithmetic, the full private
DSO or installed ownership, sanitizer execution, hosted CI, or performance.
