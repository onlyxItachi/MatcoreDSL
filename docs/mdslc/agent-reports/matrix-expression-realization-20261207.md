# Strict matrix expression realization — source review, 2026-12-07

Authored lane on base `4a15ee5`: shared issuer `ace6aff`, checked runtime and
private kit `df914cb`, tests `c8200d4`. Source-only handoff; no configure,
build, execution, installed relocation, hosted check or performance measurement.

Three entries in the existing ranked recipe inventory describe matrix + f32,
matrix × matrix (pointwise), and SUM. The scalar RHS remains a by-value f32.
Inputs/outputs of the actual Linalg island retain rank two. The reduction
bufferizer uses the requested SUM recipe, not a rank-to-recipe default. Before
conversion to CFG, the shared loop check requires two zero-based increasing
loops, last axis fastest, expected arithmetic and ordered operand SSA, exact
input coordinates and caller-owned destination. It expects one input load for
VS, two for VV, and three loads for SUM (input, inner and final accumulator
loads); the accumulator is one fixed rank-zero f32, initialized to +0.

The checked adapter uses the existing dense M2 descriptor and private output
Value, validates both axes before allocation or bypass, refuses a missing
matrix slot even when empty, and writes the out-value only after FP restoration.
Only the separate matrix source kit imports the three new strong symbols.
Its projected closure is 16 adapter imports, 30 issued definitions, and 116
stages including all prior companions; neither closure arithmetic nor a
companion definition demonstrates a source operation executed.

Registered tests (not run here): `generated_cpu.strict_matrix_candidate`,
`runtime.closed_host.matrix_unavailable_v1`, and
`runtime.closed_host.matrix_strong_slot_test_doubles_v1`. The former mutates
both Linalg indexing and actual post-lowering SCF operands/loads. The latter
tests deliberately use doubles, not generated leaves: equal-count and empty
axis mismatches, a 2×3 ordered-fold discriminator (row-major 3; column-major
4), allocation faults, scalar result ownership and FP corruption. Source
binding, actual execution, ELF ownership and cross-kit refusal require the
separate integrated source tests and exact-head gates.
