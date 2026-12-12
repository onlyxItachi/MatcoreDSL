# Opt-in broadcast projection: source plan and driver

`--optimization project-broadcast` selects a separate plan. It does not
modify `none` or `reuse-last-use`. The driver requires one MLIR-native
source, generated-strict, baseline shims, the scalar CPU-only installation
and the source-derived general tensor kit. Shared regions may opt in;
program mode, raw objects, extra schedules and empty plans are rejected.

The selector examines verified Program IDs, not resource names or equal
element counts. Each eligible strict f32 broadcast has one use: the RHS of
the immediately following add, subtract, multiply or divide whose LHS is
the exact shape witness. A later reference, including a comparison arm or
dimension getter, disqualifies that pair. Helpers and branches are outside
the profile. The plan binds the ordered one-based producer frontiers to
the authenticated witness and host context. The driver recomputes
`projected_broadcast_frontiers` for the source manifest. This is not a
runtime proof of the projected extents or permission to skip either guard.

Source inspection of packed attention predicts producers 9, 15 and 19.
At 11 the next map uses normalized data instead of the shape witness; at
21 the projected value is on the wrong side. Both must stay materialized.

The existing general proposal test stages a small self-contained source
with two same-signature projections. It challenges baseline/plan exchange,
substitution of either or both SSA edges, guard signature, retirement
frontier and the projected indexing map. These probes require otherwise
valid MLIR. No build, execution, timing or hosted CI in this assignment;
integration owns verification of the runtime and linked artifacts.
