# Scalar map-chain caller

Base: `501c82e823cb91b402f15fff7534b3b1857a6e6c`. Test-only changes.
[Driver](../../../compiler/tests/typed_math/scalar_chain.py) exercises both
explicit `none` and `fuse-map-chain --retire-temporaries`. With
`--install-build` one ordinary caller object links separately to the two
issued shared regions from the relocated SDK.

- Rank-three snapshots X and Y overlap. At f5–7 the update is
  `x + ((y - x) * gain)`, with separate f32 rounding. The chosen cancellation
  case gives +0 versus −2⁻⁴⁶ from a contracted multiply-add.
- f10 samples the newly published estimate through a rank-zero descriptor.
  At f11–13 and f16–20 the same sampled scalar centers and divides the
  change. Publication at f14 overwrites its backing cell. The axis fold must
  still add [2²⁴, 1, 1] in order in the designated column. Other cases cover
  signed zero, subnormal, NaN, infinity, empty outputs and empty reductions.
- The independent caller checks owning observations, FP restoration and
  failure prefixes at f5, f10 and f21. Driver-only refusals include two
  scalar parameters or two separate reads of the same scalar view.
- The harness checks issued sites, scalar SSA edges, original guard order,
  destination traffic, handle retirements, stage digests and linked owners.
  The scalar guard must be reachable from the fused entry, exported by
  the executable's issued runtime or owned locally in the shared region,
  and must not dispatch the arithmetic leaf.
  These are structural storage checks, not measured allocation counts or
  speed claims.

Local verification: Python AST syntax only, with bytecode disabled. No
compilation, execution, installed SDK check or benchmark was run by the
caller agent. The integration owner supplies the producer change, test
registration and execution evidence.
