# MLIR-native baseline output schedule connection

Implementation record, based on `078095d0132c0413a8425472167cf00015cb1f5a`.
This change connects both existing M/N output schedules to the actual moved
strict Tensor/Linalg body used at the two checked MLIR-native GEMM sites.
Neither a second kernel nor a separate Transform implementation was added.

- `RegionStrictOutlineV1::lower` bufferizes the moved outline with existing
  One-Shot checks and passes those stages to the closed strict issuer. Tiled
  and peeled requests use its upstream Transform, independent scalar/full-tail
  envelopes, replay and strict LLVM lowering. The isolated baseline leaf slot
  in the normal private relink kit receives that artifact. Source control and
  shape/FP/operation/failure guards, huge-empty/zero-K bypass, publication,
  observations, and the immutable original witness are unchanged.
- Pipeline and arithmetic realization are separate. The new native-scheduled
  source binding includes M/N, realization, original native control and issued
  stages. Its native derivation includes the leaf issuer manifest so that even
  unit-N old/peeled, with identical arithmetic, have distinct identities. The
  previous hybrid and scalar domains, ISA/target, defaults, toolchain and
  stock-scalar build requirement are preserved. No K tiling, reassociation,
  FMA permission, explicit ISA candidate, fusion, or policy change.
- `compiler/tests/mlir_native/schedules.py` pairs source-built native and
  hybrid on tiled/peeled 5x3 and 5x1. It checks source FP/order/failure oracles,
  checked forwarding and rhs late-read aliasing; actual outline use, LLVM and
  object text/relocations; source-private ownership; existing Transform/full-
  tail consumption checks; and separate identities under the unit-N identity.
  Packed instructions are reported only when present in inspected objects.

Lane-local checks: Python entry/import smoke (`schedules.py --help`) and
`git diff --check`. Build, execution/qualification and controlled timing are
owned by the serialized integration lane; no pass or speed claim from this
source-only handoff.
