# Strict fused pair: private writable-range experiment

Baseline: `387b65cb1e0111def6b6904a31cd09f74c38b38f`. Its fusion 2×2
receipt SHA-256 is `211a24515319b0d9709b04875478acea0170ba3de1b6a379e845c9fb6c2a85b2`.
The stable large cell (33,35,37,31) was slower fused on both routes; the
small cell was inconclusive. Disassembly showed both pair contraction loops
stored the running sum on each reduction term, versus one final store per
scalar dot. That motivates an experiment; it does not attribute elapsed cycles.

The unchanged CPU adapter checks/allocates fresh E and panel before executing
the leaf. The only math change offered to codegen is LLVM `noalias` on the
aligned E/panel pointers; they already cover distinct writable bytes. No
assumption about allocated-base identity, wrapper pointer equality, input
overlap, or nullness follows. Both stock and source pair issuers verify the
same raw module (including all access bases and wrapper bindings), add the
two attributes, and check the issued module and its new manifest identity.
No new selector, target, math permission, panel size, runtime path, adapter
allocation, or fallback. Baseline remains available at the exact revision;
its raw LLVM is not an accepted final treatment artifact.

Normalized raw → final graph SHA-256 (only the diagnostic ModuleID excluded):

- Normal: `5e90b9e7c2724035aae97402455d0bc66ecca70b21f757a53e80102310cabcbe` →
  `6a265fdd4a35861116a13befda154503ec98400792dfb4c5b089488703aa22e9`.
- ASan: `f59028c30e1908a464095f8767369f63a4068fbea1454e502fab1b78a7fb432e` →
  `6ad2078a8ae161becf79d3fad06c99111adc0fe04aa134fcd6903f79f5b94781`.

Source-only handoff. The final fingerprints above were derived by changing the
two definition fields in the recorded baseline LLVM text; the treatment issuer
was not built or executed here. Added tests cover the exact fields in both
profiles, missing/extra/misplaced attributes, allocated/aligned substitution,
metadata escape, source binding, and legal input/descriptor aliasing with
disjoint windows sharing one allocation. No intentionally overlapping writable
call is valid test evidence. The existing special FP/empty/failure controls
and stock/source object text+relocation parity gates remain in force.

First decision gate after correctness: inspect the actual optimized stock and
source pair objects and linked wrappers for *both* reduction-loop stores. If
stores remain per term, report that result; it falsifies this narrow mechanism.
If eliminated, consider fresh matched baseline/treatment timing with the same
workload, controls and gates. The historical slowdown remains the old result;
this patch makes no claim about new machine code or speed.
