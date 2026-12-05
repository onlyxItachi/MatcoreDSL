# MDSLC current state

Latest canonical engineering checkpoint: `54fafd8c049aea7e41827d9a2bb7d6795b53ac39`,
normal merge of [PR #143](https://github.com/onlyxItachi/MatcoreDSL/pull/143).
It extends the [B1 execution and forwarding route](MLIR_NATIVE_REGION_V1.md)
from #140/#141 under the [owner direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md).

## Architecture

```text
Ordinary C++ host + explicit closed mathematical regions
  -> Clang/Sema + authenticated frozen source/header/toolchain closure
  -> backend-independent Program: immutable Values, MAY-alias Storage
  -> numerical permissions, ordered checks/publications/observations/failures
Original exact Matcore MLIR witness stays immutable and non-executable.
Compiler pipeline selection is separate from hardware/candidate selection.
Default hybrid -> compiler-emitted C++ orchestration + qualified candidates.
Opt-in mlir-native -> real func/cf control and immutable-value handle SSA
  -> actual Tensor/Linalg GEMM outline -> scalar or requested output tile/peel
  -> One-Shot/strict LLVM lowering -> source-private math DSO.
Thin checked ABI shell: baseline by default; optimized private helpers opt-in.
Both source GEMM sites retain their own guards, FP scopes and failure frontiers.
Opt-in MLIR forwarding reuses a published Value without dropping read guards.
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Legacy per-call/2–8 TU paths and their contracts remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

From a stock scalar installation, `--pipeline mlir-native --candidate generated-strict`
now accepts `--gemm-output-tiles M,N` or `--gemm-output-tiles-peel-n M,N` (1..64).
Both use the actual source outline; K remains an increasing scalar reduction
with separate f32 multiply/add. Independently, `--native-shims optimized` lets
LLVM optimize the issued ABI helpers without changing ordinary host code, math
or the DSO. [Contract and example](MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1.md).

All 26 hosted checks passed; the six direct native tests ran unskipped in both
sanitizer jobs. The [qualification record](agent-reports/mlir-native-schedules-shims-hosted-20261206.md)
distinguishes fresh hosted runs from local 361/364 plus three repaired passes.
Neither [schedule nor shim timing](../performance/cpu/mlir-native-schedules-shims-20261205.md)
established a latency win. The earlier [forwarding result](../performance/cpu/mlir-native-two-gemm-v1.md)
(19 to 17 allocation attempts, not a speedup) and [P7 result](../performance/cpu/source-pattern-p7-2026-12-03.md)
(65.4–66.6% lower whole-call latency for peeled 5×3 versus old on one host
at strict M/K/N=33/35/37, not a policy or BLAS comparison) are unchanged.

## Unsupported or unproven

Native v1 is single-TU Linux x64, exactly two straight-line strict-f32 GEMMs,
coherent 21.1.8 and baseline ISA. Defaults remain hybrid, `--optimization none`,
scalar math and baseline shims. No source helpers/shape control, program mode,
target-specific SIMD, native strict-pair fusion, imported IR or automatic fallback
in this route. No new GPU, residency, rank-N/view, zero-copy or ABI claim.
Issue #15 remains partial; #20 remains a design proposal.

## Exactly one next boundary

**Qualify source-derived strict lhs-chain fusion on the MLIR-native route.**
Use the [existing row-panel recipe and two-frontier law](STRICT_FUSED_PAIR_SOURCE_V1.md)
only for an eligible adjacent pair with no observable intermediate. Require the
actual paired tensor SSA to reach its checked adapter. Measure the same source
in a 2×2 comparison: hybrid/native × unfused/fused. The separate local candidate
`387b65c` is not part of #143 or a canonical capability at this checkpoint.
