# MDSLC current state

Latest canonical engineering checkpoint: `4b349ca636582e5cce81a1f163c199a576da1c0a`,
normal merge of [PR #141](https://github.com/onlyxItachi/MatcoreDSL/pull/141), following
the B1 execution route in [PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140).
The [owner direction](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md) is canonical via
#139; earlier GPU-bound and diagnostic repairs landed through #137/#138.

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
  -> actual Tensor/Linalg GEMM outline -> One-Shot/strict LLVM lowering
  -> source-private DSO + thin checked ABI shell; no old whole-region helper.
Both source GEMM sites retain their own guards, FP scopes and failure frontiers.
Opt-in MLIR forwarding reuses a published Value without dropping read guards.
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Explicit source-time patterns and legacy per-call/2–8 TU paths remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

The [bounded B1 route](MLIR_NATIVE_REGION_V1.md) is executable and opt-in:
`--pipeline mlir-native --candidate generated-strict`. The separately requested
`--optimization publication-read-forwarding` now uses upstream MLIR rewriting
and dominance checks, with original guards, MAY-alias invalidation and owning
observations intact. Actual fault sweeps show 19 to 17 allocation attempts,
with the repeated read changing from 2 to 0. **No latency win was established**
by the controlled [baseline/four-way comparison](../performance/cpu/mlir-native-two-gemm-v1.md).

Both engineering PRs passed 26/26 hosted checks after independent review;
combined local Release passed 362/362, no skips. Direct native tests ran in
scalar Release and Debug+ASan/UBSan; plain Debug, Windows and ARM are regression
coverage. Hosted hardware skips are explicit in the
[qualification record](agent-reports/mlir-native-hosted-qualification-20261205.md).
Earlier [P7 performance evidence](../performance/cpu/source-pattern-p7-2026-12-03.md)
remains workload-specific and unchanged.

## Unsupported or unproven

Native v1 is single-TU Linux x64, exactly two straight-line strict-f32 GEMMs,
coherent 21.1.8 and scalar schedule. No helpers/shape control, program mode,
source-time tiles, other candidates/targets, imported IR authority or automatic
fallback in this route. It is not a whole-region tensor DAG or general fusion.
No new residency/asynchrony, rank-N/view API, GPU source mapping, ABI freeze,
zero-copy or performance policy. Defaults and existing authority limits remain.
Issue #15 remains partial; #20 remains a design proposal. Historical performance
receipts retain their exact producers; B1 itself establishes no latency win.

## Exactly one next boundary

**One controlled private-ABI shim code-generation optimization experiment.**
The actual artifacts retain descriptor-copy and status-conversion calls; this
is a mechanism to test, not a measured bottleneck. Keep the scalar math/DSO,
source/effect/failure/FP contracts and defaults fixed. Optimize only explicitly
compiler-owned shim definitions, inspect the resulting instructions and run the
same order-balanced source-region comparison. Reject semantic or authority
changes; preserve a neutral, negative or inconclusive timing result.
