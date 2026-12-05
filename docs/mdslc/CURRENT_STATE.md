# MDSLC current state

Latest canonical engineering checkpoint: `65b6d35770ad90c105b8502710cc27351093377d`,
normal merge of [PR #140](https://github.com/onlyxItachi/MatcoreDSL/pull/140).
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
Runtime owns checked allocation, publication, owning observations and completion.
Existing native/provider, CPU ISA/ARM and staged NVVM/ROCDL routes remain.
Explicit source-time patterns and legacy per-call/2–8 TU paths remain separate.
Matcore owns meaning/legality; selected compiler infrastructures own lowering.
```

## Material change and evidence

The [bounded B1 route](MLIR_NATIVE_REGION_V1.md) is executable and opt-in:
`--pipeline mlir-native --candidate generated-strict`. Both structured GEMM
sites reach the actual issued arithmetic artifact; equal bodies may share an
outline, not a source frontier. Independent review and 26/26 hosted checks
qualified the reconciled B1 head. Direct native tests ran in scalar Release and
Debug+ASan/UBSan; plain Debug, Windows and ARM jobs are regression coverage.
Hardware skips remain explicit; see the [integration ledger](agent-reports/mlir-native-integration-20261205.md).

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

**Qualify and integrate the opt-in native publication/read rewrite in
[PR #141](https://github.com/onlyxItachi/MatcoreDSL/pull/141).** It applies existing
source-bound forwarding legality through upstream MLIR rewriting while retaining
guards and failure prefixes. Keep its actual allocation evidence separate from
timing conclusions; a mechanically removed allocation is not a speedup proof.
