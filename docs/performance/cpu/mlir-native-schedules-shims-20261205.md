# Native shim and existing-schedule comparisons — 2026-12-05

**No qualified latency improvement.** Preserve these results without rerunning
until favorable or changing the preregistered acceptance thresholds.

Clean producer: `c50c0952d4ff605c1898f9ad4981cb9bd24c959c`; Clang/LLVM/MLIR
21.1.8 Release, OpenBLAS disabled, Linux 7.0.0-44, Ryzen AI 9 HX 370, CPU 2,
one thread. Driver SHA-256
`00132331d70a15e6bf2b7d6fbd5588bea9906ff462e30df839af096efadf8130`.
The producer build was checked up-to-date before timing; no builds/other
benchmark lanes ran concurrently. Source-only agent inspection continued.

Protocol and commands: [runner](../../../compiler/benchmarks/mlir_native/run.py)
and [preregistration](../../../compiler/benchmarks/mlir_native/README.md), phases
`shims` and `schedules`. Same two-GEMM source, strict arithmetic, explicit
publications and owning observations; every retained result independently
verified after timing. Original host frontend and runtime contracts fixed.
No outlier trimming, retries or pooled historical receipts.

## Shim experiment

C = MLIR-native scalar baseline shims; E = identical with optimized shims.
All private-bundle hashes, including DSO bytes and control IR, match. Disassembly
shows LLVM inlining the private bridges into control, retaining checked Session
calls and status branches while removing redundant status accessor/memcpy calls.
Required by-value descriptor copies remain. This is a mechanism, not saved cycles.

| M/K/N/P | C process mean range (ns/call) | E range | Outcome |
| --- | --- | --- | --- |
| 2/3/4/2 | 688.38–696.21 | 636.12–683.04 | Stability/floor pass; one of eight ratios is 0.9902, so not every ratio meets <=0.95. No demonstrated directional separation. |
| 33/35/37/31 | 19031.65–21987.83 | 19014.81–22137.48 | Raw-sample stability failed; INCONCLUSIVE. |

Ranges above are process means; stability is computed on **all raw aggregates**,
not these narrower ranges. No equivalence or default-profile recommendation.

## Schedule connection

C native scalar; T/U hybrid/native unpeeled 5x3; V/W hybrid/native peeled 5x3.
Actual matched-pair LLVM/object instructions and Transform programs match;
C/U/W control bytes match. Both workload cells fail the global raw stability
gate; **all five comparisons are INCONCLUSIVE**.

The larger cell retains a useful, unqualified lead: U/C paired ratios span
2.401–2.525 (unpeeled slower in these samples), while W/U spans 0.327–0.392
(peeled lower). This does not meet the protocol for a speedup/regression claim.
Do not treat an arbitrary 5x3 schedule as optimal or change a planner threshold.
Both payloads are correctly source-connected; later profiling can distinguish
tail-loop/control/memory costs without changing numerical permissions.

## Exact retained receipts

Local campaign root:
`/home/hamza-usta/mdslc-work/mlir-native-optimization-v1/`.

- `timing-shims-c50c095/evidence.json` SHA-256
  `86e78ed4e0bc936aa62a8d378db7d74fdab47189363195b606d94ffd27ad75a1`.
- `timing-schedules-c50c095/evidence.json` SHA-256
  `3303a8769424d296d32d8a5c6badb60f69431f20ba900b30c9dd69e206596efd`.

Receipts retain source/driver/tool/dependency/product identities, commands,
all raw timings, launch order and classifications. Local artifacts are not a
release asset or universally available archive. A later merge does not relabel
these timings as measurements of that merge. Issue #15 is unchanged.
