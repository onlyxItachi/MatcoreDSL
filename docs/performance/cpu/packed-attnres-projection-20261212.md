# Packed attention residuals: indexing instead of replication

12 December 2026. Same [source aggregation](../../../compiler/examples/experimental/attention_residuals.mdsl)
and [harness](../../mdslc/agent-reports/attention-compare.md) as the
[last-use study](packed-attnres-reuse-20261212.md), but a separate experiment:
issue history normally and recycle with **only** `--optimization project-broadcast`,
not reuse. Both use the same relocated scalar Release SDK, production source
31a842e68366bfa15dc640593f59b6ce468a51ac, Clang/LLVM/MLIR 21.1.8, OpenBLAS off.
Linux x86-64, Ryzen AI 9 HX 370, pinned CPU 10, performance governor, one
thread, no concurrent builds or tests.

| S×B×T×D | Native µs | Fresh µs | Projected µs | Paired projected/fresh median [range] | Fresh, projected max/min |
|---|---:|---:|---:|---:|---:|
| 4×1×8×32 | 2.394 | 10.275 | 9.936 | 0.9661 [0.9508, 0.9787] | 1.027, 1.005 |
| 8×2×32×64 | 71.563 | 225.644 | 203.526 | 0.9010 [0.8919, 0.9121] | 1.013, 1.014 |

Latency columns are per-call medians, not the paired statistic. All 16
correctness checks passed. Eight NHR/RHN trials per cell, alternating,
H always middle. No retries. Predeclared: minimum 1 ms per batch (observed
4.535 ms); both checked max/min ≤1.20; all eight ratios ≤0.95 or all ≥1.05.
Smaller case **inconclusive**. Larger case clears the lower-latency threshold
with a 9.90% paired median reduction for this comparison only.

Both checked arms include status, owning observation, publication and
destruction. The native diagnostic uses a preallocated snapshot and a
different token-wise algorithm without the same runtime obligations.
It remains faster. No cross-run ranking, combined-optimization estimate,
automatic selection policy or whole-model result follows.

Independent inspection matched 51 stages per producer to their bindings
and traced both host paths into the checked region. Projected sites 9,
15 and 19 retain checks but avoid writing 4,352 and 135,168 bytes of
logical temporaries, respectively for the two shapes. Only 10, 16 and 20
consume projected maps. Both arms use explicit host expf and no last-use
recycling. Cache, allocation and code layout can still affect latency;
logical storage is not measured traffic.

Local ignored `benchmark_reports/projected-attn-20261212/`; SHA-256:

- precommit.txt 4364ebd86f8884eef500a148c30f04cb10cca0045554cda5791591eff84ad537
- actual.csv fc36b96df18493da27811be9455243c639282a14f42941f66bc086fd377a175a
- mdslc-region 4728b49be2e568c3bc8dca99a0b726a9daacc4c9655bca08e03967d01f47e3b3
- libhistory.so 67d02281cbcd9859613ee115f60da35d6a316fb36e4224fefcb47c107dd073ea
- librecycle.so 6cd434016db4b133eb8448495315d995444ab7e0c4787854bf407ff0423ecaad
- attention_compare ccf61a30ef64bdcd670415d5b8ed4c747bb641784446cc55dabf277e6f01a849
