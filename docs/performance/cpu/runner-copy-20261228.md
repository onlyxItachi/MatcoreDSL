# Diagnostic: copying the native benchmark plan per call

**The cost matters on the sensitivity control, not a demonstrated explanation
of the historical row result.** In the forced runner probe, borrowing the
prepared metadata instead of copying it lowered 32³ paired median latency
by 8.65%. On the one-row workload the direction is unstable. This is
benchmark orchestration, not a faster kernel, a compiler transformation,
or an adjustment to published timings.

## Intervention and evidence

28 December UTC, 2026. Source `4d9645012a5f850bbd6b456e7bcb3df42ef01777`,
same Release build and numerical validation family as
[the inner calls](direct-native-20261228.md), different timing boundary.
[The benchmark](../../../compiler/tools/matcore-bench/benchmark.cpp#L958)
copies RunnerPlanV1 on every invocation, even in reuse mode. Probe the
actual V runner with one caller on CPU 23 and one executing worker on
CPU 0. Two persistent contexts were initialized, not a one-task process.
Reuse aligned output and workspace; count normal prepare, execute and sync,
including worker submission and inner v1 planning. A copies and destroys
the plan in the caller. B borrows the retained const plan. Both use the
same out-of-line apply path. Not include-allocation, prepack or planner
regret, and not the original CLI itself.

Untimed debugger evidence on that binary: six plan-copy allocations in
A, requesting 5028 or 5082 bytes by shape, including the diagnostic string.
No such sites in B. Execution on the V worker observed separately. Payload
identity, shared ownership, metadata placement, allocation and code motion
may all matter. Keep the benchmark's existing protocol; changing it would
require an explicit timing definition, auditing other runners for reference
identity and lifetime, and new comparable baselines.

## Results

One supervised child. Two warmups per arm entry, five raw wall batches of
256 calls (32³) or four (one row). Alternate shape order, starting with
32³. AB BA BA AB BA AB AB BA there, opposite on the row. Retain all
160 timed rows (20,800 timed calls). Median of five per-call times per
block; arm median, range of paired B/A, block and raw max/min, arm-position
medians and caller context switches. Require every pair ≤0.95 or every
pair ≥1.05, blocks within 1.20 and shortest batch ≥1 ms. Caller CPU
excludes worker time. Effective throughput includes the entire interval.

| M×N×K | Arm | µs/call | GFLOP/s | Min ms | Block / raw spreads | Arm position µs | CS v/i |
|---|---|---:|---:|---:|---|---|---:|
| 32×32×32 | A | 8.099 | 8.09 | 1.928 | 1.081 / 1.346 | 7.88 / 8.12 | 10240/0 |
| 32×32×32 | B | 7.409 | 8.85 | 1.715 | 1.138 / 1.457 | 7.46 / 7.08 | 10241/0 |
| 1×4096×4096 | A | 1768.629 | 18.97 | 5.368 | 1.327 / 2.180 | 1741.29 / 1799.29 | 160/0 |
| 1×4096×4096 | B | 1728.099 | 19.42 | 5.170 | 1.961 / 2.144 | 1621.69 / 1835.01 | 160/0 |

| M×N×K | Contrast | Median ratio | Min–max | Decision |
|---|---|---:|---|---|
| 32×32×32 | B/A (primary) | 0.913522 | 0.88344–0.94425 | lower |
| 1×4096×4096 | B/A (primary) | 1.003282 | 0.78383–1.57786 | inconclusive |

Ordered paired ratios:

- 32×32×32: 0.913332, 0.913713, 0.912901, 0.914578, 0.935936, 0.883437, 0.888857, 0.944250.
- 1×4096×4096: 1.272884, 1.577856, 0.968591, 1.042570, 0.909442, 0.803010, 0.783827, 1.037974.

Small paired median A minus B 702 ns. AB versus BA median ratios 0.9011
and 0.9248 (small), 1.0033 and 0.9228 (large). Raw spreads matter even
where the planned block gate passes. Whole outputs checked in admission
and at checkpoints, not independently on every repetition. Large V matches
the [native replay](native-replay-20261217.md) input/result checksums and
4459-byte diagnostic fingerprint. No historical reclassification.

## Recheck

Local `benchmark_reports/alpha-advancement-20261217/runner-copy/`.
Independent raw recomputation and replay passed. Thread tracing is separate
from the summary receipt. The external workstation lock and launch wrapper
were used; the probe alone does not isolate the machine.

```sh
/usr/bin/python3 -IB run.py replay artifacts-01 c70b339a8bad4e75ac6f9a0eb0b0820bcee7dcc38499a083edbff357b2e54a46 b4966e7f63196cc0c3b125de613d5b44e8ee98d445494c49a2931ae330991712
```

File | SHA-256
---|---
PLAN.md | `9d77ed14d7caa7b8ec8ffc38575bde8466185db420c75a98636d2de9d960693c`
run.py | `d7aaab5c5fbea4a5ad5638ed5da3f5437987898736967ea8e2eb314eafc9885a`
probe.cpp | `15e94c295acef11bd7342f84f62ad38bced2de080040bb0349c71649aa2c9a71`
PROBE.md | `e738607d4a6245b86211537651abf3c9ea81c14e7e1eea6e08a72ce7df1fea2f`
threads.py | `cf0661c9ff1ff5f19260450447f65211c4291c6543495690dfcaac03ed36bf00`
artifacts-01/threads.jsonl | `9e2f57a0d41d1a3da4f36eee8c56f6958f7b3f7cf0f7b5422e67145266392875`
launch.json | `446d4d0f02b0bb8d4bd8f1c34791d1be9db64d3d49ed35b42d30f334df728fd7`
artifacts-01/prepared.json | `c70b339a8bad4e75ac6f9a0eb0b0820bcee7dcc38499a083edbff357b2e54a46`
artifacts-01/post.json | `4893262c04490c51958dd949cd63203b2c4071eabe3047e215061af7c98d4813`
artifacts-01/measurement.jsonl | `a0ca2ed614eaf697b173dd834309cc943c00d4b38ee80ed1c93b1f45af4d9a56`
artifacts-01/summary.json | `b4966e7f63196cc0c3b125de613d5b44e8ee98d445494c49a2931ae330991712`
