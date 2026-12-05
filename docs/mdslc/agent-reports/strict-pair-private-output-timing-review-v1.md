# Private pair outputs: independent timing receipt review

**No measured latency benefit established.** The small cell met the protocol's floor and stability gates but no contrast demonstrated directional separation. The large cell met the floor but every arm failed stability; every contrast is inconclusive. This does not establish equal performance. It leaves intact the [separate machine-code finding](strict-pair-private-output-linked-mechanism-v1.md) that both reached contractions drop their per-term accumulator stores.

Controlling receipt: `timing-private-outputs-8af58bd/evidence.json`, SHA-256 `24711a99ac11bd7bbd7378caf72e6d13aa903906e136bd3e14a97dca2678a7ed`, status `complete`. A/B = hybrid old/new; C/D = MLIR-native old/new. Both producers use the same strict-fused-pair on the same pure-pair source. Old driver `d1d549e231f91ce5f408852a65be3242ef89d50a5c13a305e2399665864300f4` and new 8af58bd driver `7c58504e07ae718791f24d8de558f284fa69040b09a96079a88d35e878ecfdc6` match the reviewed preflight.

I independently parsed the 64 successful `taskset` commands' stdout (not the runner's analysis helper), checked all 64 distinct command/response launch tokens, CPU 2, sample indices and echoed verified call counts. Each cell has two intact Williams blocks, each `ABDC BCAD CDBA DACB`, with one warmup and five measured windows per process. Raw stdout equals the stored process records. There are 320 measured windows, 64 warmups and 1,351,680 verified measured calls; none were removed or pooled with any older experiment. I recomputed each process mean as total measured wall ns divided by total measured calls, each matched group ratio, the 1 ms floor and all-arm 1.20 raw spread limit. The independently computed eight ratios and verdict for every contrast agree with the receipt.

| Cell (M,K,N,P); calls/window | Minimum measured window | Raw wall ns/call max:min A / B / C / D | Result for all four contrasts |
|---|---:|---|---|
| 2,3,4,2; 8,192 | 5.174007 ms | 1.043471 / 1.043804 / 1.052985 / 1.059228 | No demonstrated directional separation |
| 33,35,37,31; 256 | 4.705888 ms | 1.418089 / 1.609655 / 1.646783 / 2.040126 | **Inconclusive** |

| Eight-group wall-time ratio | Small min–max | Large min–max, descriptive only |
|---|---:|---:|
| B/A, hybrid new/old | 0.991873–1.030154 | 0.694720–0.966109 |
| D/C, native new/old | 0.989983–1.016624 | 0.671759–1.000154 |
| C/A, native/hybrid at old | 1.003895–1.022948 | 0.878476–1.229564 |
| D/B, native/hybrid at new | 0.977709–1.026362 | 0.835952–1.270315 |

The intervals above are observed extrema, **not** confidence intervals. The requested lower/higher verdict requires all eight ratios ≤0.95 or all ≥1/0.95, *and* the full-cell stability/floor gates. Do not select apparently favorable large-cell ratios, filter samples by scheduling counters, substitute thread time for the registered metric, or rerun for a favorable result.

**Instability diagnostic.** Among the 160 large-cell measured windows, 0 voluntary and 7 involuntary switches were recorded, each in a different window. In every arm, both the fastest and slowest wall-time windows recorded zero switches. Large-cell maximum absolute wall–thread difference was 0.346% of wall time, versus raw thread-time max:min spans of 1.418243 / 1.609905 / 1.647988 / 2.040553 for A/B/C/D. The thread clock brackets the wall-clock interval, so small negative wall-minus-thread can occur. These observations do not support long descheduling intervals as the explanation for the spread. They do not identify clock frequency, thermal behavior, shared-core activity, caches or any other cause.

**Artifact cross-check.** All 55 frozen file hashes matched when read back. Source/oracle, comparison protocol, CMake profiles, Runtime, driver and per-arm actual candidate DSO bytes match the zero-sample preflight. The native bundles' complete file-hash maps match their respective preflight bundles. Independent ELF section parsing reproduced identical host `.text` old/new within each pipeline and matched the preflight per arm. Native whole-executable hashes differ from preflight, as expected for fresh private RUNPATHs; the measured owners and code were checked separately. No blocker to reporting these bounded results, no policy or cross-hardware inference. Reviewer performed no product build, test execution or timing rerun.
