# Strict-pair timing: independent receipt review

The larger cell supports **higher whole-region latency for the fixed row-panel pair**, in both hybrid and MLIR-native. Neither fixed-realization pipeline comparison met the directional rule. The smaller cell is inconclusive for all four contrasts. There is no basis here for changing a default or attributing the larger-cell cost to a single mechanism.

Reviewed the completed `timing-fusion-387b65c/evidence.json`, SHA-256 `211a24515319b0d9709b04875478acea0170ba3de1b6a379e845c9fb6c2a85b2`, from clean `387b65cb1e0111def6b6904a31cd09f74c38b38f`. The captured driver hash is `d1d549e231f91ce5f408852a65be3242ef89d50a5c13a305e2399665864300f4`. The CPU was pinned to logical CPU 2 on the recorded AMD Ryzen AI 9 HX 370. I independently read the retained records and inspected the binaries; I did not build or run them or repeat any timing.

## Reconstruction

All 45 frozen paths rehashed correctly. All 106 recorded commands returned zero. I parsed the original JSON-lines **stdout of each of the 64 `taskset` commands**, independently of the runner's analysis. Both cells used `ABDC BCAD CDBA DACB` twice. Each command named the expected executable, cell and CPU and had a unique 128-bit token, matching all six of its records. Sample numbering, warmup flags, CPU, expected calls and verified calls matched throughout. All 64 warmups and 320 measured aggregates matched their recorded process rows; there are no additional timing launches in the receipt.

For a process I divided the sum of its five measured wall times by the sum of their calls, excluding only the specified warmup. Within each Williams row I divided the numerator process's time per call by its denominator's, yielding eight ratios per contrast. I reproduced the reported process ranges and all ratios. Stability uses the **40 individual measured aggregates per arm per cell**, not eight process means; the floor applies to every measured aggregate.

| M/K/N/P (calls per aggregate) | Smallest measured aggregate | Raw max/min per arm, A / B / C / D | Result |
| --- | ---: | --- | --- |
| 2/3/4/2 (8192) | 5.222298 ms | 1.050901 / 1.085949 / 1.060973 / **1.315482** | All contrasts inconclusive: D exceeds 1.20 |
| 33/35/37/31 (256) | 4.612828 ms | 1.192606 / 1.181740 / 1.127753 / 1.168146 | Floor and stability pass for all arms |

| Paired whole-region latency ratio | Smaller cell range (inconclusive) | Larger cell range | Larger-cell verdict |
| --- | ---: | ---: | --- |
| B/A: hybrid fused / unfused | 0.974906–1.013511 | 1.194145–1.305279 | Higher in all eight pairs by the preregistered rule |
| D/C: native fused / unfused | 0.956245–1.006225 | 1.158470–1.295971 | Higher in all eight pairs by the preregistered rule |
| C/A: native / hybrid, unfused | 0.994240–1.043738 | 1.000434–1.119079 | No demonstrated directional separation |
| D/B: native / hybrid, fused | 0.973063–1.046781 | 1.002692–1.096002 | No demonstrated directional separation |

These are observed minima/maxima, not confidence intervals. In the larger cell both pipeline contrasts were numerically above one in each pair, but not uniformly at least `1/0.95`; that is not a qualified higher-latency result or an equivalence result.

## Why these four arms are comparable

All four compile the same `pure_pair.mdsl` and `measure.h`. Each publishes and observes A before either product, then E; no arm publishes C. Each retained result is checked after its timed region against saved A and an independently rounded two-multiply oracle for E. This is not the older observable-C workload. The candidate is generated-strict with baseline shims and no output-tile request. Allocation, dispatch, private writes and moving owning Results into reserved storage count; verification is outside the timer.

I compared all 28 captured `readelf`/`nm`/`objdump` outputs with fresh static inspection. From each public entry I followed direct call/tail-jump edges to its unique checked single or pair import, then from that adapter in the resolved DSO to its local wrapper. A/B resolve the same stock DSO but reach distinct adapters. C/D resolve their own locally bound candidates, show the same source context, and bind the same canonical Runtime and stock digests. I recomputed both private SONAME bindings. C's control has three reads, two single calls and nine branches; D's has three reads, one compound 6/7 call and eight branches. Both complete once. D's tensor SSA uses the producer result as the consumer's left operand; its transform tiles the consumer by four rows and fuses the producer into that loop. Both native arms' LLVM **and complete object bytes** matched their respective stock leaves in this receipt. The retained loader resolution and static paths support ownership; this timing receipt is not a loader trace or per-call instrumentation of the measured launches.

The fused/unfused comparison changes checked calls, allocation and intermediate writes as well as the loop recipe. This result describes these two shapes, four products and one CPU under the frozen protocol. It is not isolated kernel throughput, a general fusion result, an ISA benchmark or a claim about a faster alternative.
