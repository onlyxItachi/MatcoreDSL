# Old versus new strict pair: independent timing-receipt review

**Every registered latency contrast is INCONCLUSIVE in both cells.** The
duration floor passed, but *every arm* exceeded the 1.20 raw stability limit.
No rerun, exclusion, alternative timing endpoint or pooling.

I independently audited `timing-pair-mkn-7405e8f/evidence.json`, SHA-256
`c32202e3032fc284fdc39da1e061733bed7830ddc6de0bbec398650af71dbb0d`.
All 67 frozen files rehashed correctly; all 131 commands returned zero. From
command entries 61–124 I reconstructed both repetitions of ABDC/BCAD/CDBA/DACB
in each cell, including the actual argv, CPU 2 and 64 unique launch tokens.
Each stdout matched its recorded warmup and five measured aggregates exactly:
320 measured aggregates total, each with all 8192 or 256 calls verified. The
fixture checks the prior A and final E observations, publication buffers and
completion/effect frontiers after timing. Injected failures were tested in the
separate 24/24 affected suite, not during these successful measured calls.

All four source requests force the same strict fused pair. A/B use hybrid
old/new, C/D native old/new baseline shims. Old `8af58bda` and new
`7405e8f9` use matched 73-setting build configurations. I compared actual
stock/private complete LLVM, object and all six issuer sidecars within each
producer; C/D control LLVM and executable region graphs match across them.
Host `.text` matches within route and against the untimed preflight. The C/D
ELFs have different output-directory RUNPATHs from preflight, not different
math. I traced each timed host to the checked pair import and its resolved
stock/private DSO export to the wrapper. Old A/C retain ten scalar mul/add
pairs; new B/D retain four packed and two scalar pairs across both contractions.
Runtime and pair kit are unchanged. These are static confirmations, not
comparative timing results. See the [product and scope audit](strict-pair-postbuffer-mkn-preflight-v1.md).

| Cell M/K/N/P | Minimum measured wall time | Raw max/min A / B / C / D | B/A range | D/C range | C/A range | D/B range |
| --- | ---: | --- | --- | --- | --- | --- |
| 2/3/4/2 | 5.505 ms | 3.688 / 2.777 / 74.999 / 20.797 | 0.779–1.459 | 0.230–1.265 | 0.818–13.305 | 0.851–2.094 |
| 33/35/37/31 | 5.867 ms | 2.499 / 3.455 / 3.038 / 2.881 | 0.508–1.042 | 0.426–1.002 | 0.826–1.863 | 0.660–1.631 |

All eight unrounded group ratios per contrast reproduce the frozen analysis.
For the small C/group 6/sample 3, the receipt gives 622.905 ms wall time,
5.904 ms thread CPU time and two involuntary switches; all 320 measured
aggregates recorded at least one involuntary switch. This identifies off-CPU
delay, not its cause. The receipt file was created at 00:25:43.597Z and last
modified at 00:26:23.708Z. The operator's 00:26:37Z snapshot showed an
external Python process aged 27 s and a newly observed ptxas process. It
does not establish a compiler running on CPU 2 during any particular sample.
Thread time is diagnostic only; the endpoint remains wall time.

The combined producer's full-suite result, the separate four-way comparison,
and the unlinked column-peel prototype are not observations from this run.
I inspected files and ELF metadata/disassembly only; I ran no timed workload.
