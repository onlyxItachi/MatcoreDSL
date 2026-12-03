# P7: bounded old-versus-peeled source-call comparison

## Result and scope

**QUALIFIED / MATERIALLY_LOWER** within the preregistered contract: on this
one host and strict33/35/37 workload, the requested peeled5x3 realization had
65.4–66.6% lower whole-source-call wall latency in all eight paired contrasts.
The peeled/old ratios range0.3344441996–0.3457162157 (rounded). This is a comparison
of two already-existing source-requested implementations, not a new schedule,
isolated causal attribution to peeling, an optimizer policy or BLAS parity.

The [protocol](../../../compiler/benchmarks/source_pattern_compare/README.md),
[preparation and regression record](../../mdslc/agent-reports/source-pattern-p7-preparation-v1.md)
and [independent review](../../mdslc/agent-reports/source-pattern-p7-independent-review-v1.md)
define the precise boundaries. Issue[#129](https://github.com/onlyxItachi/MatcoreDSL/issues/129)
follows P6's method checkpoint25fb987. P1/P5/P6 are unchanged; rejected P5
comparisons remain rejected. Issues#15/#20 and the independent SPIR-V track
remain separate. At this record's creation, integration/hosted CI is pending;
the physical result is not a merged engineering or release qualification.

## Fixed experiment

Four normal authenticated publications O1/O2 (old) and Q1/Q2 (peeled), paired
within two equal-length physical source roots. All four timed sources are byte-identical;
the compiler-owned request is old or peeled5x3. Both use generated-strict,
optimization none, M/K/N33/35/37, f32, increasing scalar K and separate
multiply/add. Inputs, source effects, Result ownership and failure frontiers
are unchanged. The actual installed SDK producer is344c254, while the frozen
executed harness is `7318371798e115114ac113fe00bca36cef9e14e6`.

One collection ran the complete fixed discovery and confirmation order, both
directions of every pair in each block. All32 measurement processes contributed
one warmup and five measured aggregates, each retaining512 owning Results.
All160 measured aggregates (81920 verified calls/100024320 checked elements)
and32 warmups (16384 calls) remain. The32 warmups are not in the estimator.
The two endpoint controls bring the native process count to34; the directory
safety query is a separate35th top-level child. No second collection occurred.

For each process, mean = sum of all five wall intervals /2560 calls. Reserve
is before the first tick; calls, allocations/copies inside them and Result
moves are inside; output verification/hash and retained-owner release are
after the stop tick. CLOCK_MONOTONIC wall time includes stalls. The fixed
coarse materiality factor3/2, null band[10/11,11/10], range bound6/5 and1ms
aggregate floor were set before data. These are engineering gates, not
statistical confidence bounds or a general measurement-noise model.

## Observed paired results

Ratios below are always peeled/old, never launch-order ratios. No pooling or
choice of a favourable root, direction, block or sample was used.

| Block | Adjacent launch order | Peeled/old |
|---|---|---:|
| Discovery | O1 then Q1 | 0.3372826048 |
| Discovery | Q1 then O1 | 0.3399548841 |
| Discovery | Q2 then O2 | 0.3359688637 |
| Discovery | O2 then Q2 | 0.3349587004 |
| Confirmation | O1 then Q1 | 0.3351494930 |
| Confirmation | O2 then Q2 | 0.3344441996 |
| Confirmation | Q2 then O2 | 0.3421531943 |
| Confirmation | Q1 then O1 | 0.3457162157 |

All eight are below2/3. Their combined max/min is1.0337037274, below6/5.
The16 old process means span25.152392–26.154052 microseconds per call;
the16 peeled means span8.460512–8.775770 microseconds. These are ranges of
whole-process arithmetic means, not per-call timing quantiles.

All four old-publication null ratios O2/O1 were
1.0319857538,0.9994914449,1.0004998668,1.0206390752.
All four peeled-publication Q2/Q1 ratios were
0.9897388467,0.9819127329,1.0002569757,1.0262455498.
Their max/min values1.0325108425 and1.0451494470 pass6/5; every individual
ratio passes the null band. Absolute mean spreads within O1/O2/Q1/Q2 were
1.0109254332/1.0364257644/1.0372622630/1.0258183407. Within each kind they
were1.0398236537 (old) and1.0372622630 (peeled). Cross-kind absolute means
were intentionally not treated as a stability check.

The smallest measured aggregate was4307866ns, the largest14899888ns; none
violated the floor. Endpoint20ms blocking probes reported20584764ns and
20068923ns, respectively. All34 children completed, with distinct PIDs and
correct outputs/mappings. Fourteen measured resource-counter intervals and
three warmup intervals reported involuntary switches; none was excluded.
Those surrounding counter intervals do not locate the switches within the
timed calls or measure their cost. Zero voluntary switches were reported in
the measured intervals.

## Host, artifacts and independent checks

Physical host: AMD Ryzen AI9 HX370,12 cores/24 logical CPUs, x86_64,
Linux7.0.0-44-generic. Every native child used CPU2, whose SMT sibling is14.
The existing performance governor/boost setting was not changed. All68
host snapshots reported zero known build/test processes; load1 ranged
0.75830078125–0.93798828125 and observed temperatures52.625–67.125C.
Ordinary OS/application activity was present, and a lightweight GitHub status
poll might have overlapped. This was explicitly observed-host checking, not
exclusive-host, fixed-frequency, thermal-equilibrium or statistical isolation.

The collection lasted6.333895485s including precheck replay, identities,
controls and sealing. Its209 files total242057 bytes; native raw files total
168160 bytes. The single-use marker remains consumed. No files in a sealed
capsule were modified; there was no repeated collection or unplanned native trial.
Offline replay creates no children.

Before data, the independent lane reconstructed the actual seven products,
four complete host texts, all object-to-DSO function/relocation joins, loaded
libraries, source bindings and numerical/effect/failure/end-K controls. The
static mechanism is described in the preparation record: peeled full tiles
allow register-carried accumulators and packed operations across independent
output columns. Both versions already have justified private-output noalias;
no new input-alias or floating-point permission was added. Their ABI wrappers
also differ, so the observed whole-call separation is not an isolated
measurement of one instruction, branch or transformation.

Root raw arithmetic reconstruction and independent stdlib reconstruction
agree with the collector's exact means,16 oriented ratios, inclusion and
terminal category. The independent reviewer also rejected25 re-sealed
actual-data counterfactuals while accepting an unchanged re-encoding/re-seal.
Its report commit is `19e50ef87d2f4ce40cf6b5ba9b8b0694c0db2ed4`.
Hosted integration remains separate; do not infer it from the collector's word
QUALIFIED. The full regression's one stale-provenance failure and the normal
build-only refresh/affected reruns are retained in the preparation record,
not presented as a clean349/349 run.

## Reproducibility identities

External root: `/var/tmp/mdslc-p7-compare.veyht1IL`.
Prepared record194a173e… and seal4771e203… are given in full in the preparation
record. The actual gate binds that capsule, plan, reviewed harness and explicit
independent checks. Hashes are joins for the trusted collector, not signatures,
backup copies or credentials conferring execution authority.

| Artifact | SHA-256 |
|---|---|
| Fixed plan | `35bed995ab27e6417d1ef2bddc83082314af036e39a048973e9d5026aec541d5` |
| Gate | `50d2b1965a1fc16e7467c9c6cb01a078fb2f675f00d89470f8cd98f95dec194b` |
| collection-v1/begin.json | `acd9953aac19c7bb580e6c427f4d09673bbbc048a33880299144956a4d658b1a` |
| collection-v1/result.json | `f61dc3ba94ba63890089af0feaa6d5f5b27da491c6528feb42c856983e5741d6` |
| collection-v1/seal.json | `c92f91efd9d75d8bd98d0a059ded12bef39cc7d2da38902af8435959da4e64c7` |
| collection-v1/closed.json | `0454043f0516be541116bfe6b5e3dd9517628a0e8a508f7b8e64f00da87941d8` |
| Independent reconstruction script | `509d42c65625b94fc5a3f47debdb2065908a25c9e4d7370e8172119de1507f6e` |
| Independent reconstruction output | `e1c586021104932005820b2c4e3ee1e89d50a43078b4b3d4c121ccad4462446e` |

The stdlib-only reconstruction is retained outside the sealed capsule as
`independent-collection-review.py` and its `.txt` output in the external root.
It creates no target execution and does not import the collector's estimator.

No claim follows for other shapes, tiles, retention populations, numerical
profiles, providers, threads or hardware. There is no automatic preference,
runtime threshold, GPU change, autotuning or BLAS-envelope conclusion. A
broader workload study would require its own hypothesis and preregistration;
this result is not a licence to silently promote the peeled route.
