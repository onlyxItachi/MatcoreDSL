# P6: bounded source-call wall-latency method

**PASS within the bounded contract; independently reconstructed from raw data.**
One fixed collection ran on 2026-12-03 Istanbul time (2026-12-02 UTC).
This is qualification of the declared null/work controls, **not a source-variant
speedup, compiler optimization, library comparison, or general timing guarantee**.
Issue [#108](https://github.com/onlyxItachi/MatcoreDSL/issues/108) supplies the
acceptance contract. P1/P5 and all their reported dispositions remain immutable.

## What was fixed before data

The [protocol](../../../compiler/benchmarks/source_timing_method/README.md),
[preparation ledger](../../mdslc/agent-reports/source-timing-p6-preparation-v1.md)
and [independent review](../../mdslc/agent-reports/source-timing-p6-independent-review-v1.md)
record the pre-data alternatives, numerical/ownership checks and falsifiers.
Producer: clean canonical `344c254e98ab4b36744c262320c68857b2d5041f`, compiler
tree `769aa13271479540f852201631d0604ead603c05`. Executed harness:
`29acc3e606ecaac508bfe31c98dadeadb7517f2c`. Later report-only commits do not
relabel those inputs. Release, coherent Clang/LLVM/MLIR 21.1.8, relocated SDK,
OpenBLAS/GPU issuers off, authenticated explicit old `3,5` output tiles,
`generated-strict`, optimization `none`.

One executable serves A/B (identical arguments, environment, working directory,
seed, CPU2 affinity) and H (only the runtime K choice changes). M=33, N=37;
K=35 for A/B, K=140 for H; 512 owning Results retained per aggregate.
The arithmetic mean of five wall intervals / 512 includes all scheduling delays.
Source guards, input reads/copies, allocations, arithmetic, publication,
observation/completion and moving returned owners are timed. Reservation,
verification/logging and release of retained Results are outside the interval.
H changes input-copy/allocation work as well as arithmetic; no isolated GEMM
cost or expected fourfold latency is asserted.

Discovery pairs: AB, HA, AH, BA. Fresh confirmation pairs: BA, AH, HA, AB.
The same `CLOCK_MONOTONIC` helper brackets one 20 ms blocking probe in each
endpoint correctness process. There was exactly one collection; its persistent
attempt marker is retained. No filtering, resampling or rule adjustment occurred.

## Observations and fixed criteria

All 18 processes ran successfully, including both endpoints. All 80 measured
aggregates (40,960 source calls / 50,012,160 output elements) and all 16 warmups
(8,192 calls) were retained and verified. The controller recorded no refusal,
failed output, missing sample or integrity error. Root offline replay returned
the same PASS. The independent reviewer reconstructed the disposition without
importing the controller estimator and rejected 15 re-sealed in-memory
counterfactuals, preserving all 113 original collection files. Its report is
committed at `32a0bfbff133bad82f290478e57438392e39c825`; agent review is not a
hosted approval or a substitute for CI.

| Criterion | Observed | Frozen acceptance |
| --- | --- | --- |
| Four B/A null ratios | 0.965112, 0.998462, 0.998016, 1.012293 | Every ratio in [10/11, 11/10] |
| Four H/A work ratios | 4.499664, 4.493913, 4.414782, 4.453178 | Every ratio at least 3/2 |
| Null ratio max/min | 1.048887 | At most 6/5 |
| Work ratio max/min | 1.019227 | At most 6/5 |
| Twelve base-process means max/min | 1.049557 | At most 6/5 |
| Smallest measured aggregate | 9,593,452 ns | At least 1,000,000 ns |
| Endpoint blocking probes | 20,089,721 / 20,119,371 ns | At least requested minus observed clock resolution |

Decimals here are display-only; the retained decision uses exact fractions.
The ratios discriminate this deliberate work change; they are not optimization
speedups or confidence bounds. Fourteen measured aggregates had nonzero
involuntary-switch deltas in their surrounding resource-counter intervals
(15 switches total); **all stayed in the estimand**.
These wider-interval counters do not measure interruption cost or explain
individual timings.

Observed machine: AMD Ryzen AI 9 HX 370, Linux `7.0.0-44-generic`, x86_64,
12 cores / 24 logical CPUs, CPU2 with sibling14. All 36 before/after host records
had no recognized build/test process; load1 ranged 0.598145–0.630371 and recorded
CPU temperatures 48.875–67.250 degrees C. Existing governor/boost/affinity fields
are retained. No system setting changed. Separate hashed pre/post `lscpu` records
describe the host; none proves continuous exclusivity, clock calibration, fixed
frequency, controlled SMT, or portability to another machine.

The complete collection took 3.984481709 seconds including initial preparation
replay, 18 child processes, pin rechecks and sealing, within the 180-second cap.
Raw process evidence: 86,746 bytes; complete collection tree: 126,616 bytes.
The untimed preparation's SDK/toolchain/build prerequisites remain separate.

## Retained evidence

External root: `/var/tmp/mdslc-p6-producer.q5Ujn4Mg`.
`prepared-v1` holds source, objects, executable/DSO, manifests, disassembly and
30 untimed command receipts; `collection-v1` holds the complete raw timeline,
host records, decision and seal. `gate-v1.json` joins the independent review
and completed correctness gates. `hardware-before.json` and
`hardware-after.json` sit outside the frozen collection. Preserve these originals;
hashes are integrity joins, not recovery copies or hostile-origin credentials.

| Artifact | SHA-256 |
| --- | --- |
| Prepared record | `23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813` |
| Plan | `10c8748c4a41f2f178da7df711d2b0f8becce018504bbda2506f33a229e6ee79` |
| Operator gate | `df5740346d261d8e85aebcaee4da5ffc094984e242b6ec577ad98d058878ba2a` |
| Collection begin | `14ba8efe8e032d4d17c6548da10f332db80defbb56c8b60149c497d2be079402` |
| Result | `5a7a59fabe9f9fd22b01e38da25a520711f4c7e484f522ec30f9758f21435816` |
| Seal | `a74cbcffc114570ff4b6226605a6282b18aa4922d2fe001a8d05c94550be2a51` |
| Closing witness | `f9d404c2c5d7e435fc752758dc4b48176e112b315c69357c8008f1f4b09f80ac` |
| Hardware before | `121daa67818f31f5b3addc44e156eca976d675d352b0f14a13c5c7013fdc9ba7` |
| Hardware after | `3e9f360273ee08132fb05b7bba6e3b2e4a43f004ef01f04eb4e2effbad7b6a8b` |

## Limits and next boundary

The 347-test canonical producer suite, separate four-test branch registrations,
33 synthetic P6 methods, actual installed preparation and independent artifact
review passed before this one collection. Independent raw reconstruction also
passed. Hosted qualification of the final PR head remains a separate merge gate.
No production compiler/runtime, execution authority, ISA/default selection,
numerical contract or provider policy changed. Issues #15/#20 and the SPIR-V
track remain unchanged. No P1/P5 observation is rescued or reclassified.

The next boundary is **one separately
preregistered old-versus-peeled 5x3 comparison at M/K/N=33/35/37, with independent
publication nulls inside the same campaign**. Two publications per variant can
check publication sensitivity while supplying two preassigned replications of
one primary whole-call contrast. A standalone null-only milestone was considered
but does not answer the HPC question; a bare two-binary comparison leaves that
confound unchecked. Freeze its own materiality, full workload/ownership/code
checks, orders, confirmation and finite budget before data. P6 does not choose
those thresholds, qualify another kernel/allocator/cache path, establish
sub-50-percent sensitivity, or authorize a default change. This is a proposed
next experiment, not an executed comparison or a permanent benchmark framework.
