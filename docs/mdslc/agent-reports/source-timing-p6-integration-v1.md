# P6 integration checkpoint

## Canonical identity

[PR #128](https://github.com/onlyxItachi/MatcoreDSL/pull/128) normally merged as
`25fb987aa413ab245fda58222214b6d931b7ac1b` after independent source/evidence review
and all 26 final-head hosted checks succeeded. Its parents are canonical base
`344c254e98ab4b36744c262320c68857b2d5041f` and reviewed head
`4afbeff897af2ea1a1e2cc889c67d39cf15daf1c`. The merge tree
`ae1da59ce76a914031e777540df27c5d9e43290c` exactly equals that reviewed head's tree.
Canonical local main fast-forwarded cleanly; no history rewrite or cleanup.

[Issue #108](https://github.com/onlyxItachi/MatcoreDSL/issues/108) is complete.
The normal merge is an engineering checkpoint, not a stable release, API/ABI
freeze or general performance qualification. Post-merge workflows are separate
from the pre-merge final-head evidence below.

## What actually passed

The [result](../../performance/cpu/source-timing-p6-2026-12-03.md),
[preparation](source-timing-p6-preparation-v1.md) and
[independent review](source-timing-p6-independent-review-v1.md) are the detailed
records. One frozen physical collection passed its exact null/work controls;
all 80 measured aggregates and 16 warmups remained included. Independent raw
reconstruction agreed and rejected 15 re-sealed counterfactuals. This is not a
source-variant speedup or a P1/P5 reclassification.

The measured SDK producer is still `344c254`, compiler tree `769aa132`, and the
executed harness is `29acc3e`; later report/merge commits do not relabel them.
Local gates: fresh 589-step Release build; five narrow tests; 347 canonical
regressions with zero failed/skipped/disabled; separate four-test branch CMake
registration with zero skips (including six P6 self-tests and 27 independent
adversarial methods); relocated issuance/preflight and connected 68-case/
111292-check control; repository hygiene and whitespace. No production compiler,
runtime, mathematical permission, execution authority or default policy changed.

Two explicitly selected GPT-6.2 Astra Ultra lanes separated implementation and
adversarial review. Agent acceptance is not a hosted approval, a vote proving
correctness, or a controlled model-performance comparison.

## Final-head hosted qualification

All runs below used exact head `4afbeff897af2ea1a1e2cc889c67d39cf15daf1c`.
All 26 jobs completed successfully; the reviewer checked execution scopes
against test-job logs and reconciled all 26 unique job IDs with the final status
receipt. The two hygiene jobs were verified at the status/ID level, not assigned
an inferred test count.

| Workflow | PR run | Push run | Successful jobs |
| --- | --- | --- | ---: |
| Native Linux | [46992196146](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992196146) | [46992188115](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992188115) | 18 |
| Windows | [46992196036](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992196036) | [46992188188](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992188188) | 2 |
| Native ARM64 | [46992196095](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992196095) | Not triggered for this branch | 3 |
| Legacy | [46992196038](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992196038) | Not triggered | 1 |
| Hygiene | [46992196042](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992196042) | [46992188202](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/46992188202) | 2 |

Actual selected CTest counts, not inferred from badges:

- Linux non-MLIR, OpenBLAS on: PR/push 90/90. OpenBLAS off: push 89/89;
  PR 88 passed + one `runtime.cpu.packed_avx512` skip out of 89.
- Linux MLIR, OpenBLAS on: PR/push 356/356. Row-contiguous: 354/354 each;
  parameterized output tiles: 352/352 each. OpenBLAS off: push 357/357;
  PR 338 passed + 19 AVX-512 skips out of 357. The separate focused vector
  readiness invocation passed 1/1 in each off-provider job and is not another
  distinct test. Debug: push 354/354; PR 335 passed + 19 AVX-512 skips out of 354.
- Each 19-skip group is one packed runtime test, 13 strict-ISA AVX-512 tests,
  and five AVX-512 output-pattern tests. Another worker's pass does not convert
  these skips into passes. Both new P6 synthetic CTests executed in every one
  of the 14 Linux Release/Debug jobs (four non-MLIR, ten MLIR).
- ASan+UBSan PR/push each: retained focused 236/236, separate SPIR-V issuer/
  adversarial 2/2, private full-N/tail 44/44, requested source full-N/tail 4/4.
  TSan PR/push each: four selected runtime tests passed. These focused sanitizer
  selections did not select P6 synthetic CTests and did not time P6.
- Windows PR: Release 53/53, Debug runtime 33/33, focused ASan 1/1. Push:
  Release 52 passed + one AVX-512 skip, Debug 32 passed + one AVX-512 skip,
  ASan 1/1. No P6 benchmark CTest is registered on Windows.
- ARM64 scalar and output-tiled each: closed-source 130/130, private peel 44/44,
  requested source peel 4/4. Row-contiguous: 132/132, 44/44, 4/4. Zero skips.
  These scopes did not select P6 synthetic tests or execute a P6 timing campaign.
- Legacy build/smoke passed while explicitly skipping unavailable x86 AVX-512
  and NVIDIA SM90 cases. Hygiene passed. No new GPU physical validation follows.

Superseded head `29acc3e` runs `46989240180` (ARM), `46989240179` (PR native)
and `46989078397` (push native) were deliberately cancelled to release runners.
They are not passes or substitutes for the 26 final-head checks. No final-head
check was cancelled, skipped as a job, or replaced with an older head's result.

External retained root: `/var/tmp/mdslc-p6-producer.q5Ujn4Mg`. Final check receipt
`pr128-final-checks.json` SHA-256:
`4b63615aee18e37e3407ff08e174217359ab4687c61eff5d350c453e653b9822`.
Independent scoped CI receipt `ci-final-head-review.md` SHA-256:
`e4e22d59713094c324953635948b03b5b0cc86f7a41333dcaaa718d029e55ecf`.
The result record binds the physical collection and preparation hashes.
Preserve these originals: hashes are not backup copies or cryptographic signing.

## Exactly one next boundary

[P7 / Issue #129](https://github.com/onlyxItachi/MatcoreDSL/issues/129): one
prospective old-versus-peeled 5x3 whole-source-call comparison on a fixed
33/35/37 workload, with ordinary independent-publication controls inside the
same experiment. P6 cannot itself answer this comparison. Two-root matched
source publications, exact issued/loaded artifacts, per-kind rather than
cross-kind stability and numerical/end-K controls must qualify the separate
frozen protocol before collection. Freeze and test the reconstruction procedure
before collection; independently reconstruct the actual raw results afterward.

The discarded proposal over-clustered identical executables in confirmation
(seven immediate repeats versus one in discovery). Pre-data finite enumeration
found an alternative with matched within-block directed transition counts and
no immediate repeats, without claiming independent higher-order host state.
Distinct output names alone also need not imply distinct binding/SONAME/code;
equal digests must be accepted when normal issuance produces them. Applying one
absolute stability bound across old and peeled together would wrongly forbid
the intended performance difference. These are corrected planning counterexamples,
not newly discovered production bugs or a completed P7 experiment.

No source-variant ranking, automatic tuning, runtime threshold, broader target
support or BLAS parity follows. Issues #15/#20 remain open; PR #84 and the
historical PR #109 remain untouched. Significant architecture or performance
policy changes remain maintainer discussions, not implied by this experiment.
