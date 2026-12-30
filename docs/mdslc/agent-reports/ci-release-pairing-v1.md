# Scalar Release client overlap: trial contract (#207)

The original six Release rows stay intact. Only the two MLIR scalar
rows opt into `MDSLC_CI_PAIR_TYPED_CLIENTS=RELEASE`. No change to production
flags, retries, provider linkage, SPIR-V, the separate vector-readiness
run or the 180-minute limits. Do not extend this to a blanket `ctest -j2`.
Packaging and source-inaccessible rebuilds need isolation. The original
[row → scalar ASan trial](ci-paired-clients-v1.md) keeps its 38 clients
and its narrower skip rules.

## Why this subset

The following were the six completed, successful, scalar Release controls
inspected on Dec 30 at 01:48 UTC (not all jobs in these workflows).
OpenBLAS on = 462 cases, off = 463, all executed. Read the **full**
CTest invocation, excluding the separate single-test run. Sum its printed
case durations by exact name for the two lanes. All durations in seconds;
scope and ceiling are percentages of that CTest wall time. The
fixed-duration ceiling is the shorter lane, **not** an observed saving.

| Job | BLAS | CTest | Direct | Install | Scope % | Ceiling % |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [#187](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52627192597/job/162856196992) post | on | 6139.35 | 1622.02 | 1012.05 | 42.90 | 16.48 |
| [#187](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52627192597/job/162856197399) post | off | 5359.05 | 1440.77 | 903.65 | 43.75 | 16.86 |
| [#208](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162860489155) PR | off | 5329.15 | 1428.51 | 897.32 | 43.64 | 16.84 |
| [#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817635) PR | off | 5253.20 | 1400.52 | 878.10 | 43.38 | 16.72 |
| [#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817703) PR | on | 5411.49 | 1445.16 | 904.05 | 43.41 | 16.71 |
| [#211](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908204153) PR | off | 4700.56 | 1248.67 | 776.91 | 43.09 | 16.53 |

Add direct and relocated `borrow_inputs`, `carry_reductions` and
`retirement` to the original 19 pairs (→ 22). The three additions
use [private roots](../../../compiler/tests/typed_math/scalar.py), unchanged
600 s limits, and the same tested C++ driver. Keep the growing iteration
tests serial. Never run two installers at once: they share the producer
manifest. Do not share the SDK either. A matrix fixture intentionally
alters a private archive. These locks apply inside one CTest only.

## Protocol and reversal

- Use the [runner](../../../.github/scripts/ci_paired_clients.py)
  without a name filter in Release. Check that the unfiltered CTest
  command/property map equals the disjoint union. Require 44 exact
  clients and fresh reports, no skipped clients, and both exit codes.
  Preserve declared CPU skips only in the serial remainder, log them
  separately, and audit their names before integration. No hardware skip
  is a pass. An ordinary serial failure still runs the second group.
- For each provider mode, require the **same** full inventory and no lost
  executions. Compare the 44-case elapsed time with the sum of those same
  cases in the corresponding serial #211 PR job. Require >10% reduction
  for both, no unresolved job-level regression or timeout risk. Report
  serial remainder, total CTest and job, individual durations including
  the slowest consumers and queue separately. Use #210 as a sensitivity
  check. These are different hosted machines, not a causal estimate.
- If the evidence fails, omit or revert the Release opt-in, associated
  registration, mode and tests as a unit. Use the original serial full
  CTest without changing any selector, timeout or sanitizer experiment.

## Local evidence (not a hosted performance result)

`5579de90`: all four new tests red against the old selector.
`708f426a`: a malformed receipt raised the wrong exception. Corrected
in `b3e71b19` (ten tests passed). At `1c50950f`, two fresh Linux x86-64
Clang/MLIR 21.1.8 Release configurations, no GPU adapters, compared
unpaired and paired registration in place. Equal commands and properties
except the selected labels, locks and serial flags. OpenBLAS 0.3.32:
418 + 44 = 462; no provider: 415 + 44 = 459 (four hosted SPIR-V tests
absent locally). 83 potential conditional cases per tree, all serial.
Wrong ASan mode rejected. This is **registration**, not test execution.
