# #207 — can the sanitizer SDK worker take three more clients?

This is a scheduling experiment, **not** permission to reduce coverage.
Protocol frozen on 2026-12-30 before running the new schedule. Control:
[#214](https://github.com/onlyxItachi/MatcoreDSL/pull/214) at
`9202d5ddc6abe9eaae76c9abc596b853aa809391`. Compare only the same compiler and test payload.

## Why only one worker changes

In the scalar-after-row ASan+UBSan phase one CTest runs two workers. A
direct test and a private staged SDK test can overlap, but two installs
must not race the same manifest. In all three historical PRs the direct
lane took longer. Three installed clients still in the serial set would
have fit in that gap **if their times were unchanged**.

| PR, job | Serial wall | Paired wall | 19 direct | 19 SDK | 3 extra SDK | Remaining gap |
|---|---:|---:|---:|---:|---:|---:|
| #211, [162908203927](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908203927) | 3203.46 | 2304.40 | 2304.39 | 1360.70 | 541.38 | 402.31 |
| #212, [162987098371](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098371) | 2417.27 | 1798.81 | 1798.80 | 1073.28 | 400.15 | 325.37 |
| #213, [163384795020](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795020) | 2267.51 | 1655.04 | 1655.03 | 975.63 | 392.78 | 286.62 |

Seconds. Lane columns sum per-test elapsed times, not CPU time. Remaining
gap = direct − SDK − extra SDK. For #213 the fixed-duration opportunity
was 392.78 s, about 10% of both phases together, **not a measurement
of savings**. Moving the corresponding direct tests as well buys nothing
in that model. Host contention can change the result.

Move only the installed `borrow_inputs`, `retirement` and
`carry_reductions` tests. Keep their direct twins serial. Keep the same
build directory across the schedule switch, one CTest, two workers, one
SDK lock. No changes to Release, test programs, compilers, sanitizer
options, timeout, artifact checks, skip rules or qualification requirements.

## Local controls

Compared `ctest --show-only=json-v1` on two fresh configured trees with
pairing enabled, control vs `c2f04ad5d7eedd47e359bae7f7e5751e005df6ff`.
Compared unique names, commands and all properties, ignoring CMake
backtrace IDs. Normalized absolute source and build roots and the **two**
package source pins only after checking each pin against its actual
checkout. A first comparison flagged the expected different revisions;
the package tests themselves must still check the actual commits.

- Sanitizer: 460 registered, exactly the three installed changes:
  `RUN_SERIAL` → `RESOURCE_LOCK=mdslc_sdk_install` plus
  `mdslc_ci_pair`. Still 600 s. Selected 101: 63+38 → 60+41.
- Release: 462 registered, unchanged. Selected 462: 418+44.

These are inventory and scheduling checks, not executions.

## Hosted decision rule

Use #214's PR sanitizer job, not historical medians or a faster unrelated
matrix cell. Record serial and paired wall time, job and gate, queues,
the three direct durations and slowest paired case. Inspect increases
over 20%. Compare every executed name and disposition. No missed
sanitizer evidence, skipped executions in scope, pressure failure,
unresolved timeout or job regression. Reject or revise unless:

- Candidate paired wall < 0.9 × (control paired wall + control times of
  those three serial SDK tests).
- Full post-switch serial + paired wall does not increase.
- Every added test finishes below 480 s (80% of its unchanged timeout).

Keep all attempts. Report the other matrix lanes, not just the target.
One comparison cannot establish causality across different hosted VMs.
Measure future compiler and test changes separately.
