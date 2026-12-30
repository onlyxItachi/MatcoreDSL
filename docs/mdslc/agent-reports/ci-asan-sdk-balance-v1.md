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

## Hosted result: keep the bounded move

Compare [#214](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275)
to [#215](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325).
One attempt each, 2026-12-30 UTC. Times below are elapsed seconds, not
CPU seconds, costs or evidence of compiler-generated program performance.

| PR | Branch H | Base B | Preview M | H and M tree |
|---|---|---|---|---|
| 214 | `9202d5dd` | `5640ba52` | `0be28cd2` | `64f354ee` |
| 215 | `eb71c872` | `a1d5a8df` | `d99ec8cb` | `631f2810` |

Each PR ran native and Windows on H. Legacy, ARM64, plan, independent
hygiene and the integration verdict used M. Equal trees, not equal SHAs.
Both sanitizer jobs authenticated linkage and executed all 413 CTest
entries across nine invocations, with 101 after the same-build switch.
Only three installed entries moved. In order: retirement, carry reductions,
borrowed inputs. SDK times 107.44 / 138.95 / 169.63 → 85.12 / 110.21 /
133.89. Direct twins stayed serial: 108.16 / 268.89 / 199.41 → 82.13 /
204.59 / 154.24. No post-switch test was >20% slower. The longest paired
test was still the relocated reuse client, 327.03 → 256.83.

| ASan+UBSan | Control | Candidate |
|---|---:|---:|
| Serial wall (63 → 60) | 2640.86 | 1710.42 |
| Two-worker wall (38 → 41) | 1760.76 | 1371.44 |
| Frozen matched scope (paired + three if serial) | 2176.78 | 1371.44 |
| Both CTest phases after switch | 4401.62 | 3081.86 |
| Entire focused test step | 6775 | 4914 |
| Job queue / job execution | 2 / 7548 | 2 / 5480 |

Observed 37.00% less elapsed in scope and 29.98% less across the two
phases, with no recorded timeout or pressure failure. The unchanged
serial remainder also ran 23.12% faster (subtract 416.02 from the control
serial time). That alone cautions against attributing the full difference
to overlap. We do not have comparable runner pressure telemetry.

### What the other runners did

| Executed PR payload | #214 | #215 |
|---|---:|---:|
| Legacy build and test | [108](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461349717) | [121](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545426896) |
| Windows | [633](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350324) | [784](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427264) |
| Debug (MLIR, no BLAS) | [2801](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350420) | [3771](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427272) |
| ARM64 (scalar) | [1622](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350445) | [2133](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427424) |
| ASan+UBSan (MLIR, no BLAS) | [7548](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350448) | [5480](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427312) |
| ARM64 (output-tiled) | [1575](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350478) | [1564](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427490) |
| ARM64 (row-contiguous) | [2169](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350483) | [2113](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427418) |
| TSan (no MLIR, no BLAS) | [45](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350485) | [54](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427207) |
| Release (no BLAS, Matcore MLIR parameterized output pattern) | [4110](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350842) | [2466](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427399) |
| Release (BLAS, MLIR) | [7947](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350886) | [4394](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427559) |
| Release (no BLAS, no MLIR) | [294](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350902) | [298](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427603) |
| Release (BLAS, no MLIR) | [388](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350922) | [500](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427518) |
| Release (no BLAS, MLIR) | [4940](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461351006) | [5897](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427446) |
| Release (no BLAS, Matcore MLIR row-contiguous schedule) | [4025](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461351008) | [2607](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52832457325/job/163545427720) |

Match by role, invocation (rejoin just the two changed groups), CTest
number and name. Of 3,315 matching entries, 3,255 passed twice. Three
Release jobs each went from 19 AVX-512 skips to 19 passes. In the reverse
direction, `runtime.cpu.packed_avx512` skipped twice on Windows and once on
Release with required OpenBLAS and MLIR off. Conditional skips are not passes.

Windows, Debug, ARM scalar and required OpenBLAS without MLIR each took
over 20% longer. Both build and test steps grew there (e.g. Debug 319 →
445 and 2428 → 3274). Those jobs don't run this ASan schedule. The last
payload was MLIR Release with required BLAS, then MLIR Release without
BLAS, not ASan in either run. No claim of a global regression-free speedup.

Both events together: 20 executed jobs and eight no-step placeholders
per revision. PR runner sum / job queue sum / gate: 38225 / 42 / 7970 →
32203 / 41 / 5918. Push: 20 / 6 / 17 → 21 / 7 / 20. Use the
[gate definition](../CI_ROUTING_V1.md#merge-checklist-and-rollback);
exclude post-merge work from this comparison. To undo the experiment
revert just #215's coordinated CMake label and Python scheduling changes
with their tests; restore 63+38 on this payload, never drop a client.

For a separate check on base health, the [#214 main event](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667)
took 7,454 s (14 executed jobs, 29,350 runner-s and 32 queue-s).
The 2,773 CTest entries matched #213 main plus the three bridge cases
in each of three jobs. One conditional AVX-512 test ran instead of skipping,
one skipped instead of running. This event tested the **old** partition.
