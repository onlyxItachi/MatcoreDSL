# CI for stacked MDSLC changes

**Decision:** qualify the pull request, not every speculative topic push.
Do not merge on a green push, a manual dispatch, a cancelled run or a
workflow name. Check the exact jobs, tested commits, skips, failures and
the current merge result. No branch rules are changed by this workflow.

## What ran?

| Event / checked route | Qualification evidence |
| --- | --- |
| Recognized development push (`branch`) | Hygiene and plan controls only, **even if no PR exists**. Open a PR for integration. |
| Default, protected, release, tag or unrecognized push (`post`) | Legacy, native and Windows on the event SHA. The existing explicit ARM branch also runs its ARM suite. |
| PR, identical trees (`full`) | Native and Windows on the actual head H. Legacy and ARM64 on the merge preview M. |
| PR, different trees (`both`) | The above plus native and Windows on M. If workflow definitions differ, first merge the base into H, then qualify the new revision. |
| PR, checked prose only (`prose`) | Validate the merge checkout, complete diff, routing controls and hygiene. No compiler, package or SDK claim. |
| Merge group or full CI dispatch | All suites on the event SHA. Only the integration event is eligible for its own integration decision. |

The [router](../../.github/scripts/ci_route.py) lists exact prose inputs and
unprotected topic conventions. Do not extend it by suffix: examples and
benchmark READMEs under `compiler/` can be inputs. Remove a path from the
allowlist **before** introducing a reader. Empty, mixed and unknown diffs,
renames, deletions, binaries, executable and symlink changes require the
full matrix. An unauthenticated checkout cannot earn a verdict.

## Merge checklist and rollback

1. Check the latest PR head H, base B and merge preview M against the
   plan log. M must have ordered parents B,H. Compare each logged checkout
   and tree to its assigned role, not to today's associations on old runs.
   Identical trees are **not** identical SHA-bound SDKs or binaries.
2. Require `MDSLC integration verdict`, independent hygiene and the actual
   scheduled job inventory. Native = six Release configurations, Debug,
   ASan+UBSan and TSan. Windows = one archive-verified job. ARM64 = three
   schedules. Legacy = one build and test. A push verdict never substitutes.
   Unexpected skips, missing jobs, stale revisions and missing logs are not
   successful qualification. Disclose conditional hardware skips separately.
3. Only the first-attempt PR `qualify` job shares the PR's concurrency
   group. Its reusable matrix reports individual results. The separate
   always-run verdict requires a successful call **and** the complete
   expected result set; it does not hold the group. A synchronize
   can cancel previous work; GitHub does not guarantee arrival order.
   Check the newest run after a rapid update. Reruns are isolated but
   [reuse the original ref and SHA](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs).
   Re-evaluate the actual merge tree and gates after a retarget or base
   movement. Never infer that a stale green badge tested a new base.
4. If routing or propagation fails, stop dependent integration. Restore the
   five original workflow files together from the pre-routing revision
   `53d1fa0324e11612378615879e2f0b089260b9f0` in a reviewed change, preserving
   later payload fixes. Retire the added `ci-matrix.yml` with its caller.
   Requalify both events before relying on them.
   Do not use force pushes or branch-setting overrides to recover CI.

For cost measurement, use the [offline timing audit](agent-reports/ci-costs-v1.md).
Use the parser at `ee363840` or newer: six #209 no-step skip records
even report completion one second *before* creation. The generic
all-listed-success span intentionally stays null for routed skips.
After separately verifying the selected jobs, exact trees and verdict,
calculate the PR gate as max(completion of executed PR jobs) minus
min(creation of PR workflows) for that head. Do not impute a pass for
a missing execution or include a superseded head in that span.

## Observed pilot, not a billing estimate

Same repository, different revisions and queues. Job times below are in
seconds; **runner** is summed start-to-end occupancy, **queue** sums
creation-to-start waits, and **PR gate** spans first PR workflow creation
to the last selected PR job (including independent hygiene). Job waits
overlap. The gate excludes push checks and human review.

| Stacked docs PR / tested tree | Push + PR jobs executed | Runner | Queue | PR gate |
| --- | ---: | ---: | ---: | ---: |
| [#183](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52387479041), `27d722cd` | 11 + 12 | 59,273 | 1,033 | 7,432 |
| [#209](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628676498), `080dec16` | 3 + 3 | 50 | 3,464 | 1,151 |

Before: H `2a687a01`, B `7263eb7b`, tested M `a418c944`. After: H
`667dc460`, B `4c9ab870`, M `c45d2356`. In each case H and M have the
same tree; the old PR later targeted a different equal-tree base. The new
[push](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628668603)
and PR both verified the plan, verdict and hygiene. Twelve intentional
empty placeholders were not executions. Neither head had retries.
These heads used 987.88 vs 0.83 runner-min respectively. Queue wait
**increased**; independent hygiene determined the #209 gate 33 s after
the verdict. Different workloads and service conditions: no fixed
speedup implied.

The [older revision](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628594069)
was cancelled. Its required verdict failed, waited 664 s and ran 5 s.
The replacement's plan was created 671 s after the PR workflow, then
queued another 37 s. Creation one second after the old verdict ended
is consistent with waiting on the PR concurrency group. It does not
attribute the full delay to concurrency or predict savings.

The [same two failing timing tests](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52629197976)
also [failed the nested suite](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52632789143/job/162875081138)
on #210 (`ecf907dd`). Plan failed at 23:08:22 UTC; the outer
[verdict](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52632789143/job/162878557588)
failed before checkout at 23:14:04. Independent hygiene passed, **not** an
integration success. Its replacement `ee363840`
[plan](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162878964685)
was created at 23:09:09, 1 s after the workflow, while the earlier
verdict still waited. It then queued 553 s and ran 7 s. This tests
admission past a pending verdict. The failed child was already terminal:
it does not measure cancellation of a running build.

## Hosted full-matrix controls

Events on the recorded heads; runner and queue sum **both** events.
M is the tested PR preview, **not** a refreshed preview or the later merge.
Its first parent was `f1fe600e`, `7169dcca`, `53d1fa03`, `4c9ab870`,
`ee363840` and `53d1fa03` respectively. All times in seconds.

| Change / event | H / M / equal tree | Executed push + PR jobs | Runner | Queue | PR gate |
| --- | --- | ---: | ---: | ---: | ---: |
| [#185 compiler + workflow + docs](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52397991870) | 371933bb / 42da4611 / ddf732bc | 11 + 15 | 62,082 | 10,923 | 7,032 |
| [#187 compiler + docs](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52405667107) | 5a14906d / 1e178299 / 83db58a2 | 11 + 15 | 74,624 | 78,870 | 10,027 |
| [#208 routing, attempt 1](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/attempts/1) | 4c9ab870 / ef4a2c60 / a21aa96f | 3 + 17 | 42,250 | 18,409 | **failed** |
| [#210 stacked workflow](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196) | ee363840 / 0df7b8c5 / c12137c3 | 3 + 17 | 40,268 | 8,405 | 11,399 |
| [#211 stacked schedule + test registration](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413) | 028947ce / 19584fea / 588d9f9c | 3 + 17 | 40,479 | 709 | 9,630 |
| [#212 including retry](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577) | 36b1e972 / 8d9a9b73 / 6eee1386 | 3 + 19 | 46,680 | 53 | 15,263 |

#208 [Release with OpenBLAS](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162860489103)
stopped after 10,816 s during test 450. The preceding 449 rows included
19 hardware skips. Installing the compiler tuple took 2,468 s, including
a 357 MB fetch in 39m06. That was not the only difference: the first
449 tests also took 7,522.63 vs 5,404.78 s summed on #211. The
[verdict](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162961525698)
failed. Keep the entire attempt in the cost even after a targeted retry.

After the targeted [retry](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162962019370)
on the same H/B/M, the compiler install took 39 s; 462 tests ran
without a skip in a 5,855 s test step. The job took 6,355 s and the
[new verdict](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/163009755065)
passed in 5 s. Fourteen inherited jobs checked against their original
executions are **not** fresh runs. Both events through recovery: 22
executions, 48,610 runner-s, 18,412 queue-s, 18,673 s to the PR gate.
The successful retry does not erase a timeout or isolate its cause.

#210 ran 20 selected jobs. Eight conditional empty records were not jobs.
The sanitizer job had 19 conditional AVX-512 skips in its 259-case
group; the MLIR-disabled provider Release job had one. All 98 sanitizer
cases **after** the row → scalar switch ran. No missing client treated
as a pass. The gate was slower than on either earlier compiler head.
This is a routing comparison, not a controlled before/after build.

## First hosted scheduling trial

[#211](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413)
stacked on #210: H `028947ce`, B `ee363840`, M `19584fea`, common tree
`588d9f9c`. Push 3 + PR 17 executions; 40,479 runner-s; 709 queue-s;
9,630 s to the PR gate. Eight empty placeholders. The table compares the
**same names** after the same in-place switch. Durations in seconds.
For serial jobs sum printed case durations; for paired use CTest wall
time. Do not treat elapsed sums as CPU time.

| ASan control | 38 clients (sum) | 38 elapsed | Other 60 (sum) | Job |
| --- | ---: | ---: | ---: | ---: |
| [#208](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162860489019) serial | 2661.65 | 2661.65 | 2412.97 | 8198 |
| [#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817494) serial | 3530.60 | 3530.60 | 3202.20 | 10726 |
| [#211](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908203927) paired | 3665.09 | 2304.40 | 3203.42 | 9522 |

Compared with the preselected #210, clients were 34.73% shorter together,
3.81% longer summed, with similar serial remainder and 1,204 s lower job
time. Against #208, clients were 13.42% shorter but the **job was longer**
by 1,324 s, with a much slower remainder. No general speedup follows.

#210 and #211 had the same 3,306 CTest entries across 13 jobs (match
invocation, number and name after rejoining the partition). All 98
post-switch tests ran on both. Both had 19 AVX-512 skips earlier in
ASan. The pilot's **whole-matrix no-additional-skips target was missed**:
20 → 57 hardware skips. Debug and parameterized Release each added 19;
MLIR-disabled provider Release removed one. Those jobs did not opt into
the paired schedule. Keep #211 as a trial, not standalone clearance.
Require a new integrated run with the same inventories, all paired clients,
and review every hardware exception separately.

**Repeat on the combined head.** [#212 sanitizer job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098371)
(`36b1e972`): 7,389 s overall, no skips in any of its CTest
invocations. Same names per invocation as #210, including the 259-case
group before the switch (19 more executions here). After the switch,
60 serial tests took 2,417.27 s and 38 clients 1,798.81 s elapsed
(1,798.80 direct + 1,073.28 installed in individual durations;
longest client 339.19 s). Elapsed client time fell 49.05% relative to
#210, 32.42% relative to #208. Even the serial remainder ran 24.5%
faster here than on #210: do not credit the entire difference to pairing.

**Follow-up.** [Moving three installed clients](agent-reports/ci-asan-sdk-balance-v1.md#hosted-result-keep-the-bounded-move)
kept 101 tests after the sanitizer build switch (60 serial, 41 paired).
The #215 PR met the scoped wall-time gates. Timing variation in unchanged
serial work and the MLIR Release critical path limit conclusions about
end-to-end benefit.

## Release overlap: count both the clients and their enclosing jobs

[#212, OpenBLAS required](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098494)
on `36b1e972`: 2 s job queue, 5,727 s job including 5,147 s test step.
Serial remainder 418 in 3,514.02 s, paired 44 in 1,632.18 s, all
executed. Sum of individual client durations **increased** from
[2,581.28](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908204190)
to 2,654.51 s. The two longest were `typed_math_reuse_installed_relocated`
(224.99 s) and `typed_math_reuse` (218.82 s). Elapsed client time
fell 36.77% versus #211, 30.52% versus
[#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817703);
job time fell 708 and 182 s respectively. Same test names, different
hosts. This alone cannot qualify the other provider mode.

[OpenBLAS disabled](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098446)
started at 02:53:32 UTC on Dec 30. Installing the compiler tuple
(including index update) consumed 5,725 s. At 04:37:37 only 4,555 s
of the 10,800 s budget remained for validation **and** the separate
production build. Count the full job, not a hypothetical normal install.

That 10,815 s job ran the readiness check, all 419 serial tests and
39/44 clients, **not** the production build. The
[verdict failed](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/163065069703).
The compiler step included 357 MB fetched in 5,538 s. Slow data transfer
is observable; the particular cause or mirror at fault isn't established.

The [single job retry](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/163065563274)
on unchanged H/B/M queued 2 s and ran 4,345 s. Same compiler step:
29 s (3 s fetch). Readiness 0.15 s, then 419 + 44 with no skips:
2,629.57 + 1,204.44 s. The 44 summed to 1,960.04 s (1,204.42 direct,
755.62 installed). Longest: again reuse, 167.69 installed and 164.09
direct. Elapsed was 40.54% below the [#211 sum of 2,025.58](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908204153)
and 47.14% below [#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817635).
The production build ran and the [new verdict passed](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/163097624752).

Both modes cleared the [precommitted client threshold](agent-reports/ci-release-pairing-v1.md).
Of 3,306 matching entries vs #211, 38 previous skips ran and 19
[Debug AVX-512 entries](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098375)
still skipped. No new skips. Match the 14 copied successes by run, job
name, head, actual start, completion and step history, not by new ID.
Counting both attempts, #212 cost **more** than #211 and reached the
PR gate later. Accept the overlap, not a general latency or timeout claim.

## Watch both clocks as the stack grows

Selected **successful** historical ASan PR jobs. Each checked out M with
parents B,H and identical H/M trees. From the final serial CTest after
the schedule change: sum exactly the future 19 direct / 19 installed
[paired names](https://github.com/onlyxItachi/MatcoreDSL/blob/028947ce995205639ad0fb75b14a7cb338b75a56/.github/scripts/ci_paired_clients.py). Report
`driver.typed_math_iterate` and its installed variant separately: neither
is paired. No hardware skips in these jobs. Seconds, not forecasts.

| PR | B / H / M / tree | Job | Final tests | Pairable sums | Iterate |
| --- | --- | ---: | ---: | ---: | ---: |
| [#188](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52407050603/job/162109540216) | `5a14906d / 8316da75 / 3936826d / 488bce65` | 10715 | 101 | 2201.06 / 1276.09 | 87.87 / 72.77 |
| [#193](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52416688614/job/162141956289) | `c33e7525 / 5846ae28 / bd5d5f91 / 1e0a8e24` | 8154 | 101 | 1634.54 / 932.90 | 185.61 / 169.01 |
| [#199](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52434754731/job/162202918815) | `3bdcce2e / 3fde3c87 / 46805541 / 3a80c3c2` | 7934 | 101 | 1499.54 / 852.91 | 329.40 / 273.05 |
| [#201](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52441882927/job/162226676556) | `eda1af66 / b8cb5571 / 11ac44f8 / ccee01ce` | 8029 | 101 | 1489.20 / 846.74 | 445.08 / 335.50 |
| [#204](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52453637200/job/162265478872) | `2ef3cc63 / 81452854 / e7ee91de / bc6ade44` | 8446 | 103 | 1507.12 / 855.91 | 509.66 / 387.06 |

One job came within 85 s of the three-hour budget. Another's direct
iterate check used 509.66 of 600 s. At fixed client costs, overlapping
two lanes cannot save more than the shorter lane, and saves **nothing**
inside that individual test. Preserve the same-build schedule switch
and verify both clocks separately. The fixtures and runners differ;
these are not matched speedups, a sample of all attempts or evidence
that later split tests or stream instrumentation already passed.

## Why routing first

On the recorded #180–206 snapshot, 675 executions cost 1,936,948 runner-s.
Of these, 260 native or Windows push executions accounted for 897,278 s
(46.3%). This is **exposure**, not recoverable savings. Pushes included
distinct trees; routing has its own cost and main still runs after merge.

**Backlog, not a capacity estimate.** The same 675 executed job IDs
sum to 6,838,595 queued seconds. Sweep their UTC intervals from Dec 28
21:17:20 to Dec 29 14:01:19. Count each ID once, including retries,
excluding inherited copies. At most 40 jobs ran
simultaneously. At Dec 29 05:16:01 another 271 jobs had been
created but not started (118 push, 153 PR; 17 PR numbers).
6,683,742 queued seconds coincided with at least 32 jobs running.
These overlapping intervals include scheduling and dependencies,
not a subscription limit or a prediction of recoverable hours. Reproduce from the raw rows
retained by ID by summing the number of intervals covering each segment
between consecutive distinct timestamps, using half-open
`[created, started)` for queue and `[started, completed)` for work.

- [#199, last PR job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52434754731/job/162202919118):
  created 1 s after the first PR workflow, waited 22,595 s, ran
  7,499 s. Historical jobs only, not admission against a new base.
- [#210](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52633953196/job/162883817494)
  to [#211](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52642683413/job/162908203927):
  sanitizer determined both gates. Of 1,769 s less elapsed, 565 s came
  **before** sanitizer started (665 vs 100); 1,204 s from its duration.
  Both verdicts finished 8 s later.

In #210 and #211 the penultimate PR test job finished 3,985 and
3,045 s before sanitizer. A reasonable place to start the next
compatible wave is this low-concurrency tail, not a burst of updates
to every sibling. Check live queue and other post-merge work first.
Revalidate the actual base and tree at integration.

Step medians (seconds), successful first-attempt jobs, both events, MLIR
enabled with OpenBLAS off. Compute each column independently with the
offline audit above; columns need not sum to the median job duration.

| Job | n | Setup | Configure | Build | Test | Mixed | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Release scalar | 52 | 51 | 4 | 412.5 | 6,093 | 86 | 6,646 |
| Debug | 52 | 49.5 | 5 | 411 | 2,928.5 | 0 | 3,404.5 |
| ASan + UBSan | 39 | 47 | 5 | 565 | — | 7,338 | 7,994 |

For sanitizer specifically the table excludes 12 cancelled and one
failed first attempt (138,231 runner-s); the all-52 median was 8,334 s.
Failures are included in the snapshot total, not qualification.

**The setup tail matters.** In the same snapshot, use executed IDs only,
all Release rows, step name exactly `Install the audited compiler tuple`.
Among 311 successful steps (not necessarily green jobs), median 38 s,
nearest-rank p95 57 s, p99 2,005 s. Seven over ten minutes account for
13,392 of 25,278 s. Each log shows a 357 MB archive fetch; these fetches
alone total 12,655 s. Step/fetch seconds:
[1146/1108](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52389296362/job/162049482609),
[2005/1918](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52405667107/job/162104875604),
[2272/2124](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52407761421/job/162111920312),
[2429/2350](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52412237109/job/162126888933),
[3347/3259](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52428354689/job/162181365597),
[606/508](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52433447759/job/162198510842),
[1587/1388](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52450132939/job/162253955274).
The longest gaps between consecutive APT download notices in those
transactions were between Ubuntu GCC and CPP entries. APT can overlap
sources. This is not per-package attribution, nor evidence an LLVM
cache alone would solve the stalls. Keep the ELF32 multilib probe.
Three other steps failed and [one cancelled after 10,808 s](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52455008955/job/162269961493)
during index setup, **before** the archive download. No compiler or
test result there. Track provisioning separately from client pairing.

The [four-event Release trial](agent-reports/llvm-provisioning.md#decision-after-four-events-remove-the-mirror-override)
did not justify changing mirror priority. Keep the separate index and
install clocks. Runner image and actual host matter even within one matrix.

**Cache decision.** With Clang 21.1.8 and ccache 4.12.3 on Linux x86-64,
two local Release Ninja commands (`ClosedRegionProgram.cpp` and
`MatcoreContractionModel.cpp`, research build `9a9af210`) each produced
a cold miss, direct hit, miss in a separate namespace, then matching
uncached bytes. Content-based compiler check, isolated initially empty
cache, no sloppiness, only object/depfile destinations changed. This
shows the mechanism, not a hosted time win. Before enabling persistence,
measure restore/save plus compilation against clean controls, partition
by trust, target, toolchain and dependency content, flags, sanitizer,
provider and schedule. Do not restore SDKs, generated code or build trees
as proof. Keep clean validation, Linux tuple checks and Windows archive
verification. Median setup was less than 1% of median Release or ASan
occupancy. No pinned Linux image or compiler cache promoted.

**Pinned toolchain control (Windows only).** Four concurrent main pushes
in the Dec 27 21:40–21:46 UTC launch window all logged a cache miss
before the first save. In launch order, download / verify-and-extract /
post-cache seconds:
[7/67/22](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52175555767/job/161340607541),
[5/49/5](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52175701615/job/161341086630),
[4/53/4](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52175826653/job/161341489014),
[5/56/3](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52176117409/job/161342431250).
Only the second saved; the others could not reserve that key. The
49 executed Windows jobs in the #180–206 snapshot all skipped the
download via the exact-key condition. Median restore 10 s, median
authentication and extraction 53 s. The old workflow blob `1dc581ef`
and [new workflow](../../.github/workflows/mdslc-windows.yml) have
the same archive checks; [#208 restored that key](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162860488905).
The 942,595,749 B cache envelope is **not** the 942,572,476 B LLVM
payload. Keep the payload length, SHA-256 and post-extraction toolchain
checks on both paths. No matched cache win, Linux extrapolation or
justification for a cached extracted tree.

**Bounded parallel trial (not hosted).** Local Linux x86-64 HX 370,
two physical cores (2,3), Clang/MLIR 21.1.8, Debug -O1 ASan+UBSan,
OpenBLAS off, scalar from the start, CTest 4.3.2. On the same warm
research build `43cbb1e7`, compare `ctest -R '^driver\.typed_math_(vector|scalar)$'`
at `-j1` vs `-j2`. AB then BA, exclusive machine phases, no installer.
Times around CTest: 76.60 → 41.01 s and 40.96 ← 76.29 s. Both exceeded
the preset 10% elapsed improvement, added 5.2% / 3.9% process CPU
(limit 15%), no swap change, minimum 6,831 MiB available RAM. All eight
cases passed; the six bundles' math IR, objects and control IR matched
across samples. This measures two direct tests, not compiler performance.

On the [#187 sanitizer job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52405667107/job/162104875036),
the pair took 64.91 + 60.38 of 8,293 runner-s. Even perfect overlap
of this pair alone saves at most 60.38 s at fixed durations. The eleven
non-serial typed-math directs totalled 681.26 s (ideal two-worker saving
at most 4.1% of that job). Timing a larger group needs its own evidence.

**Parallelism decision.** Do not split the in-place schedule change
or run all installed tests in parallel. Installation updates shared
build manifests and some clients deliberately replace archive members.
Isolated test roots alone do not justify sharing an SDK. Start with a
matched run of independently audited direct/relocated tests on one build,
using at most one installer. Require identical registrations, environment,
per-test limits, artifacts, switch checks, skips and failure propagation;
measure peak memory, occupancy and completion before changing defaults.
