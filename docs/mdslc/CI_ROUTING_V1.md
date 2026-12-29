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
Its completion time is not proof of the expected suite or checkout.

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
The workload and service conditions differ: no fixed speedup implied.

The [older revision](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628594069)
was cancelled. Its required verdict failed, waited 664 s and ran 5 s.
The replacement's plan was created 671 s after the PR workflow, then
queued another 37 s. Those are separate delays. This exposed a cost of
holding a PR concurrency group around an always-run verdict.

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
