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
3. Only first-attempt PR runs share a per-PR concurrency group. A synchronize
   can cancel previous work; GitHub does not guarantee arrival order.
   Check the newest run after a rapid update. Reruns are isolated but
   [reuse the original ref and SHA](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/re-run-workflows-and-jobs).
   Re-evaluate the actual merge tree and gates after a retarget or base
   movement. Never infer that a stale green badge tested a new base.
4. If routing or propagation fails, stop dependent integration. Restore the
   five workflow files together from the pre-routing revision
   `53d1fa0324e11612378615879e2f0b089260b9f0` in a reviewed change, preserving
   later payload fixes. Requalify both events before relying on them.
   Do not use force pushes or branch-setting overrides to recover CI.

For cost measurement, use the [offline timing audit](agent-reports/ci-costs-v1.md).
Its completion time is not proof of the expected suite or checkout.
