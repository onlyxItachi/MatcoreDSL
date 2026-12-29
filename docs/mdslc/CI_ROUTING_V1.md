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
