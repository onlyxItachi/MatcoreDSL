# Offline Actions timing audit (#207)

From the repository root, using only the Python 3 standard library:

```sh
python3 -IB .github/scripts/test_ci_costs.py
python3 -IB .github/scripts/ci_costs.py ../actions-cohort-180-206-20261229.json --summary
python3 -IB .github/scripts/ci_costs.py ../actions-cohort-180-206-20261229.json
```

## Receipt contract

Freeze the PR numbers and head SHAs. For each SHA collect **all pages** of
`GET /repos/onlyxItachi/MatcoreDSL/actions/runs?head_sha=SHA`, then for each
distinct run collect all pages of `actions/runs/ID/jobs?filter=all`. Keep
both events and all attempts; reconcile page totals and PR attribution,
reject changing attempts or ambiguous shared heads. Retain the raw data
outside Git. Do not substitute the latest attempt for the full history.

Input: JSON `{"schema":"mdslc.actions.v1","observed":"…","runs":[[run,jobs],…]}`.
Use UTC whole seconds (`YYYY-MM-DDTHH:MM:SSZ`) for API timestamps.

- Run keys: `pr` number, `h` head SHA, `i` run ID, `a` latest attempt, `c`
  conclusion or current status, `n` workflow name, `e` event, `t` created_at.
- Each job: `[id,name,head_sha,run_attempt,created_at,started_at,completed_at,status,conclusion,labels,steps]`.
  Each step: `[number,name,started_at,completed_at,conclusion]`.

## Reading the report

`--summary` emits additive totals. Full JSON retains each run and measured
job, with PR totals grouped by **both** PR and head. Missing counters are zero.
For a job created after it started, require a previously measured success
from a lower attempt in that run, same name and SHA, identical fields from
start through steps, finished by creation. Map its ID to the original in
`copies`; otherwise reject the anomaly. Real retries, failures and cancellations
count. Incomplete jobs without an end are counted separately, never estimated.

- `runner_s`: end minus start. Not billed minutes or elapsed time. `queue_s`:
  start minus job creation, a wait proxy, not proof of runner saturation.
  `first_dispatch_s`: first-attempt job creation minus run creation. These
  job sums overlap; neither dependency delays, retry decisions nor time before
  workflow creation can be isolated from this data.
- Completed rows without steps are not timed. GitHub may give skipped jobs
  negative one-second intervals and cancelled-before-start jobs plausible
  positive intervals. Count those as `skipped_jobs` and `unmeasured_jobs`
  respectively. A success without steps is inconsistent. For a routed run
  with placeholders, inspect the actual integration verdict, expected matrix
  and hygiene finish separately; the generic all-listed metric stays null.
- Setup, configure, build and test use exact step labels. Test steps can
  compile fixtures. Explicit combined steps (including the ASan rebuild,
  OpenBLAS provider and Windows configure/build/tests) are mixed. Other
  steps remain separate. Gaps and skips are unallocated; overlapping or
  out-of-job active steps leave the entire job unallocated.
- `time_to_last_listed_success_s`: earliest listed workflow creation to last
  job finish, **not** summed runner time. Null for non-successful runs,
  incomplete attempts, differing job-name sets or unsuccessful final jobs.
  It cannot detect a silently omitted workflow or truncated single attempt.
  It proves neither required-check coverage nor the merge-preview tree.

Local check: six synthetic tests and the 2026-12-29 snapshot
(`a44d98a0b717e01ca4ded15ff12bc9066efc5043728ac825de9c34699a4e7153`).
709 rows minus 34 copies yielded 675 executions including five retries.
All phase partitions and both aggregate levels reconciled. No network
capture, CI execution, billing analysis or savings claim here.
