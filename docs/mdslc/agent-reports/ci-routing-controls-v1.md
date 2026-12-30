# CI routing controls (#207)

Run `python3 -IB .github/scripts/test_ci_route.py` on Linux with Git. The plan
CLI reads synthetic event files against real, temporary two-parent merges.
Cases include mismatched parents/ref/checkout, divergent trees, mode and
content changes, a 303-path mixed diff, and protected, release, ambiguous
and manual events. The verdict tests independently prescribe all seven job
results per route, then change or remove one at a time.

Local Python 3.14.3 / Git 2.53.0: the final suite exposed 22 failures on
`34c16ff5`. Fourteen equal-tree PR cases hit Git exit 129 (`diff-tree -rz`
needs separate `-r -z` arguments); seven malformed push payloads incorrectly
deferred validation, and absent ref protection raised instead of selecting
`post`. All nine test methods passed with only the test module's `SCRIPT`
path redirected in memory to the corrected classifier (Git blob
`56f9a68274152d281c7fb219ffb1d9d9ea0d9e86`). Integrate those fixes first.

These fixtures do not exercise Actions scheduling, job matrices, actual
required checks or hosted checkout. They establish no timing savings.
