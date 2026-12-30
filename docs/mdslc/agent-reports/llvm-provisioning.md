# LLVM package provisioning on Ubuntu 24.04

The hosted [native](../../../.github/workflows/mdslc-native.yml) and
[ARM64](../../../.github/workflows/mdslc-arm64.yml) jobs lost useful
qualification time **before compilation**:

- GPG `add_keyblock_resource` for LLVM Noble and apt exit 100 on
  [main](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52405826574/job/162105398143),
  [native without MLIR](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52407050603/job/162109540399)
  and [ARM64](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52421931388/job/162159772749).
- [Temporary name resolution failure](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52406833480/job/162108806566)
  downloading libclang-rt-21-dev.

The old download-to-tee pipeline could install incomplete bytes before
validation; a final successful tee alone is not proof of transfer. The
failed runners did **not** preserve key bytes. These logs do not establish
that a particular truncated transfer caused any GPG error.

[Provisioning](../../../.github/scripts/mdslc-apt.sh) now stages bounded,
HTTPS-only fetches, verifies the single public primary against
[LLVM's published fingerprint](https://apt.llvm.org/), and installs only
a public export in the archive-specific signed-by keyring. Key rotation
requires review. APT retries transports but still requires successful
metadata and package verification. An unrelated mirror failing to update
can also fail this job. No alternate toolchain, version relaxation,
test filtering or automatic retry of compiler/test failures.

Local checks on `85d1b257aedab11cfc879ca5db0330ed7c1555a5`: Bash syntax, ShellCheck, workflow
parsing and inspection of package lists and selectors. Thirteen offline
scenarios used real GnuPG, a locally retrieved public LLVM key and
intercepted downloads and privileged commands. Normal and ARM sources
matched; empty, wrong, truncated, duplicate-primary, failed or interrupted
downloads stopped before installation. Mock update/install successes,
propagated apt failures and an invalid subcommand were checked separately.
Receipt SHA-256: `8c9305118aea2e2dfbdd77c5c215f038b932893513772fa0b7c167c7bfda752c`.
These were **not** real root installs, hosted results or proof of improved
availability. Original failures remain failures on the old revisions.

## Independent application to the CI routing stack

The native Release, Debug and sanitizer jobs now time the package-index
refresh separately from archive installation. This distinguishes a stuck
index update from a slow install without interrupting dpkg or skipping
a failed refresh. Transport timeouts do not bound total package time. In
[the Release retry case](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52628358678/job/162860489103)
the original combined step took 2,468 s, including a 39m06s package fetch.
That job ran out of time; its later successful retry is separate evidence.

At `1d72e58dae48a7ea7b85d730672edb05a5baed70`, the eleven provisioning
payloads match the previous repair after rejoining the four split steps.
ARM64 keeps its pinned tuple. The 13 offline checks passed again, as did
Bash, ShellCheck and workflow lint. All nine accounting tests passed:
a synthetic 7 s update plus 3 s installation counts as 10 s of setup
(the previous classifier counted only 3 s on the **split** input), and
a failed update prevents a successful gate time. Compare historical
combined clocks with the sum of both steps, not installation alone.
No change to the job or test time limits, selection, or instrumentation.

## Respect runner-specific failover

[Release OFF](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/162987098446)
spent 5,725 s in the original combined step, including 5,538 s fetching
357 MB. The 3 h limit expired after only 39/44 clients. On the very same
head the [replacement job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52666421577/job/163065563274)
took 29 s in that step. Neither attempt used the change here.

The failed job reports image 20261129.29.1. Its
[APT setup](https://github.com/actions/runner-images/blob/869a8c5bac4db14fb1aa56a3a3aa28db5b23e253/images/ubuntu/scripts/build/configure-apt.sh#L16-L42)
intentionally sets one retry and a 15 s inactivity timeout for amd64 with
mirror failover, three and 30 s for Noble ARM64 without it. Drop the earlier
proposed 4/30 override. Report the actual settings, preserve the update
error gate and do not wrap installation in a timeout. An idle timeout
cannot bound a slow but progressing transfer; see the analogous
[runner-images report](https://github.com/actions/runner-images/issues/14823).

## Bounded Release mirror trial (#207)

Test a **priority**, not another package source. In the two full MLIR
Release rows only, try HTTPS archive before Azure HTTP during the index
update and the common compiler install. Leave the other four Release
rows on runner defaults. All six request the same initial packages. Use
the runner order for later MLIR and SPIR-V installs and all other jobs.

Require [GitHub-hosted](https://docs.github.com/en/actions/reference/workflows-and-actions/variables)
Linux x64, Noble, the active mirror URI and exactly the
[runner's three Azure entries](https://github.com/actions/runner-images/blob/869a8c5bac4db14fb1aa56a3a3aa28db5b23e253/images/ubuntu/scripts/build/configure-apt-sources.sh#L16-L33).
[Lower numbers go first](https://manpages.ubuntu.com/manpages/noble/man1/apt-transport-mirror.1.html).
Keep security third. No URL, repository signature or key changes.
On each ordinary exit verify the original order or restore it from the
exact trial state. Fail on unexpected content or failed restoration.
An uncatchable termination can discard the disposable VM before cleanup.
AWS, ARM, unrecognized and self-hosted layouts keep their own defaults.

**Stop rule, recorded before launch.** Examine the first four full CI
events starting with this PR, including main pushes and failures. Retain
all attempts. Record per job the selected order, actual Ubuntu hosts in
the APT log, update and common install times, solver/download summary,
restoration and job result. Keep mixed and unactivated runs separate.
For each event compare the median of both active jobs against the other
four, summing both steps in each job. Do not use the different CTest
times or average only the successful attempts.

- Block on a bad restore, package/verification change, lost execution or
  failed required check. Stop the trial for a treated setup over 600 s,
  or a treatment median over both 1.5× control and control + 10 s.
- Review after four events, or earlier on a stop. Unless the measurements
  support retaining this order, remove the flags and helper functions in
  a normal reviewed change. Leave the verified LLVM key, strict refresh,
  runner retries and separate step clocks intact. This small nonrandom
  comparison does not estimate tail probability or prove a speedup.

## Decision after four events: remove the mirror override

Return all rows to runner defaults. **No demonstrated win.** In the only
active event with four Azure-mirror controls, setup medians were 46 vs
45 seconds. No active setup crossed the stop limits. Mixed control
mirrors in the next two events and no activation in the fourth do not
justify retaining the extra runner-image assumptions, privileged edits
or restoration path.
This decision neither estimates rare stalls nor blames an endpoint.

| Event | Release checkout / tree | Active pair median (s) | Four controls median (s) |
| --- | --- | ---: | ---: |
| #213 PR | `1de1b111 / e3d96b02` | 46 | 45 |
| #213 main | `5640ba52 / e3d96b02` | 41.5 | 32.5 (one EC2) |
| #214 PR | `9202d5dd / 64f354ee` | 44.5 | 36 (one EC2) |
| #214 main | `a1d5a8df / 64f354ee` | — | 42 |

The two **assigned** jobs on #214 main took 33 and 34 s but both reported
an unrecognized layout, unchanged. Do not score them as active. All 24
Release jobs succeeded on attempt 1. The links below are job logs, not
a claim about the enclosing sanitizer or integration verdict.

All used Ubuntu 24.04 image `20261129.29.1`, Acquire retries 1, HTTP and
HTTPS timeouts 15 s. Both steps logged the indicated Ubuntu host:
`azure.archive.ubuntu.com` (Azure), `archive.ubuntu.com` (archive), or
`us-west-2.ec2.archive.ubuntu.com` (EC2). Each of the six active jobs
confirmed restoration after **both** steps. Later installs stayed on
defaults. The common install logged the same 92 package entries including
versions, 357 MB, 47 upgraded, 45 new, zero removed, 1190 MB additional,
Clang 21.1.8 (`2078da43e25a`). Not upgraded: 207 on EC2, 210 elsewhere.

Full = assigned, off = MLIR disabled; row and pattern are alternate
MLIR schedules. +/− means OpenBLAS required/disabled. Step times come
from the Jobs API. Fetch is APT's **included** archive download time,
not a third term, and includes multiple repositories.

| Event | Row | Job | Host | Index + install (s) | Fetch (s) |
| --- | --- | --- | --- | ---: | ---: |
| 213 PR | full − | [163384795354](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795354) | archive | 6 + 31 | 7 |
| 213 PR | full + | [163384795145](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795145) | archive | 11 + 44 | 17 |
| 213 PR | off − | [163384795339](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795339) | Azure | 7 + 296 | 271 |
| 213 PR | off + | [163384795400](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795400) | Azure | 8 + 41 | 6 |
| 213 PR | row − | [163384795062](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795062) | Azure | 7 + 34 | 7 |
| 213 PR | pattern − | [163384795203](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52785391147/job/163384795203) | Azure | 6 + 29 | 6 |
| 213 main | full − | [163459278782](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278782) | archive | 10 + 30 | 4 |
| 213 main | full + | [163459278821](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278821) | archive | 8 + 35 | 13 |
| 213 main | off − | [163459278774](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278774) | Azure | 8 + 22 | 3 |
| 213 main | off + | [163459278819](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278819) | EC2 | 11 + 24 | 2 |
| 213 main | row − | [163459278832](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278832) | Azure | 8 + 21 | 4 |
| 213 main | pattern − | [163459278886](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807122024/job/163459278886) | Azure | 6 + 66 | 33 |
| 214 PR | full − | [163461351006](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461351006) | archive | 8 + 35 | 12 |
| 214 PR | full + | [163461350886](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350886) | archive | 10 + 36 | 16 |
| 214 PR | off − | [163461350902](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350902) | EC2 | 14 + 31 | 3 |
| 214 PR | off + | [163461350922](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350922) | Azure | 6 + 33 | 2 |
| 214 PR | row − | [163461351008](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461351008) | Azure | 8 + 25 | 5 |
| 214 PR | pattern − | [163461350842](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52807720275/job/163461350842) | Azure | 8 + 24 | 3 |
| 214 main | full − | [163542531857](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531857) | EC2 (inactive) | 8 + 25 | 4 |
| 214 main | full + | [163542531998](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531998) | EC2 (inactive) | 8 + 26 | 4 |
| 214 main | off − | [163542531828](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531828) | Azure | 7 + 32 | 4 |
| 214 main | off + | [163542531898](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531898) | Azure | 7 + 101 | 82 |
| 214 main | row − | [163542531795](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531795) | Azure | 8 + 37 | 5 |
| 214 main | pattern − | [163542531806](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/52831596667/job/163542531806) | Azure | 7 + 30 | 5 |

Rollback scope: remove only the two assignments, their step environment
and the priority helper from `6554ea6e`. Keep the LLVM signing-key check,
strict update, runner-specific retries, split clocks, all tests and limits.
The restored script matches `6554ea6e^`. A local offline replay verified
13 cases including wrong/multiple keys, interrupted download and package
failures, using mock network and elevation functions. The original mock
receipt still expected the four pre-`78626865` command lines with forced
timeouts. The replay uses the post-`78626865` expectations; no package
was installed locally. Replaying a working-tree comparison on the committed
rollback initially failed: the expected assignments were no longer in
`HEAD`. Compare against the actual base `a6c12956`, not the candidate,
when reproducing the inverse. Future transport changes need a new controlled
sample, including inactive hosts.
