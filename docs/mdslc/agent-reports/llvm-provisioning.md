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
