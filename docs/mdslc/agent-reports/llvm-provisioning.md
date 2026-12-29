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
