# P6 timing-method preparation

Status: implementation and qualification in progress; **no collection result**.

## Starting point and scope

Canonical source: `344c254e98ab4b36744c262320c68857b2d5041f`, the normal merge
of PR #127. Its compiler tree is
`769aa13271479540f852201631d0604ead603c05`, unchanged from the qualified
engineering checkpoint `30112dcbe9d7d3df69c563b5fd56a06cb6c0a829`.
PR #127's 14 retained hosted jobs passed on its exact head; its deliberately
cancelled duplicate push jobs are not passes. The saved engineering repairs
and their independent reviews remain in the
[integration report](bounded-repairs-integration-20261126.md).

[Issue #108](https://github.com/onlyxItachi/MatcoreDSL/issues/108) is a bounded
measurement-method experiment, not a compiler optimization or a benchmark
ranking. P1/P5 source, protocols and results stay immutable. No runtime,
generated-code authority, mathematical permission, provider/default policy,
GPU/SPIR-V path or public API is changed.

## Pre-data decisions and rejected alternatives

- Use one authenticated explicit `3,5` strict source-request instance and one
  same-request numerical control. Controller labels A/B name exactly the same
  executable, arguments, environment, working directory and CPU affinity.
- The H control changes K from 35 to 140, keeping M=33, N=37 and 512 returned
  Results. It adds mathematical terms **and** source read/copy/allocation work;
  this is composite workload sensitivity, not isolated GEMM throughput or an
  expected fourfold latency. Doubling retained calls was rejected because it
  also changes the retained Result population.
- Use the arithmetic mean of all five measured batch means, with one separate
  warmup. This retains scheduler stalls in the estimand. A median was considered
  but not selected; neither statistic would establish independent launches,
  individual-call tails or continuous exclusivity.
- Freeze both orders and both blocks before collection. Discovery pairs are
  AB, HA, AH, BA; confirmation pairs are BA, AH, HA, AB. Neither a failed contrast
  nor an unfavorable first block permits dropping the confirmation block.
- Fixed engineering discrimination goals are a null ratio within [10/11,11/10],
  H/A at least 3/2, contrast variation at most 6/5 across orders/blocks, and
  base-process mean variation at most 6/5. These are not confidence bounds and
  were not fitted to new measurements. Every measured interval must reach 1 ms;
  the warmup is retained/verified but is outside that floor and the estimand.
- A K contrast alone cannot identify a bad timing interval or a CPU-only clock.
  Use source/binary/loaded-leaf checks, raw parent/child CLOCK_MONOTONIC windows,
  and the same clock helper around a one-shot blocking probe in endpoint
  correctness processes. The probe is not a measured source-call contrast.
- Preserve observed host checks without claiming the owner acknowledged a quiet
  machine. Child environment is a closed, secret-free allowlist. No system
  settings change and no continuous exclusivity or hostile-host attestation.
- The frozen collection has 16 measurement processes and two endpoint controls,
  20 seconds per process, 180 seconds overall, and explicit payload/raw/artifact
  caps. Identity failure is not noise; an authentic recorded resource refusal
  preserves its prefix and unrun suffix. No retry-until-pass or P5 rescue.

The detailed executable contract and synthetic falsifiers belong in
[`source_timing_method`](../../../compiler/benchmarks/source_timing_method/README.md).
Two explicitly selected GPT-6.2 Astra Ultra agents separate implementation and
adversarial review. Their judgments are not a substitute for native validation
or a controlled model comparison.

## Qualification ledger

No performance samples have been collected. At harness implementation
`b682545f99213947daf141dce31fb1b38ffe6355`, dedicated race-test follow-up
`5e5b6334d37725be7d87e1342517e93f59b8696b`, and independent review
`028c613d360095c9e05ce7665074a3f4d1c6e13b`, the root repeated all six self-tests
and all 27 independent synthetic tests with `/usr/bin/python3` 3.14.4: all
passed. These do not constitute native preparation or performance evidence.
The review records rejected self-catalog, refusal and deadline-crossing cases.
Fresh canonical SDK validation, source/installed execution, generated-code
inspection and final independent preparation review remain collection gates.

The fresh producer build is isolated under
`/var/tmp/mdslc-p6-producer.q5Ujn4Mg`; raw build/test logs and any later SDK
inventory are retained there. It uses clean canonical main, coherent
Clang/LLVM/MLIR 21.1.8, Release, native/closed-region support, scalar stock
schedule, OpenBLAS/GPU issuers disabled and Ninja `-j2`. The fresh 589-step build
succeeded and the five narrow toolchain/old-harness/contraction/generated-CPU
tests passed (zero skips). The full 347-test suite is still in progress.
Installation was moved, not duplicated, from `stage-sdk` to `relocated-sdk`;
the relocated driver reports the expected uninstrumented 21.1.8 tuple. This
version check is not source-to-executable qualification.

Producer observation: `producer.json` SHA-256
`f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387`.
Relocated SDK inventory digest:
`310765004f113ca850025d05a9618733b4e6528b2df81b210f4d84ffb0022ee3`.
That observation binds build/configuration/install/narrow-test logs and
explicitly requires the separate full regression and preparation gates. It is
not a hostile-origin credential or an authorization to import executable code.
