# P6 timing-method preparation

Status: local preparation/regression gates complete. The one frozen collection
and its separate disposition are recorded in the
[P6 result](../../performance/cpu/source-timing-p6-2026-12-03.md).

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

Before collection, at harness implementation
`b682545f99213947daf141dce31fb1b38ffe6355`, dedicated race-test follow-up
`5e5b6334d37725be7d87e1342517e93f59b8696b`, and independent review
`028c613d360095c9e05ce7665074a3f4d1c6e13b`, the root repeated all six self-tests
and all 27 independent synthetic tests with `/usr/bin/python3` 3.14.4: all
passed. These do not constitute native preparation or performance evidence.
The review records rejected self-catalog, refusal and deadline-crossing cases.
Fresh canonical SDK source/installed execution, generated-code inspection and
independent preparation review subsequently passed as recorded below. Full
regression and branch registration also passed before collection.

The fresh producer build is isolated under
`/var/tmp/mdslc-p6-producer.q5Ujn4Mg`; raw build/test logs and any later SDK
inventory are retained there. It uses clean canonical main, coherent
Clang/LLVM/MLIR 21.1.8, Release, native/closed-region support, scalar stock
schedule, OpenBLAS/GPU issuers disabled and Ninja `-j2`. The fresh 589-step build
succeeded and the five narrow toolchain/old-harness/contraction/generated-CPU
tests passed (zero skips). The full 347-test suite passed with zero failures,
zero disabled tests and zero skips in 1409.99 seconds, including the dedicated
generated-code sanitizer controls. The branch was separately reconfigured in
the existing `build-null-maps-release` directory: both new P6 registrations and
the unchanged P1/P5 registrations passed, 4/4 in 6.33 seconds, zero skips.
No second compiler build was needed for these source-only test registrations;
the canonical producer suite does not pretend to include the new tests.
Installation was moved, not duplicated, from `stage-sdk` to `relocated-sdk`;
the relocated driver reports the expected uninstrumented 21.1.8 tuple. This
version check alone is not source-to-executable qualification.

Producer observation: `producer.json` SHA-256
`f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387`.
Relocated SDK inventory digest:
`310765004f113ca850025d05a9618733b4e6528b2df81b210f4d84ffb0022ee3`.
That observation binds build/configuration/install/narrow-test logs and
explicitly requires the separate full regression and preparation gates. It is
not a hostile-origin credential or an authorization to import executable code.

## Actual untimed preparation

Harness `29acc3e606ecaac508bfe31c98dadeadb7517f2c` produced
`/var/tmp/mdslc-p6-producer.q5Ujn4Mg/prepared-v1` in one untimed preparation:
30 direct commands, 174,342 raw bytes, 484,690 generated bytes, and
17.604392290 seconds from its retained clocks. The source-time `3,5` executable
passed 442 preflight checks; the same-request connected control passed all
68 cases / 111,292 checks. Neither `--measure` nor the blocking endpoint probe
ran during preparation. The existing relocated SDK supplies the compiler and
runtime; no compiler or library was rebuilt by the offline audit.

Prepared record SHA-256:
`23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813`.
Prepared seal SHA-256:
`32472c2ea9dbdfabf1894da25730793de7e18f87246ba7558960e9226db10b1c`.
Frozen plan SHA-256:
`10c8748c4a41f2f178da7df711d2b0f8becce018504bbda2506f33a229e6ee79`.

The root's offline replay passed. The independent reviewer separately checked
the entire payload, SDK/tool/source identities, actual ELF relocation/code
joins and ownership/clock boundaries, then rejected ten in-memory mutations.
The [independent report](source-timing-p6-independent-review-v1.md), recorded
in `480a978747e9d2fa581c2b9170c0b4bbce33ae06`, accepts this preparation only.
It does not qualify an unrun timing experiment, future source variants, other
machines, or hosted CI. The review commit changes documentation, not the frozen
harness or prepared binaries.

Final producer regression log / JUnit SHA-256:
`890b2901bb31eb68ce4381579a164375f4a41c4b2425516f92e1d6cfade66206` /
`ecedd3356e804d06ac864adff90fff9ed8bf9beb69c2c04a1943151795b13e73`.
Branch method regression log / JUnit SHA-256:
`23e2e115a0421aa7e2008aa9ef082823460cc9356af21996dadf28a31796835a` /
`5057b8df664868322a43850b954ce2cec311ec2d0f4e740228502408cec448eb`.
Repository hygiene and whitespace validation also passed. Hosted CI remains a
separate exact-head integration gate, not an inference from local results.
