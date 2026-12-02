# P6 independent protocol and evidence review

**Provisional, before collection.** A synthetic pass is not authority to time
the workload. The experiment is Issue [#108](https://github.com/onlyxItachi/MatcoreDSL/issues/108),
against producer `344c254e98ab4b36744c262320c68857b2d5041f`. The reviewer wrote
the [independent tests](../../../compiler/benchmarks/source_timing_method/adversarial_tests.py),
not the collector, timed source, compiler, or estimator.

## What could make a wrong method look right?

- A constant clock passes a null comparison; a clock watching only a sleep
  phase also passes a sleep-only comparison. A thread-CPU clock could distinguish
  K=35 from K=140 while missing descheduling. Endpoint controls use the same
  monotonic helper and an independently issued one-shot relative sleep. The
  20 ms check is one-sided; an interruption is not retried. This is a clock
  behavior check, not calibration or a measurement of the source region.
- A clock around construction of the input fixture/expected-output oracle
  could respond to K without timing a source call. Correct answers and favorable
  ratios cannot establish interval placement. The required interval is after
  owner-vector reserve and before verification, encompassing 512 complete calls
  and Result moves; all Results remain owned at the stop. The actual emitted
  host, requested leaf and loaded objects must match the pinned preparation.
- K changes the layout extents and snapshot/copy/allocation work as well as the
  strictly increasing contraction. The output/owning Result extent is unchanged.
  The control challenges composite workload discrimination; it neither isolates
  GEMM cost nor predicts fourfold latency. Fixed integer inputs make some
  incorrect floating-point transformations indistinguishable on the timed
  cases; preparation must qualify strict arithmetic independently.
- Null labels A/B must remain controller-only, not arguments, environment,
  working directories or distinct builds. Identical output hashes cannot
  identify which run produced a null transcript. Absolute child monotonic
  ticks, parent launch windows and PID joins are necessary. They bind evidence
  under trusted host/collector assumptions, not against an adversary able to
  synthesize all clocks, executable bytes and receipts.
- The arithmetic mean includes every measured batch; it is not an
  individual-call quantile or a confidence interval. Choosing successful
  directions, omitting rare scheduler stalls, using medians, or pooling only a
  favorable block changes the question. Discovery and confirmation are separate
  fixed blocks on one host, not independent-host replication. Fixed thresholds
  test only the declared coarse sensitivity; a uniform scale error can leave
  ratios unchanged.

## Pre-data clarification and synthetic evidence

The 1 ms floor applies to **all five measured aggregates in every launch**. The
one warmup is retained and must pass ordering, identity and numerical checks
and have positive wall duration, but it is excluded from the floor and
estimand. The integration owner resolved this point before any P6 data.
Thread CPU and context switches are diagnostics, never rescue or exclusion
criteria. No P1/P5 qualifying or rejected observations were used to choose the
thresholds.

The independent fixtures spell out all 16 roles and reconstruct exact rational
process means and contrast vectors without calling the implementation for the
expected answer. Tests exercise equality and one-nanosecond boundary violations,
late-confirmation/one-direction failure, a mean-changing scheduler stall that a
median hides, cross-block baseline drift, and per-aggregate floor failure.
Native synthetic rows exercise changed PID/clock/units, out-of-window/replayed
and overlapping intervals, changed Result retention and work/hash counts,
missing/relabelled rows, a short blocking probe, and nonzero switch counts.

The separate output oracle uses integer multiplication and checks every
increasing-K prefix in the exact f32 range, then uses `struct` for binary32
encoding and an independent ordered FNV reconstruction. For every cutoff
35..139, at least one tested K=140 output differs from that truncated prefix.
Likewise removing any *single* term index in [35,139] changes at least one
output. These are mathematical falsifiers, not dynamic instruction counts or
evidence that arbitrary cancelling substitutions are identifiable.

## Reviewer findings and disposition

The reviewed harness implementation is `b682545f99213947daf141dce31fb1b38ffe6355`;
the owner-only synthetic extension `5e5b6334d37725be7d87e1342517e93f59b8696b`
does not change the collector/estimator/source. The reviewed physical timed-source
digest is `4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d`.
Two pre-data changes to that source strengthened the monotonic conversion and
captured actual `sizeof(Result)` in untimed preparation. The invalidation of the
independent source digest was observed; the new bytes were reviewed before
advancing the pin. The source-order/clock check, compressed assembly and SHA
joins support qualified source/instance identity; none attests a hostile host.

The review caught and the harness corrected these concrete ambiguities:

- Distinguish an exact, closed null environment from P1's partially recorded
  inherited environment; require exact argv, cwd, launched PID, absolute tick
  intervals, mapped objects, and preflight `sizeof(Result)` in every child.
- Pin the *rendered* source as well as P1; verify-only checks must report
  exactly 442 numerical/effect checks. The independent source-count components
  are 210 initial, 80 ordinary numeric, 28 empty M, 50 empty N, 12 empty K, 17
  alias, 20 repeated observation, four failure and 21 caller-FP checks. The
  older 469 includes mapping checks; it is not the isolated numerical count.
- Bind the expected preparation files and new capsule slots instead of trusting
  arbitrary recatalogued extras. In particular, a claimed all-`NOT_RUN` state
  must not retain a hidden launch. The readiness clock cannot follow the seal.
- On explicit sleep refusal, require a recorded kernel failure **and** `EINTR`,
  not merely exit 78. If the run deadline crosses after the launch marker but
  before starting a child, preserve an independently replayable late clock
  marker and no child directory; do not retry to fill that slot.

`adversarial_tests.py` passed all **27 synthetic methods** under Python 3.14.3
and system Python 3.14.4. This includes a real-file, 18-slot synthetic campaign:
both endpoint controls and all 16 process windows, explicit argv/env/cwd,
raw output, host records, decision, seal, and terminal marker. It also audits
genuine synthetic prefix refusals. Mutations deliberately refresh affected raw
hashes, byte counts and catalogs before audit; a stale digest alone is not the
falsifier. Physical preparation and the full tracked harness inventory in this
fixture are stand-ins, and native process creation is prohibited. Separate
negative tests exercise actual source rendering, per-command replay, input
bindings, tool/log/SDK identities and rejection of nonqualifying assembly.

**Disposition: source/synthetic review supports proceeding to the separate
untimed qualification gates, not starting collection on this report alone.**
No native compilation, source-call timing, live blocking probe, system change,
hosted execution, or performance qualification was part of this lane. Actual
source/SDK/assembly/host compatibility, independent review of the real
preparation, and an independent reconstruction of any real collection remain
separate gates. No P6 measurement verdict or P1/P5 reclassification follows.
