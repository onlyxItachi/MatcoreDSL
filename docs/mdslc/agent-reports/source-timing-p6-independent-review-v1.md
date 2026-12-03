# P6 independent protocol and evidence review

**Final independent disposition: [one bounded physical PASS](#one-physical-collection-independent-raw-reconstruction-2026-12-03).**
The first sections preserve the pre-collection review; a synthetic pass alone
was not authority to time the workload. The experiment is Issue [#108](https://github.com/onlyxItachi/MatcoreDSL/issues/108),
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

## Real preparation: independent offline audit, 2026-12-03

**Preparation accepted for the fixed harness `29acc3e606ecaac508bfe31c98dadeadb7517f2c`.**
The integration owner produced `/var/tmp/mdslc-p6-producer.q5Ujn4Mg/prepared-v1`.
The reviewer read the real files without reissuing source, executing a prepared
binary, disassembling anew, invoking the compiler/toolchain, or running a clock
probe. This supersedes the *pending actual preparation* label above, not the
other operator gates. No measurement verdict follows.

| Evidence | Independently checked SHA-256 |
| --- | --- |
| Producer observation | `f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387` |
| Relocated SDK inventory | `310765004f113ca850025d05a9618733b4e6528b2df81b210f4d84ffb0022ee3` |
| Prepared record | `23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813` |
| Prepared seal | `32472c2ea9dbdfabf1894da25730793de7e18f87246ba7558960e9226db10b1c` |
| Plan | `10c8748c4a41f2f178da7df711d2b0f8becce018504bbda2506f33a229e6ee79` |
| Timed executable / control executable | `6b411bd6864581de09bb145ebe6cd747ad2efa69b917502fb14a159213a6a975` / `0e6decfdbdba7706893547b6a3afaaf4de3c7298a146282a25cc97c6452f4ed5` |
| Timed DSO / control DSO | `b565c1cdc99e5d934ba2f348a076f9e97b91c645c87626ef7a2763903e33ebdc` / `9577cbe300486701dcb664fb5e64e23e835b2a1803bd78305f775594be0ff718` |
| Issued LLVM / relocatable object, both instances | `74917868812d7759e441d419bec9b17085ce5ac0ffd70cb4e5ee33cc91f36c68` / `a96ba49a478b7b26be49544bd04b6b43109f66953519eaa492ddf19c99c697dd` |

Independent standard-library reconstruction rehashed all 115 payload files
(117 including preparation record/seal), 62 pinned inputs, 13 harness files,
five producer log/cache identities and 23 installed SDK entries including two
symlinks. All seven tool/driver loader listings joined their pins (48 distinct
dependency paths); these are dependency listings, not active mapping samples
for every compiler subprocess. The three source inputs, two executables, two
private bundles, raw command directories and files match the closed inventory.
All 30 direct command windows were ordered, successful and within their caps;
every argv, byte count and output digest was retained, and stderr was empty.
Commands 21 and 29 were the only CPU2 execution children, namely timed
`--preflight` and the connected control. No `--measure` or `--verify-only`
invocation: **no P6 wall samples or sleep probes**. Raw 174,342 bytes, generated
484,690 bytes; observed start-to-seal 17.604392290 seconds. The producer's
separate focused regression log shows 5/5; this audit does not certify the
full suite or hosted CI.

Both source-specific length-framed bindings, eight actual stage/object fields
per bundle, the runtime and linked DSO identities matched. The timed native
preflight listed the expected eight mapped paths and reported `sizeof(Result)`
80, 442 checks and these independent integer witnesses in K35/139/140 order:
`[-20,-106,306,338]`, `[301,14,85,-148]`, `[303,11,79,-157]`. The separate
connected raw stdout reported 68 cases, 111,292 checks, zero failures,
`host_sanitized=0`. That executable's loader listing is not itself an in-process
mapping report. Distinct source contexts and DSO bytes are expected; the
arithmetic identity transfer uses the joined primitive stages and actual code.

The fresh issued `gemm.ll` loads A's dimension 1 as `%75`; `%99` starts at
zero, is tested `%99 < %75`, selects A's column and B's row, and advances by one.
`%128 = fmul` and `%129 = fadd` precede the store. The reviewer independently
parsed ELF64 section/symbol/relocation tables directly from the two objects and
two final DSOs. In *each* DSO, the local worker (826 bytes) and local C wrapper
(843 bytes) match the corresponding object bodies outside exactly five
four-byte `R_X86_64_PLT32`/`memset` relocations per body. Each changed
displacement resolves to `0x30d0`, the retained `memset@plt`; the linked
worker and wrapper contain the scalar multiply/add and runtime loop. This is
dataflow and code identity evidence, not a count of executed instructions.

For the actual timed executable, 110 retained direct x86 call sites in the
aggregate matched the relative displacement and destination in its ELF bytes.
The normal path reserves at `0x9267`, reads the wall clock at `0x929b`, calls
the source wrapper at `0x92cc`, emplaces the Result at `0x92db`, loops until
the fixed count, and reads the wall clock at `0x9329`. The destructor inside
the loop at `0x92e9` receives the moved-from stack temporary, **not** the
retained vector. `inspect` starts afterward at `0x93c1`; the normal retained
vector destructor is at `0x9a53`. These are addresses in this binary only.

Ten independent in-memory mutations were refused: wrong SDK digest, tool hash,
missing catalogued output, fabricated tool dependency, seal before the last
process, reversed command chronology, relabelled preflight as measurement,
wrong issued stage, control DSO substituted from the timed instance, and
forged suffix witness. No original was edited. The implementation's offline
`audit_prepared` replay separately accepted all 30 commands with subprocess/
fork/spawn/system and live-host sampling blocked; that is corroboration, not
the independent oracle.

The reviewer separately observed the named machine as AMD Ryzen AI 9 HX 370,
Linux `7.0.0-44-generic` x86_64, CPU2 siblings `2,14`, existing performance
governor. This contemporaneous host observation does not establish past
affinity, exclusivity, actual frequency or clock calibration. The planned
per-process host records and a separately associated machine identity are
adequate for the bounded single-host claim; no new host-selection rule is
justified. Actual collection, if independently authorized after the remaining
regression gates, still needs its own complete raw reconstruction.

## One physical collection: independent raw reconstruction, 2026-12-03

**PASS within the registered discrimination scope.** The reviewer independently
reconstructed the one collection, `/var/tmp/mdslc-p6-producer.q5Ujn4Mg/collection-v1`,
using Python standard-library integer, binary32, byte-hash, JSON and exact
rational arithmetic, without importing the controller, its estimator, or its
acceptance helpers. No new benchmark, compiler, host probe or retry was
requested. The raw records determine the verdict; in that reconstruction,
`result.json` and `closed.json` are checked against the independent result.

| Pair | Discovery: fixed orientation, exact ratio | Confirmation: fixed orientation, exact ratio |
| --- | --- | --- |
| 0 | `AB`, B/A = 16,183,976 / 16,769,011 | `BA`, B/A = 6,053,756 / 6,065,791 |
| 1 | `HA`, H/A = 216,639,125 / 48,145,619 | `AH`, H/A = 111,542,914 / 25,265,781 |
| 2 | `AH`, H/A = 216,971,116 / 48,281,109 | `HA`, H/A = 111,466,049 / 25,030,677 |
| 3 | `BA`, B/A = 48,220,760 / 48,295,039 | `AB`, B/A = 49,220,587 / 48,622,858 |

Each of the 16 process means is `sum(end_ns - begin_ns)/(5 × 512)` using its
five raw measured records, never the warmup. All matched the retained rational
vector exactly. All B/A ratios (0.965112..1.012293, rounded) are within
[10/11,11/10]; all H/A ratios (4.414782..4.499664) exceed 3/2. Max/min spans
are 1.048887 for the null contrasts, 1.019227 for the work contrasts and
1.049557 for all base-process means, each below 6/5. Minimum measured wall was
9,593,452 ns, above 1,000,000 ns; maximum was 45,019,529 ns. The two blocking
probes reported 20,089,721 and 20,119,371 ns, with resolution 1 ns and
successful syscalls. All conjunctive criteria pass separately. The H/A values
are calibration contrasts for *changed work*, not a source-variant speedup or
an inferred mathematical relationship between K and latency.

- All 18 planned slots ran in order with unique PIDs. Both endpoints and 16
  measured processes matched their expected commands, zero exits, empty stderr,
  five-entry secret-free environment, cwd, affinity and CPU. All A/B null
  commands used the very same absolute binary/argv and eight mapped paths.
  H differed only by the cell argument. All eight current mapped-file hashes,
  including the timed binary, requested private DSO and canonical runtime,
  rejoined the accepted preparation. This is not continuous mapping sampling.
- All 96 aggregate rows joined strictly ordered child ticks to their parent
  launch window; reconstructed wall exactly equals `end_ns − begin_ns`.
  Placement, per-process start/end, owner size 80, payload and Result counts
  matched. From the four-A/fixed-B input equations the independent oracle
  checked every K prefix (largest absolute integer 438/840) and encoded each
  output via `struct` binary32. All 80 measured and 16 warmup ordered hashes
  agreed, covering **40,960 measured calls / 50,012,160 elements** and
  **8,192 warmup calls / 10,002,432 elements**. The receipts preserve hashes
  and verification counts, not copies of all output arrays. Both endpoint
  controls had all 17 categories and 442 isolated numerical/effect checks.
- Of 80 measured aggregates, 66 had zero involuntary switches, 13 had one and
  one had two. **All were retained** with equal estimator weight. All voluntary
  switch deltas and all warmup involuntary deltas were zero. The diagnostic
  interval is wider than the wall interval; the counts do not quantify
  interference. Maximum owned payload was 2,784,112 bytes; maximum observed
  peak RSS was 17,571,840 bytes. These are different quantities.
- All 36 bounded host snapshots met the registered predicates: CPU2 available,
  logical count 24, load1 0.598145..0.630371, no named build/test process,
  recorded temperature 48.875..67.250 °C, CPU2/14 siblings, performance governor
  and boost=1. Same-boot external hardware observations enclosing the campaign
  identify Ryzen AI 9 HX 370, family 26/model 36, Linux x86_64; they are not
  continuous thermal, SMT, frequency, exclusivity, or absolute clock evidence.
- Exact inventory: 113 files / 126,616 total bytes, including 86,746 raw bytes
  for the 18 children. Every raw file hash, parent launch/host record, seal,
  exclusive-create claim, reviewed gate and overall deadline was checked.
  Elapsed collection wall was 3.984481709 s. All originals remain at the
  recorded paths; these paths/hashes are not a remote backup guarantee.

Fifteen mutations of in-memory copies were rejected **after recomputing** all
interior command byte hashes, raw counts and outer seals: distinct null-role
environment or binary; another null stream rewritten with the current PID;
thread duration substituted for wall; a missing confirmation row; a K35 hash
on the H arm; one fewer retained call; short sleep; an injected mapping; an
extra launch; an invented unrun slot; edited work ratio or process denominator;
late closure; missing thermal/host witness. An otherwise unchanged recatalogued
copy passed. This challenges derivation and consistency under trusted capture;
it does not authenticate arbitrary wholly forged evidence.

| Evidence | SHA-256 |
| --- | --- |
| Gate | `df5740346d261d8e85aebcaee4da5ffc094984e242b6ec577ad98d058878ba2a` |
| Begin / result | `14ba8efe8e032d4d17c6548da10f332db80defbb56c8b60149c497d2be079402` / `5a7a59fabe9f9fd22b01e38da25a520711f4c7e484f522ec30f9758f21435816` |
| Sealed catalog / closed | `a74cbcffc114570ff4b6226605a6282b18aa4922d2fe001a8d05c94550be2a51` / `f9d404c2c5d7e435fc752758dc4b48176e112b315c69357c8008f1f4b09f80ac` |
| External hardware before / after | `121daa67818f31f5b3addc44e156eca976d675d352b0f14a13c5c7013fdc9ba7` / `3e9f360273ee08132fb05b7bba6e3b2e4a43f004ef01f04eb4e2effbad7b6a8b` |
| Canonical / branch-local CTest XML | `ecedd3356e804d06ac864adff90fff9ed8bf9beb69c2c04a1943151795b13e73` / `5057b8df664868322a43850b954ce2cec311ec2d0f4e740228502408cec448eb` |

The independently parsed local JUnit XML has 347 and four executed cases
respectively, zero failures/errors/skips. That is local regression evidence,
not hosted CI or a rerun of this experiment. The physical PASS establishes only
that this coarse, retained-ownership wall estimator met these controls for
this executable, workload, host, and two fixed blocks. No conclusion transfers
to other allocator, cache or kernel paths, individual-call tails, P1/P5,
source-variant ranking, or automatic selection.
