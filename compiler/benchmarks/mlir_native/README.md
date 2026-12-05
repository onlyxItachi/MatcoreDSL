# Two-GEMM pipeline comparison (premeasurement protocol)

Question: on one pinned Linux x64 CPU, what whole-source-region cost changes
when MLIR owns orchestration, with identical scalar strict GEMM bodies? Then,
does source-proven publication/read forwarding remove a measurable cost?
No BLAS comparison, new numerical permission, automatic policy or target claim.

First run the baseline A/C comparison, before implementing the MLIR optimization:
two blocks of `A C C A`, `C A A C`, `A B B A`, `B A A B` with the same two cells,
sample policy and interpretation gates below. A/B measures the existing hybrid
forwarding mechanism as a control for whether the repeated snapshot is worth
targeting; it does not attribute every timing difference to memcpy alone.
Inspect costs and preserve any regression. The
factorial comparison is a separate subsequent run, never pooled with baseline.

Four binaries then compile the same `two_gemm.mdsl` using one exact producer:
hybrid/none (A), hybrid/publication-read-forwarding (B), mlir-native/none (C),
mlir-native/publication-read-forwarding (D). The original witness is unchanged.
The explicit publication and owning observations remain in every realization.
The structured read rewrite removes one snapshot and its allocation/copy work, not the
publication or observation. Confirm the actual checked call and body transport,
including equal stock/source-issued leaf instructions, before timing.

Cells M/K/N/P=2/3/4/2 (8192 calls per aggregate), 33/35/37/31 (256 calls).
Allocate inputs and reserve Result storage before the timer. Measure region call
and moving each owning Result into reserved storage; verify every observation
after the timer, then retire owners. Allocation inside calls, copies, dispatch
and preemption count. This is neither isolated kernel throughput nor an
allocator-neutral result. Use deterministic exactly representable inputs and
an independent strict scalar oracle; reject mismatched output or failure traces.

One process provides one warmup and five measured aggregates. Pin it to one
allowed CPU. CLOCK_MONOTONIC wall time is primary; thread time, context switches,
affinity and loader-resolution/artifact hashes are diagnostics. Resolution is
not a claim that every listed library was mapped during measurement. Scrub
loader injection variables identically for all compiler/inspection/run children.
Require byte-identical issued leaf LLVM and stock/source object text/relocations
before timing; do not infer a matched kernel from its candidate name.
No per-sample rejection,
outlier trimming or retry-until-fast. Retain all raw commands, source/tool/output
identities and failures. Do not run builds or other benchmark lanes concurrently.

For each cell, run two complete blocks of these four orders:
`A B D C`, `B C A D`, `C D B A`, `D A C B`.
Every variant occupies every position within each block. This balances positions
and directed within-row neighbors; process startup/cache/thermal history is not
fully controlled. All five samples from each process contribute to its latency.

Correctness/artifact failure, missing samples or affinity drift -> INVALID.
Any measured aggregate below 1ms or per-variant max/min of raw per-call aggregate
latencies >1.20 -> INCONCLUSIVE.
Otherwise report full per-variant ranges and paired ratios C/A, D/B, B/A, D/C
per row. A ratio consistently <=0.95 in both blocks supports a bounded lower
latency result; consistently >=1/0.95 supports higher latency. Mixed categories
or ratios crossing 1 -> no demonstrated directional separation, not equivalence.
No confidence interval or broader performance policy follows. Negative results
remain valid engineering evidence. These thresholds precede measurement.

## Private ABI shim experiment (separate, preregistered)

`--phase shims` compares C (MLIR-native, optimization none, default shim codegen)
against E (same, explicit `--native-shims optimized`). It changes only the
compiler-owned bridge/status accessor's eligibility for existing final LLVM
optimization. Original-host frontend arguments, source, source-derived control,
scalar math, candidate DSO bytes, numerical scopes, checks and effects stay fixed.
Require all private-bundle hashes to match, including the DSO. Before timing,
inspect the real read bridge: C calls the status accessor and `memcpy`; E still
calls checked Session::read but neither redundant call. If LLVM inlines the
bridge, inspect its actual control body instead of requiring a redundant symbol.
Required by-value ABI
copies may remain. This code difference does not itself prove saved cycles.

Use the same two cells, samples, retention, pinning, floor, stability and 5%
direction rules above; two blocks of `C E E C`, `E C C E` (16 processes per cell,
eight per variant, eight paired E/C ratios). Incomplete rows invalidate analysis.
Do not pool with earlier experiments, retry until favorable, or change thresholds
after observing results. Neutral/inconclusive results do not block connecting
the existing qualified tiled/peeled schedules in a separate comparison.

## Connecting the existing schedules (separate, preregistered)

`--phase schedules` keeps all shim profiles at baseline and semantic optimization
at none. C is native scalar; T/U are hybrid/native output-tiled 5x3; V/W are
hybrid/native output-tiled-peel-n 5x3. Five-by-three is a previously exercised
boundary/tail configuration, not a tuned or recommended optimum. Match the
actual leaf LLVM, Transform program, scheduled payload and object instructions
within T/U and V/W. Keep the same source, publication/read/owning observations,
CPU, workload cells, numerical contract and measurement rules above.

For each cell run two blocks, each with ABBA then BAAB for these pairs in order:
T/U, V/W, T/V, U/W, C/U. Report U/T and W/V as matched-schedule pipeline effects;
V/T and W/U as peeling effects; U/C as native tiled-versus-scalar realization.
The latter changes iteration order across independent outputs, not scalar K
order, and is not an isolated peeling comparison. Require all five variants to
pass the same stability/floor gates, retaining every sample. There are 80
processes per cell, with eight ratios per listed comparison. No schedule
selection policy, optimality, BLAS parity or wider hardware claim follows.

## Source-bound strict pair (separate, preregistered)

`--phase fusion` is a fresh 2×2 on one source, `pure_pair.mdsl`. A and C
are hybrid/native with optimization none; B and D are hybrid/native with
`--optimization strict-fused-pair`. All use generated-strict, baseline ABI
bridges and no output-tile request. A/B use the same stock candidate DSO.
C/D bind their corresponding source-issued leaf to a private DSO, with the
same canonical Runtime as the controls. The private DSO bytes need not match
either one another or the stock DSO. Supply stock scalar `--stock-llvm` and
`--stock-object` plus `--stock-pair-llvm` and `--stock-pair-object` (normal
`strict-fused-pair-normal.ll/.o` from the same uninstrumented build).

All four variants read A/B/D, publish and observe **A**, compute C=A×B and
E=C×D, then publish and observe E. C is private, with no late read or
intermediate publication. This is not the historical `two_gemm.mdsl`
observable-C workload; never pool their samples. The two sources share the
same timer, pinned inputs and scalar arithmetic oracle in `measure.h`. Verify
each retained Result's two owning observations (saved A, independent E),
final public buffers, completion 10, last effect 9, and no failure.

Before timing, follow the public entry in each ELF to the unique requested
checked Session import and its owning DSO's local leaf wrapper. In particular
B must reach the stock pair, not two single calls. C's source-issued control
has three reads, two single GEMMs and nine guards. D has three reads, one
compound call at frontiers 6/7, eight guards, and the fixed row-panel-4
recipe. Require exact stock/source LLVM bytes and object text/relocations for
both matched leaves, single checked completion and matched Runtime ownership.
Fail closed on a difference; do not time two unverified realizations.

Use exactly the two cells, calls, warmup, five samples, pinning, 1 ms floor,
1.20 raw-spread gate and 5% direction thresholds above. Each cell has two
complete Williams blocks: ABDC, BCAD, CDBA, DACB, then the same four rows
again (32 processes/cell, eight paired ratios per contrast). Fresh launch
tokens are echoed outside timing to reject accidental receipt/sample replay.
Reject incomplete/reordered rows; retain every sample and unfavorable result.
C/A and D/B compare pipelines at fixed realization; B/A and D/C compare each
pipeline's materialized versus fused execution, including changes to checked
calls, allocation, intermediate writes and the panel recipe, not any one
of those costs in isolation. No target ISA, autotuning, BLAS or automatic
selection claim. No favorable reruns or policy change follows.

## Forced strict AVX2 on the observable-intermediate source (preregistered)

`--phase avx2 --driver BUILD/bin/mdslc-region --stock-llvm BUILD/lib/regions/strict-normal.ll
--stock-object BUILD/lib/regions/strict-normal.o --qualified-avx2-driver-sha256 QUALIFIED_DIGEST
--cpu CPU --output NEW_DIRECTORY`. The digest must come from a separately
qualified uninstrumented Release build, not from merely hashing an unknown
driver. A clean second harness checkout may differ under benchmarks/docs;
compiler, tests and build sources must match. The two stock AVX2 files and the
noninstalled report test are located in that same build. Use
`--avx2-preflight-only` to verify the artifacts and physically execute the
untimed physical report check with empty timing cells. A later timing uses a
fresh directory and the same qualified producer; a capability skip is not a pass.

| Arm | Pipeline | Forced strict math |
| --- | --- | --- |
| A | hybrid | scalar MNK |
| B | hybrid | AVX2 row-contiguous MKN |
| C | MLIR-native | scalar MNK |
| D | MLIR-native | AVX2 row-contiguous MKN |

All four compile the same `two_gemm.mdsl`: observe published C, read C
back and then read D, compute/publish/observe E, and complete. Optimization
is none, shims baseline, no output tiles. The entire original `two_gemm.mdsl`
and `measure.h` are byte-identical, including the host `main`, timer and oracle.
Do not pool earlier two-GEMM, pure-pair or private-output receipts.

Before timing, require exact scalar and AVX2 stock/source LLVM and whole
object bytes within each respective recipe, unchanged native control/structured
region, actual Runtime/stock/private DSO owners, strict AVX2 packed multiply/add
and scalar tail without FMA. On the chosen CPU, the existing wide source test
shell must actually report successful forced AVX2 at both original GEMM sites;
it checks issued Values and independent FP/output conditions. This probe uses
its own source and private DSO. In each actual benchmark ELF inspect the unique
reachable constructor call and the forced Session policy byte passed there
(strict scalar=2 or AVX2=7); also follow the checked GEMM import to the requested
local wrapper in its resolved DSO. A generic Session switch alone does not show
case selection. Forced candidates cannot fall back, and every timed call must
succeed with verified results. The benchmark calls are not individually
instrumented; neither an implementation report from a timed call nor per-shape
dynamic vector instruction counts are claimed.

Use exactly the two original shapes, 8192/256 calls, one warmup and five timed
aggregates per process. Two Williams blocks, 32 fresh launches per cell. The
original observable-C main does not echo a process token. Check every launch
against the recorder's consecutive command indices, executable, cell, CPU,
successful exit and all six raw stdout records; this does not authenticate
an arbitrary imported log. The separate pure-pair phase retains its tokens.
Retain every sample. Verify every owning Result, both
observations and final published buffers after timing. An aggregate must take
at least 1 ms; all-arm raw spread must be ≤1.20; all eight within-row contrasts
must cross the existing 5% threshold for a direction. B/A and D/C compare
forced recipes (both schedule **and** ISA/codegen change); C/A and D/B compare
pipelines at fixed recipe. No isolated ISA, BLAS parity, dispatch-policy,
equivalence or other-machine claim. No favorable reruns.

## Private aligned outputs on the already fused pair (fresh comparison)

`--phase private-outputs --old-driver OLD/bin/mdslc-region --new-driver
NEW/bin/mdslc-region --new-revision FULL_NEW_HEAD --new-driver-sha256
QUALIFIED_NEW_DRIVER_DIGEST --cpu CPU --output NEW_DIRECTORY` requires two
clean Release build trees. Do not pass stock paths: both sets are derived from
the specified drivers. Use `--preflight-only` to issue and inspect without
running any benchmark process. If authorized to time, use a fresh directory
and the same pinned producers; no preflight measurement exists to reuse.

All four arms use strict-fused-pair, generated-strict, baseline shims, no tiles.
A/B are hybrid old/new; C/D are MLIR-native old/new. They compile the same
absolute `pure_pair.mdsl` and verify the same prefix A and final E, never C.
Old compiler, stock pair LLVM/object/DSO, Runtime, source and oracle must match
the 387b65c receipt. Pin the new driver's digest from its separate qualification;
a matching checkout alone does not attest a binary build. Require matching CMake
compiler/profile settings and no production compiler-tree changes outside the
pair issuer implementation/header. This is for these two producers, not a
general comparison of releases or an installed-package benchmark.

Before timing require: byte-identical Runtime and pair-hole adapter kit;
exact two new LLVM `noalias` attributes at aligned writable formals 22 and 29
and no other changed IR bytes; matched stock/source LLVM and **complete object**
within each producer; same region/control and all five math stages; only the
declared recipe and its derived identities change. The full source-closure
and derivation hashes are recorded, not required to coincide across build
locations. Require identical executable host `.text` old/new within each
pipeline; a different RUNPATH or SONAME is not a host code change. Check
actual loader owners and static public-entry-to-adapter-to-local-wrapper
reachability. Compare linked wrapper instructions (including the raw leaf
only when reachable from the wrapper); discard alignment NOPs, canonicalize
symbolic link addresses and local branch destinations by instruction index,
retain instruction order and data operands. Match stock/private
instructions within each producer. An unchanged reached body is recorded as
`NO_MACHINE_CODE_CONTRAST` with no samples, even if an unused leaf changed.
These are static checks, not dynamic instruction counts or proof of a speedup.

Start both cells from zero new observations; never pool the earlier fusion
timings. Use exactly the two Williams blocks, fresh tokens, pinning, 5 samples,
1 ms floor, all-arm raw spread ≤1.20 and all-eight 5% direction rules above.
B/A and D/C are the new/old producer contrasts within hybrid and native;
C/A and D/B compare pipelines at fixed producer. Retain higher latency,
no separation and inconclusive outcomes; no reruns, per-cell tuning, dispatch
recommendation or claim about other inputs/hardware.

## Both contractions row-contiguous in the private pair (preregistered)

`--phase pair-mkn --old-driver OLD/bin/mdslc-region --new-driver NEW/bin/mdslc-region
--new-revision FULL_QUALIFIED_HEAD --new-driver-sha256 QUALIFIED_DIGEST --cpu CPU --output NEW_DIRECTORY`.
Use `--preflight-only` first. The old producer is exactly `8af58bda4695914ec1e55222348a649843750216`:
aligned E/workspace noalias already present, row-panel-4, original two MNK contractions.
The new producer must separately qualify the `a21ba456` inner Transform on **both**
bufferized contractions, with the same baseline x86-64, compiler/flags, noalias facts,
strict f32 arithmetic, row panel, five-descriptor ABI and runtime. A diagnostic graph,
checkout or hash of an unqualified binary is not executable qualification.
The new producer must descend from the reviewed LLVM pin commit `39971fd26edb5c66f65ac85113e9a693ee123ca4`
and match its entire production `compiler/` tree (exclude only tests and benchmarks).
Documentation or benchmark changes need not change that tree; there is no issuer exception.

| Arm | Pipeline | Pair producer |
| --- | --- | --- |
| A / B | hybrid | old MNK / new MKN |
| C / D | MLIR-native | old MNK / new MKN |

All four arms force `generated-strict`, `strict-fused-pair`, baseline shims and no
single-output tile request. Use only the original `pure_pair.mdsl` and `measure.h`
digests. Prefix A and final E are published, observed and checked, never C. No
observations from private-outputs, fusion, AVX2, or an earlier preflight are imported.

Preflight pins the old driver/LLVM/object/DSO/kit/issuer manifest and oracle.
Both producers must use byte-identical Runtime and pair-hole kit. Each native
product must match **its own producer's** stock LLVM, full object and all six
issuer/stage sidecars. The new flattened leaf retains exactly `noalias` on the two
private aligned data formals (22/29). Removing only those annotations and the
diagnostic ModuleID must recover the independently captured normal raw MKN hash
`45055f7f360422645d203fac6a5f19622a235a3a93b7cc364c431dacd5866fec`.
Across producers retain semantic/structured/outer-scheduled tensor bytes and region
control. The new Transform bundle must comprise the exact old program plus the
registered inner program, with the old buffer hash bound as its input and two actual
postbuffer generics. Only the new inner-recipe fields, transform/postbuffer/LLVM,
object and corresponding derived identities may differ. Do not require identical
postbuffer loops; do not relax the independent `private-outputs` phase.

Require the original loaded Runtime/stock or sealed private DSO, two original checked
frontiers, equal host `.text` old/new within pipeline and matching reached linked pair
instructions stock/private within producer. No changed reached math means no timing.
Separately inspect the reached producer and consumer loops before interpreting any
mechanism (packed instructions are not required); the experiment changes both loop
orders, potentially affecting memory traffic and scalar/codegen behavior as well.

Only after independent source/physical qualification and successful preflight, launch
once into a new directory: M/K/N/P = 2/3/4/2 (8192 calls) and 33/35/37/31 (256).
Use the original two Williams blocks per cell, unique launch tokens, one warmup and five
timed aggregates/process: 64 new processes and 320 timed aggregates total. Keep every
sample; floor 1 ms and all-arm max/min ≤1.20 for the cell, then all eight within-row
ratios ≤0.95 or ≥1/0.95 for direction. B/A and D/C compare pair recipes; C/A and D/B
compare pipelines at fixed recipe. Retain regressions and inconclusive cells; no
favorable rerun, tuning, default-policy, isolated SIMD or general-speed claim.
