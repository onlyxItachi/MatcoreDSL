# P7: one matched whole-source-call comparison, old vs peeled 5×3

Preregistered question ([#129](https://github.com/onlyxItachi/MatcoreDSL/issues/129)):
on this one CPU, workload and ownership interval, is there a reproducible coarse
separation between these old and peeled publications? The compiler, Runtime,
allocator, generated implementation, P1/P5/P6 evidence and scheduling defaults
are unchanged. This file is a design, not evidence of execution.

## What is measured

Four ordinary installed-driver publications run byte-identical P6 source
(SHA-256 `4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d`):
read A and B, strict-f32 GEMM, publish C, observe C, complete. M/K/N=33/35/37,
seed 0x4d44534c50310001, four fixed input sequences. An aggregate reserves
space for 512 owning Results *before* the initial CLOCK_MONOTONIC tick. It calls
the region and moves each Result into reserved storage, then takes the stop
tick. All outputs/observations are checked and hashed in order and all owners
retired *after* the stop. Thus allocation inside the call, copies, dispatch and
scheduler stalls count. This is neither isolated leaf throughput nor an
allocator-neutral result. P5 used a different retention population; using 512
here preserves the P6 estimand and does not recover P5's rejected comparisons.

O1/O2 use the existing old requested 5×3 schedule; Q1/Q2 use the existing
requested peeled-N 5×3 schedule. Root 1 supplies O1/Q1, root 2 O2/Q2:
`inputs/r1/call_return.mdsl` and `inputs/r2/call_return.mdsl`, separate regular
files with identical bytes. Executables u0,u1,u2,u3 correspond respectively to
O1,O2,Q1,Q2 in the same bin directory. Each has its own private bundle, object
and DSO. Distinct paths and inodes are required; equal bytes, bindings, SONAMEs
or output values are legitimate, and are not evidence of two independent runs.
The two cross-root nulls qualify only these two ordinary publications per kind.

## Order, inclusion, interpretation

An initial O1 and final Q1 `--verify-only` check the native control corpus and
one-shot relative 20 ms nanosleep through the same wall-clock helper (≤1 µs
resolution allowance; no tight upper jitter cutoff). Between them, the ordered
adjacent pairs below each launch two fresh processes. Every measurement child
gets only `--measure 0 --cpu 2`, plus its executable path. Each contributes one
positive, verified warmup (not in the estimator or 1 ms floor) and five measured
aggregates. No per-sample CPU-time, context-switch or outlier filtering.

| Block | Fixed adjacent pairs in order |
|---|---|
| Discovery | O1:O2, O1:Q1, O2:O1, Q1:O1, Q2:Q1, Q2:O2, Q1:Q2, O2:Q2 |
| Confirmation | O1:Q1, Q2:Q1, O2:Q2, O2:O1, Q2:O2, O1:O2, Q1:O1, Q1:Q2 |

Every pair type occurs in each orientation in both blocks. A discarded order
had one versus seven immediate repeats across blocks. The 32 measured launches
have identical directed within-block transition counts and no immediate repeats;
the separate initial O1 verify-only child *does* precede an O1 measurement. Their first
and last publication are the same, and the extra Q2→O1 inter-block transition and
higher-order cache/thermal states are not balanced. Complete both blocks without
peeking at discovery effects. There are 32 measured processes, 160 measured
aggregates/81,920 calls, 32 warmups/16,384 calls and two endpoints.

For each process L = sum of **all five** recorded wall deltas / (5 × 512).
In each adjacent pair retain an exact ratio, oriented by role, never by order.
No publication/direction/block subset selection, pooling or confidence claim.

- All 160 measured intervals must be ≥1 ms. Each of the four O2/O1 and four
  Q2/Q1 ratios must lie in [10/11,11/10].
- Max/min ≤6/5 separately in each four-ratio null group, in all eight paired
  Q1/O1 and Q2/O2 primary ratios together, within each publication's eight
  absolute L values, and within each implementation kind's sixteen L values.
  **Never** compare all absolute old and peeled values together for stability.
- Only if all gates hold: all eight primary ratios ≤2/3 = observed materially
  lower peeled latency; all ≥3/2 = observed materially higher; all strictly
  between = no observed coarse separation (**not equivalence**). The reciprocal
  3/2 engineering factor follows the predeclared coarse question, not fitted P6
  timings. Mixed categories, null/stability/floor or authentic operational
  refusal = INCONCLUSIVE. Broken source, ownership, numerical or raw identities
  = INVALID. No policy, causal isolation of peeling, general speedup or BLAS claim.

## One untimed preparation, seven actual products

All requests normally compile source using the retained relocated installed
`mdslc-region`, `--candidate generated-strict --optimization none` and exactly
`--gemm-output-tiles 5,3` (O) or `--gemm-output-tiles-peel-n 5,3` (Q).
The immutable SDK producer is **344c254e98ab4b36744c262320c68857b2d5041f**,
compiler tree 769aa13271479540f852201631d0604ead603c05; it is not the later P6
canonical method/P7 harness revision. Verify the original producer receipt,
build logs/cache, canonical historical clean-state observations, immutable
producer commit/tree/fixture blobs and full current relocated SDK inventory.
Bind every current tool and checked loader dependency to that retained evidence.
Compare the P7 harness bytes with their own Git tree. No arbitrary artifacts,
Python or IR from the capsule are executed/imported as a qualification shortcut.
Hashes join observations from a trusted collector; they are not a sandbox,
hostile-origin attestation or a proof of physical execution by themselves.

| Products | Source entry and direct untimed qualification |
|---|---|
| O1/O2/Q1/Q2 | `p1_pipeline`; independent `--preflight` each, 442 controls, 12 K witnesses, actual loaded modules, sizeof(Result)=80. K139/140 are untimed witnesses, never experiment cells. |
| OC/QC (u4/u5) | Existing `source_pattern_pipeline` and sibling header; 68 connected cases/111,292 checks each. |
| QE (u6) | Existing `source_peel_end_k` and same sibling header; argv `5 3`, 792 cases/196,420 checks; 728 full, 364 width-1, 364 width-2 observations, 40 inapplicable-K. |

Compare semantic/structured/bufferized WHAT across all, all eight primitive
stage identities within kind, matched source context within each root, and the
intended different old/peeled HOW. Prior canonical 5×3 artifacts and P5 agree on
the prospective LLVM and object identities in p7_elf.py: both have increasing
dynamic K with separate f32 multiply/add; the peeled full/tail realization is
also checked against its real transform/scheduled IR. For every new product,
join the hash-pinned relocatable functions to actual linked ELF bytes, resolving
every expected PLT32 relocation to its local leaf or memset PLT/GOT entry.
Retain actual readelf/nm/ldd and requested DSO path/identity; every timed
publication reports its own mappings in preflight and again at each child
endpoint. For all four, join full native observer, Data::call and CLOCK_MONOTONIC
helper instructions (including moves, branch offsets and clock immediate) to
actual ELF, checked local/PLT calls and RIP-addressed strings/GOT symbols.
This authenticates reviewed code on one toolchain, not arbitrary compilers.
Independent review must check the interval/call route, arithmetic and controls
on the actual prepared outputs before issuing the gate.

Exact direct prep graph: 12 common (seven tool loader checks, two harness Git
queries, two historical producer Git queries, driver version); for **each** of
seven products: one issue, two readelf, two nm, one binary loader query, one DSO
objdump, one correctness child. Each of four timed products adds one host nm and
one host objdump covering all three observer functions. Thus **76 recorded + one
external-directory Git safety query = 77** top-level children, ≤60 s per recorded
child, ≤300 s total. Tool subprocess internals are not seven additional products.
Collection has **34 experiment children + one directory query = 35** top-level
children, ≤20 s per experiment child, ≤180 s total including preparation replay,
hashes, endpoint validation, catalog and seal. Each offline audit ≤180 s, zero
children. Benchmark-owned payload and retained raw each ≤64 MiB; new products
≤256 MiB. Producer SDK/build/toolchain and total RSS are separate.

## Acquisition and independent replay

Use only a trusted clean checkout in isolated Python (no site or ambient import
paths). Non-hosted synthetic tests run without issuing or timing native code:

```sh
python3 -I -S -B tests.py
python3 -I -S -B adversarial_tests.py
python3 -I -S -B run.py plan
```

Select canonical, **new**, external directories. The following are distinct
operator stages, not an automatic workflow:

```text
python3 -I -S -B run.py prepare --prefix /.../relocated-sdk --producer-receipt /.../producer.json --output /.../new-prepared
python3 -I -S -B run.py audit-prepared --prepared /.../new-prepared
# Only after independent protocol, artifacts, correctness and oracle review:
python3 -I -S -B run.py collect --prepared /.../new-prepared --output /.../new-collection --gate /.../gate.json --observed-host-checks-only
python3 -I -S -B run.py audit --collection /.../new-collection
```

The exact gate schema is in run.py: reviewed harness commit and SHA-256 of
plan/preparation/harness, plus explicit review/correctness/artifact/oracle and
one-attempt acknowledgements. This is a provenance record, not a credential.
Every child gets the same closed five-entry environment, constant collection
cwd and CPU2 singleton affinity. Observed sibling/governor/load/temperature/
build activity are guards/diagnostics, not a guarantee of host exclusivity.
Absolute child ticks join parent command windows and ordered before/after host
ticks. Preserve every complete NDJSON row, raw final fragment on evidenced
interruption, stdout/stderr/argv/exit/identity and complete unrun suffix.
The exclusive-create attempt marker consumes its prepared capsule even on
refusal; never delete, resume, select another capsule or retry until pass.
No new clocks, trials or native processes are created by offline replay.

The trusted controller's replay is **not independent proof**. Reconstruct the
expected outputs and ordered hashes independently; separately read all physical
command/ELF/NDJSON evidence, recompute the 32 means and 16 contrasts, every
predicate and terminal disposition without importing the controller estimator.
Report all gates and limits even when the primary result is inconclusive/invalid.
No physical P7 result follows from synthetic CI or this protocol.
