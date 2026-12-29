# When does an intermediate cost pages? | 28 December 2026 UTC

Follow-up to [strict squared residual](map-chain-axes-20261228.md)
at `27b822478f61861f98fc2d3c2f5fbad3c3c8d904`. **Untimed.** The
prior timing cannot attribute individual faults to a given arm. Keep
the four SDK DSOs, the two external objects, ten orders plus warmup,
two shapes, strict controls and observed-result contract. Replace clocks
in a new Clang 21.1.8 client with Linux thread rusage deltas. CPU 10,
nice 10, 4096-byte base pages. No changes to compiler, runtime or timed
client. All 110 rows passed the batch checks; no major faults.

## Whole-call batches

Arm | Large warmup (16 calls) | Every later large batch (128) | Per call, later
--- | ---: | ---: | ---:
N, separate | 5,772 | 46,976 | 367
P, pair | 4,272 | 34,176 | 267
S, mapped sum | 4,272 | 34,176 | 267
T, entire chain | 2,688 | 21,504 | 168
C, checked Clang | 4,272 | 34,176 | 267

All small batches had zero minor faults. Across both sizes: 1,731,356
minor faults in batches including 21,276 warming up, 1,745,838 over the
wider host interval and 1,746,014 in the entire child. Not a count of
allocations, distinct pages or memory bandwidth.

The input shape 2×95×8×67 occupies 407,360 B per dense f32 value,
just under 100 pages. The number of full-size buffers including input
snapshots is four for N, three for P/S/C and two for T. This fits the
differences, not their cause. Checked C++ and P have equal counts but
different traversal and unequal times in the *separate* study. T was
also faster than N there on the small input, which incurred no
steady-state batch faults here.

## Distinguish heap trimming from direct mappings

One new single-threaded client, no timing under strace. New compilation
and broader header pinning, same earlier DSOs and external
objects. Shorten to one warm-up call per arm and ten eight-call
batches on the large case; small uses eight warm-up calls and ten
64-call batches. Mark the interval around the batch counters, retaining
the last observation until verification and destruction *outside*
the interval. Track brk by **returned address changes**, not call counts
alone. One fresh process per profile; environment changes are confined
to those children. Loader-reported defaults do not describe the dynamic
thresholds during a run. See the
[glibc allocator manual](https://sourceware.org/glibc/manual/latest/html_node/Memory-Allocation-Tunables.html).

Profile | mmap / trim thresholds | Minor faults per later large call, N / P=S=C / T | Inside those 400 calls
--- | --- | --- | ---
D | defaults | 367 / 267 / 168 | 1,550 brk, no mmap or munmap
T (profile, not arm) | 8 MiB / 128 KiB | 367 / 267 / 168 | same
R | 8 MiB / 8 MiB | 0 / 0 / 0 | no tracked memory syscalls
M | 128 KiB / 8 MiB | 400 / 300 / 200 | 1,200 paired 409,600 B maps and unmaps, no brk

All 440 rows agreed with the output checks. All major fault deltas
and every small batch's minor fault and tracked memory syscall counts
were zero. The default large warm-up N incurred 267 minor faults,
not 367; no warmup rows are in those per-call summaries. R does not
mean zero allocation or no faults over the life of the process.

In D and T, later large batches grew the heap by a **net** 398,
298 or 199 pages (N, P/S/C or T respectively). Each had seven
shrink cycles inside, then an equal and opposite final movement
after the output line. This matches the caller retaining the last
observation for post-call checks. It is not evidence for a leak.
The R host interval still incurred 814 minor faults.

This supports repeated heap trimming and first touch as a mechanism
on this workload, not a latency attribution. Profile M is an induced
positive control, not the default mechanism. No syscall here identifies
the precise allocation site. No allocator, benchmark history, default
compiler or numerical policy changed.

## Evidence boundary

Start from the original [preparation](map-chain-axes-20261228.md);
plans and runners are under the operator's ignored
`benchmark_reports/alpha-advancement-20261217/{chain-faults,chain-pages-deps}`.
The corresponding receipts are instead under
`/var/tmp/mdslc-aa17-1TwGXbvJ/{chain-faults,chain-pages-deps}`. Both runners
use fixed, create-once output paths. Commands below record the original
invocations, not in-place replays. A new experiment needs a fresh destination,
new pins and the exclusive workstation lease. Never overwrite receipts.

`chain-faults`:
`taskset -c 10 nice -n 10 /usr/bin/python3 -IB faults.py`. Its
compiler depfile and three resource-accounting headers were not
included in the original pin set. Independent verification matched
639 original and 17 diagnostic hashes and all 110 stdout rows.

File | SHA-256
--- | ---
PLAN.md | `66334f5519de5313372aa5e360c8e9bf7a4546b3332772b0c1a748b94eda87b6`
faults.py | `283b24bccbd789526c2d97f3b239eb27a99b016bdc11227b5933874905fcd902`
counts.json | `bb05d6b779a1257421d4cb80a246588952f2c099dd05d2028e59939d9da1368e`
launch.json | `d5a3bbcd0fa544d85339e4e4156bcd688b795e8ba663c841032ad1b2105b3190`
stdout.csv | `aa38d5a128d2071bccfd04be2892618c900ea38171e10385aaa9f9f45943e7b7`
faults.cpp | `71d3120ac89c5aa7071bd5cfa0287296e7c096032a0332aae800d0be2ee97a5b`
faults | `2b99615c7f073a8b67f31900115693f001ab89344d521365661ab17bdaa65640`

The first `chain-pages` preflight split a Clang dependency path at an
escaped space and stopped after the build, before launching any trace.
`chain-pages-deps` used the original benchmark's shell-token parsing,
pinned all 322 paths and reran no timed code. Invocation:
`taskset -c 10 nice -n 10 /usr/bin/python3 -IB pages.py`. Each successful
process leaves stdout, stderr markers, loader settings and syscalls.
The operator runner checked the original artifact set. A separate raw
review reconstructed all 440 rows, verified all 330 diagnostic pins and
631 small prior inputs, excluding eight large toolchain files from that
second hash check.

File | SHA-256
--- | ---
PLAN.md | `0e351b4b6a242644bbf099545395282982cbfb84969273284105af53c94f0b5b`
pages.py | `5e916f9b1587bd0afe07612c510094d5400b8ecbf6144bb6e78299eac7f0ce35`
launch.json | `b2ed74ea745f9cba6d94d77c181f9d3678370751cf6d59cb32e8aea4b5ca54c1`
done.json | `5e6b57c8b3c11e3f0f83ba8aae6ded5f40e1f360625d13604ca528136d87920a`
D/trace.json | `f0711bd790ffc3314d309ef14ed4f3cc051628f0da7a6de457c1f93cb703dd9b`
T/trace.json | `c06f5ec4bad18fc765e934573fe840f76ed50664cde68fc6608e9476e2c9dfe4`
R/trace.json | `457c03c4b5aa418ba56b797692d40e982f280079907427a05299e694cfec62ac`
M/trace.json | `daa3769053e99ae9b5bf3cfdd7e20cccf02bb461b695930dbf761c17931d3b54`
