# P7 independent review: proposal and synthetic gates

This report concerns [Issue #129](https://github.com/onlyxItachi/MatcoreDSL/issues/129),
after the P6 canonical merge `25fb987aa413ab245fda58222214b6d931b7ac1b`.
It does **not** report a P7 native execution, measurement or result.

## What the design can answer

The sole primary question is coarse whole-source-call latency of these old
and peeled 5x3 implementations at M/K/N=33/35/37 with 512 retained Results on
one host. The two ordinary same-kind publications are controls in that
experiment, not independent hosts or exhaustive linker/allocator variation.
The paired old/peeled arm shares its physical source root; the two roots have
equal-length paths and byte-identical fixture contents but distinct file
identities. Distinct paths neither require nor imply unequal binding, code
hash or SONAME. Artifact identity must include the actual loaded private DSO,
not just a file found under the expected basename.

The fixed order has eight adjacent pairs in each block; every ordered pair is
present once per block. Within-block directed adjacent-executable transition
histograms agree, with no immediately repeated executable among the 32
measurements, even at the block boundary. The initial O1 verify-only child
does precede an O1 measurement; the transition claim excludes endpoints.
This fixes the discarded proposal's one/seven immediate-repeat
imbalance; it does not balance higher-order effects. Endpoint O1/Q1 controls
are not four separate end-of-campaign correctness runs.

Publication ratios O2/O1 and Q2/Q1 have four observations each; the primary
Q1/O1 and Q2/O2 ratios have four each. All are canonical-direction quotients
of positive exact process means, not direction-of-launch ratios. A qualified
coarse category needs all eight primary observations to lie in that category.
Exactly 2/3 and 3/2 belong to the lower and higher categories respectively;
strictly between them does not imply equivalence. Do not condition on
scheduler observations, pool publications, infer an effect from one pair, or
impose an absolute repeatability bound across old and peeled *together*:
that last rule would forbid the very material difference under test.

## Independent design checks

The adversarial test file fixes both orders independently of the estimator
under review. Its separate rational implementation reconstructs every mean
and ratio from synthetic positive integer intervals. Cases include all
materiality/null edges, one nanosecond of disagreement in any oriented pair,
a median-hidden stall, incomplete and mistyped rows, an individual floor
violation at every process position, ratio spread, and within-kind absolute
instability despite satisfactory separate-publication spans. Conversely a
24-fold synthetic difference must remain classifiable when each kind is
stable: this is a test vector, not a measurement. The separate output oracle
sums exact integer K prefixes and encodes IEEE binary32 words, independently
recovering the ordered K35 hash and the 12 K35/139/140 witness values. Such
friendly integer data cannot on their own prove strict FP, alias, ownership
or error-frontier legality.

The first host checker joined direct-call bytes but did not bind other
instruction bytes to their reported disassembly. That would leave the actual
clock-ID immediate and loop/move instructions unchecked. The revised checker
requires full byte coverage, qualified instruction encodings and resolved
relative references. On the retained P6 host ELF (inspection only), all three
original host functions passed; a disposable copy changing the actual
clock-ID immediate from 1 to 3 at file offset 37054 was rejected. Editing
the objdump instruction-byte field to match that changed ELF still failed
the pinned encoding. Original wall helper SHA-256:
`f2c60ebb3fb273aee59a6fa7de4d6ec7c12fe89bf81e7303f2d0fba316386ce5`.
No native workload was executed in this check. This is an observer-review
counterexample and fix, not evidence that a released source feature used a
wrong clock or that any P7 product has been inspected yet.

An independent offline read of the retained P6 producer and prepared receipts
recovered the original 344c254 commit, compiler tree
`769aa13271479540f852201631d0604ead603c05`, seven tool dependency closures,
and 62 pinned paths in that old preparation. The producer record hash is
`f0adb96d70572b2de7f4125dff070489f1acf8c3688c999b246e6682458eb387`;
the old prepared-record hash is
`23df1ed4e131dae0f74de821f5401c47ccd4b73ff7c4bb27254ace1df36b6813`.
This verifies the historical input, not any prospective P7 output. The new
preparation graph contains **76** labelled recorded commands (12 common, ten
per timed publication, eight per control) plus one separately counted
external-directory safety query. This ceiling does not count tools' internal
subprocesses or the SDK's historical build. Separately the collection would
have at most 34 experiment children plus its directory query; the offline
audit launches no children.

The first bootstrap added the P6 helper directory to Python's module search
path. Isolated mode alone would not then protect a transitive stdlib import.
The revised entrypoint loads one named checkout bootstrap and exposes a
fixed-name finder, not a directory of arbitrary modules. Tests run fresh
`python3 -I -S -B` interpreters in a disposable checkout subset, with decoy
`subprocess.py` and never-before-imported sentinel files separately beside
P6 and P7 helpers. Both the CLI `plan` and an entrypoint probe succeed without
executing the decoy or making the sentinel importable. This addresses the
unbound-module counterexample under a trusted interpreter/checkout; it is not
a hostile-OS sandbox. The physical collection and offline audit must not
import code supplied by a capsule.

The **27 independent Python tests** also cover all 34 raw slots, endpoint
placement, 32 measured processes, per-process source/executable/DSO/object
identity, same-kind substitutions despite matching content hashes, wrong
argv/cwd/environment, changed outputs or arithmetic, PID replay, clock
windows, the exact unrun suffix after a refusal, and an evidenced prelaunch
deadline without a child. Independently generated synthetic records with the
right roots pass raw replay. Counterfactuals with recomputed command byte
hashes and outer catalogs reject an extra file or directory, an edited gate,
forged states/mean/ratios/category, late terminal PASS, or a replacement inode.
An interrupted endpoint must carry its actual EINTR receipt; nonempty stderr
or an unexplained exit is invalid, not permission to discard the child.
Synthetic raw tests use an explicit stand-in *below* the mandatory real
preparation check. They do not assert that a synthetic capsule passed the
public artifact audit. The subprocess bootstrap tests run Python itself,
never the compiler or a generated native workload.

**Pre-artifact disposition:** design and synthetic checks clear this
implementation for one separately authorized *untimed preparation*. They
do not clear collection. In particular, an unexpected real code fingerprint,
source-context mismatch, failed numerical control or resource limit must
stop qualification; a historical artifact that passes is not a substitute.

## Gates not discharged by synthetic checks

Before collection: audit the ordinary seven issued products from the actual
SDK producer `344c254e98ab4b36744c262320c68857b2d5041f` and its immutable
compiler tree; authenticate source/root and physical executable/DSO/primitive
identity and the old/peeled request domains, including independent numerical,
effect/failure and end-K controls. Inspect the actual host clock/call/move
interval and release exclusion and both actual issued recurrences, not solely
the human-readable objdump receipt. Attest the immutable artifacts, exact
command census, resources, source closure and run-specific gates.

After collection (if independently authorized): retain every sample/refusal,
verify the catalog, identity and chronological joins, and reconstruct the
entire disposition from raw observations separately from the collector. A
qualified outcome would still not isolate peeling, establish an optimizer
rule, reclassify P1/P5 or qualify a second target.
