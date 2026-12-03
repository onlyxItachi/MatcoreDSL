# P7 independent review

This report concerns [Issue #129](https://github.com/onlyxItachi/MatcoreDSL/issues/129),
after the P6 canonical merge `25fb987aa413ab245fda58222214b6d931b7ac1b`.
The design and synthetic review below preceded the separate untimed physical
preparation review at the end. Neither is a P7 latency comparison.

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

## Actual preparation: seven issued products, no P7 measurement

**Accepted.** The root operator completed one untimed preparation using the
frozen harness `7318371798e115114ac113fe00bca36cef9e14e6` and retained
344c254 SDK. This review used independent stdlib code reading original files
and ELF tables, with no campaign estimator/ELF/verifier imports and no
generated binary, compiler, or new preparation subprocess. The capsule is
`/var/tmp/mdslc-p7-compare.veyht1IL/prepared-v1`; record and seal SHA-256:

- `194a173e026b91b9ee5b33afaae29bfacf63d16915f32fc48c7722462fb2ff34`
- `4771e203a6616c4044e29dc3a15e76ad1038924b8dd0588c5143dd66dc0e7177`

I rehashed all 310 catalogued files (record and seal are additional), 82
distinct single-link owned source/product files, 72 tool/loaded-file pins,
21 harness inputs and the 23-entry historical SDK inventory. The recorded
historical commit/tree and fixture Git blobs, seven tool dependency closures
and producer/build-log digests rejoined the retained P6 originals. The
76 unique-PID commands were ordered within their own/common deadlines; all
used the specified argv/cwd/environment, had zero exit/empty stderr, and
qualified numerical children were pinned to CPU2. There was no measurement
or endpoint sleep invocation. Preparation took 60.035074555 s, 687,177 raw
bytes and 1,695,488 product/input bytes; these do not measure peak RSS.

All four timed source reads matched the frozen rendered source digest.
Matched roots really did have equal same-root source contexts across kinds;
the two physical roots had different contexts in this issuance. The table
contains SHA-256 prefixes; full values are in the sealed record above.

| Role | Source context | Binding | Executable | Actually requested private DSO |
| --- | --- | --- | --- | --- |
| O1 | 98ed5df1316 | 365bdaf9b6c | a1dbfb726a1 | 6a9ca01f32d |
| O2 | 5d045125eab | 1d6f99084d4 | 6ebc0d1abf9 | 8ce3288d0e8 |
| Q1 | 98ed5df1316 | 0bc4382aaf5 | 438f079fc23 | b7bb9f104f8 |
| Q2 | 5d045125eab | 6dffe35592a | ed8fd6a2a69 | 05e755f6b68 |

For every product I independently recomputed the old/peeled domain-separated
binding over the actual manifest prefix, all eight stage hashes and DSO hash.
All joined the correct physical output, source entry, request and loader
dependencies. The four timed preflights' observed modules exactly matched
the expected binary/own private DSO/canonical Runtime and recorded system
libraries; the other three products' loader lists and successful control
commands are not represented as during-execution mapping samples.
Same-kind controls and timed products shared all issued stage bytes.
Semantic, structured and bufferized stages agreed across kinds; the
scheduled/LLVM/object implementations were appropriately different. Old
LLVM had one strict mul/add body under dynamic K; peeled had two, with full
width 3 and residue starting at `3*floor(N/3)`. The intended untiled K
starts at zero, tests the dynamic K dimension and increments by one. No
reassociation/contraction permissions were inferred from the integer inputs.

Independent ELF64 decoding compared each complete ET_REL leaf/wrapper with
the actual linked DSO functions: all non-relocation bytes agreed. Old's
778/763-byte functions had five actual PLT32 calls to memset each; peeled's
1,717/78-byte functions had five calls to memset and one wrapper-to-private-
leaf call. Displacements were resolved to actual PLT/GOT/dynamic symbols
or the intended local symbol; no relocation was treated as an unchecked hole.
All seven actual LLVM/object products matched the retained known 5x3 stage
bytes of their own kind. These are structural joins, not an assertion that
an imported primitive can be executed.

The four complete executable files differed but their entire host `.text`
was byte-identical, SHA-256
`2e8623b2cc25fd4f65c2a0bbf1d163bf9c12cf3f96b6caa054034bf8ad18257d`.
For each executable the aggregate (2,224 bytes), Data::call (306), and wall
helper (267) exactly matched the retained P6 host functions without masking
a single byte. Every disassembly instruction's extent and all 127 direct
call targets across the three functions rejoined the actual ELF. The clock
ID immediate is 1, the resolved target clock_gettime. Result reservation is
before the first wall call at 0x929b; Data::call enters p1_pipeline and the
loop moves Results before the second wall call at 0x9329; owner-vector
destruction is after it. This is not a claim about isolated leaf latency.

All four preflights reported sizeof(Result)=80, 442 checks and the independent
12 exact K35/139/140 witnesses, in sequence order:
`[-20,-106,306,338; 301,14,85,-148; 303,11,79,-157]`. Both separately
issued connected controls completed 68 cases / 111,292 checks, no failures.
The peeled end-K control completed 792 cases / 196,420 checks, zero failures;
728 full, 364 width-one, 364 width-two, 40 inapplicable-K observations. The
timed N=37 cell itself exercises width one, not every tested end-K case.

Thirteen counterfactuals on in-memory copies were rejected by the separate
derivation: same-kind executable substitution, opposite-kind DSO, substituted
source context, wrong source path/flag, wrong control object, jointly edited
preflight receipt/count, wrong end-K tail count, and removed requested DSO
from the loader output; plus changed non-relocation and PLT displacement bytes
in one old and one peeled linked leaf. No original was modified. This does
not authenticate an adversary able to fabricate the entire trusted capture.

**Disposition:** this exact preparation clears the independent artifact,
correctness and oracle gate for **one** collection, conditional on the root
operator's remaining prerequisites and quiescent host checks. No timing has
been inferred from preparation, and no source or runtime policy is qualified.
