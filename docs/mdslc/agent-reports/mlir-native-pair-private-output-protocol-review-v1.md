# Private pair outputs: preflight and measurement review

Reviewed harness `5282fe7c75a60bc94b3a969657ee5fa6960c49a3`, parent
`387b65cb1e0111def6b6904a31cd09f74c38b38f`; treatment source `7df9ff5`.
No blocker to **supervised preflight**. This review is not a passed preflight,
an emitted-code or sanitizer result, or timing authorization.

- The producer is the only intended change within the two comparisons:
  A/B hybrid old/new; C/D native old/new. All issue the same absolute pure-pair
  source with prefix A, both publications, ordered f1/f2 and owning observations.
  Both native arms demand the real pair, baseline shims, and the same control and
  pre-LLVM stages. Neither old timing samples nor preflight cells are imported.
- Old driver, stock pair IR/object/DSO, runtime, source and scalar oracle are
  pinned. The recipe checks actual new IR against old bytes with exactly two
  added definition attributes. Stock and private objects match in full within
  each producer; the common runtime and pair-hole kit match byte-for-byte. The
  externally resolved candidate/Runtime, native bundle digest and the unique
  checked pair import actually reaching its DSO wrapper are checked. Host
  executable .text must be byte-identical old/new within each pipeline.
- The historical receipt `211a24515319b0d9709b04875478acea0170ba3de1b6a379e845c9fb6c2a85b2`
  contains disassemblies of the old hybrid and native fused math. Applying the
  new normalizer to those archived wrappers yielded 325 identical non-padding
  instructions, list digest `cffa3edc43e9938f70d6e3131867f92cb63bce56f8cf0e854fee4460097cdccc`.
  The archived native pair object also equals the pinned full stock-object hash.
  No old artifact was executed for this review.
- Each cell uses two complete Williams blocks, 32 independently launched and
  pinned processes, one warmup and five measured aggregates/process. Per-call
  bit/observation verification is outside the timed interval, but every call
  must verify. The live collector matches its per-launch token and cell; the
  analyzer checks row order, token uniqueness within the cell, samples, calls
  and summaries. Raw spread, floor and eight paired direction checks are
  unchanged. Completion is not itself a directional verdict.

Two trust boundaries matter. First, the new SHA argument must come from an
independent qualified build of the chosen clean head. The harness compares the
production file *set*, not the blobs in those two paths; verify the integrated
issuer implementation/header match the reviewed `7df9ff5` blobs. The old branch
and an independent earlier build currently have the identical 73 filtered
cache settings; the treatment build has not yet been checked. Second, differing
normalized instructions in the reached math is necessary, not sufficient, for
the proposed store-elimination mechanism. Read both reductions in actual stock
and source wrappers before deciding whether to time. An exit status of zero is
not a readiness verdict: `NO_MACHINE_CODE_CONTRAST` carries no samples, and
`PREFLIGHT_ONLY` is only a static comparison. Do not relax a failed comparison
to obtain a timing.

Ran only `PYTHONDONTWRITEBYTECODE=1 python3 compiler/benchmarks/mlir_native/tests.py`
on the reviewed revision: **11/11 passed**. The registered CTest also invokes
this script by path, so sibling Python imports resolve. No build, generated
program, preflight or timing was run; no production or harness code modified.
