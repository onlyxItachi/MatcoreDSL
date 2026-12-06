# Source-native mathematical visibility: integration ledger

This ledger distinguishes qualified feature heads, actual canonical merges,
documentation-only composition, frozen local producers and performance evidence.
An old successful head never qualifies changed production source. Skips are not
passes; a merge tree reconstructed locally is not a hosted test checkout.

## #145 — actual source-derived strict pair, merged

- Submitted head: `ffb97fa96b069b213b375125cd9608c59151a8fb`.
- Local clean producer: `387b65cb1e0111def6b6904a31cd09f74c38b38f`, 367/367
  tests passed without skips. Submitted head changes only documentation from it.
- All 26 submitted-head hosted checks succeeded across the eight workflow runs.
  Both direct native sanitizer scopes passed all nine tests without skips.
  Required-OpenBLAS Release passed 370/370 on both events. Final PR scalar
  Release registered 371: 352 Passed, 19 explicit AVX-512 skips, zero failures;
  all nine native tests and benchmark analysis passed. Push scalar Release
  passed 371/371. Other configured profiles/platforms are regression coverage,
  not additional native-pipeline target authority.
- Hosted PR checkout: `6255e5cc00ad228e4fe993c4bd632edf49515023`, root
  `41cff7bf5fbb5b83e270c9d1811ff60bf7807728`, equal to submitted head's tree.
- Actual normal merge: `14707859ed98a14cfb0393daeae0d1f7bc5e8d99`,
  2026-12-05T22:43:47Z. Parents, in order:
  `e64cf6d33a7608e6a7908fc7ea92e128c19c26a4` and the submitted head.
  Actual tree: `897df6133793172aa2729525498a392e36e18403`.
- Root and independent reviewer reconstructed that exact tree before merging
  and checked it afterward against GitHub and the clean canonical checkout.
  Only three previously qualified #144 documentation paths differ from the
  tested head: CURRENT_STATE, MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1 and its hosted
  qualification report. Every compiler/test/build/workflow/AGENTS path is equal.
  No claim that CI checked out the later composed root is made.
- [Premerge review](https://github.com/onlyxItachi/MatcoreDSL/pull/145#issuecomment-7447010735),
  [actual merge verification](https://github.com/onlyxItachi/MatcoreDSL/pull/145#issuecomment-7447017467),
  [final scalar job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47569641717/job/145829269747).

The [pair experiment](../../performance/cpu/mlir-native-strict-pair-20261205.md)
qualified a larger-cell slowdown in both pipelines; the small cell was
inconclusive. Execution qualification does not turn that into a speedup.

## #146 — private output fact transport, merged

- Submitted head: `8376f79b0559b231f8dbdd8cec5a6bf85fac0aea`.
- Preserved local producer `8af58bd` passed 367/367 without skips.
- All 26 exact-head checks succeeded. Push scalar readiness 1/1 and full
  371/371 passed without skips; final PR scalar registered 371, comprising 352
  passes and 19 explicit AVX-512 skips. Final PR ASan registered 298, comprising
  279 passes and 19 AVX-512 skips. Both direct native sanitizer scopes passed
  all nine tests without skips. Required-OpenBLAS Release passed 370/370 on
  both events. Neither of the two final jobs timed out; both took about 76
  minutes within their 90-minute limits.
- Historical PR checkout was `fbd1bb3856d2b88a6e4bf7a8ee2fba9065948acd`;
  that checkout is not the later composed canonical tree.
- Actual normal merge `2e1e48f1235dea430d863b1ebf283745210bb0d2`,
  2026-12-05T23:10:52Z, parents `14707859ed98a14cfb0393daeae0d1f7bc5e8d99`
  and the submitted head; root `9326a49bd59d814ccf8eb63dc58ab59df8cae1e6`.
  Root and independent reviewer checked the prospective and actual root.
  Only the same three already-qualified #144 documents differ from the tested
  head; all production, tests, builds, workflows and guidance are identical.
- [Premerge evidence](https://github.com/onlyxItachi/MatcoreDSL/pull/146#issuecomment-7447370669),
  [actual merge](https://github.com/onlyxItachi/MatcoreDSL/pull/146#issuecomment-7447382495).

The independent [mechanism review](strict-pair-private-output-linked-mechanism-v1.md)
demonstrates removed running stores, not qualified lower latency.

## #147 — source-derived strict AVX2, merged

#147 submitted `1a03c881262821c915862376a39d5ffa9f7a3775` is the separately
forced source-native AVX2 route. Fresh local focused 5/5 and affected 30/30 passed
without skips; full local 369/369 passed without skips in 1852.64 seconds,
log SHA-256 `d8a178487d3c2e202358e219da257380d7b583c49895842e4001200124ac7e52`.
All 26 exact-head hosted checks succeeded across eight runs. Both direct native
ASan/UBSan scopes passed 11/11 without skips; the broad sanitizer selector
passed 236/236. Push and PR scalar Release passed 373/373 without skips.
Final required-OpenBLAS PR selected 372: 353 passed and 19 explicit AVX-512
skips, including all eleven native tests passed. Its production-without-tests
step was conditionally skipped; that build passed in the designated scalar job.

The tested PR checkout `b77f6d765fb0e759a09f34a888bcf69c3c87388a` has root
`4f4164bf9cf0cb3f6a18e1a6dfaf35e779559a63`, identical to the feature head.
Actual normal merge `236b1ed757b59a3da281599161f87753747ed42f` at
2026-12-06T00:10:44Z has parents `2e1e48f1235dea430d863b1ebf283745210bb0d2`
and the submitted head; root `496a32d674c1e65b62dfd716b0b8e88f346ec5e7`.
Root and independent reviewer checked the prospective and actual tree. Only
the same three qualified #144 documentation files differ from the tested head;
the later composed tree was not a hosted checkout.
[Premerge record](https://github.com/onlyxItachi/MatcoreDSL/pull/147#issuecomment-7448148703),
[final provider job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47576573220/job/145851123668),
[designated scalar job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47576573220/job/145851123610).
The [timing receipt and interpretation](../../performance/cpu/mlir-native-forced-avx2-20261206.md)
retain the small-cell regression and larger-cell instability. Its older b1c27cb
head failed a shared-parser diagnostic assertion in hosted ARM; that failure
was corrected without weakening the original test. Its interrupted local
full-suite run is not a pass and does not qualify the corrected head.

## #148 — combined qualification and normal merge

#148 is the qualified postbuffer row-contiguous pair implementation. Frozen timing
producer `7405e8f` passed 24/24 affected tests without skips, including actual
normal/ASan, source and relocated execution; its full 368 suite was not run.
Combined producer `c1f1fcd` passed 28/28 affected tests without skips in 582.19 s
(log SHA-256 `222da0510f6a5d356067cb80c337791ed2562b3a33a5592fe7736a3b1078af29`);
its own full 370/370 passed without skips in 1841.79 seconds (log SHA-256
`7db50e9e093697c345a1a9288574e0557a25783048a2df6fa504cd63e55c4e0e`).
All 26 exact-head hosted checks subsequently succeeded. Neither producer is qualified by borrowing
#147's regression result. Both registered timings are now complete, after the
host became quiet. The [old/new M/K/N comparison](../../performance/cpu/mlir-native-pair-row-contiguous-20261206.md)
failed stability in both cells; no latency conclusion. The separately registered
[same-producer four-way comparison](../../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md)
qualified 38.1–40.0% lower hybrid and 39.0–42.0% lower native latency for the
complete fused implementation versus unfused scalar math at 33/35/37/31 only.
Its small cell was inconclusive. Neither result isolates SIMD/M/K/N benefit
or changes a default policy; both were independently reviewed with raw receipts.
The source-neutral semantics, original witness, runtime guards/defaults and
independent GPU/SPIR-V routes remain authoritative throughout the campaign.

Both push and PR scalar Release passed 374/374, required OpenBLAS 373/373,
Debug 363/363, broad ASan/UBSan 237/237 including all ten pair tests, and direct
native sanitizer scopes 11/11. No selected #148 CTest case was skipped.
Windows checks passed 53/53, 33/33, 1/1 and 2/2; Windows UBSan was not run.
ARM scalar/tiled passed 130/130, row-contiguous 132/132, plus 44/44 and 4/4
in each job. Independent review inspected all 26 completed job logs.

The push head `c1f1fcd2d89fe70229d8913d040072a6421eb96b`, historical PR checkout
`6c0a16fbfe811f0ad57fa145c20b07a7287dab2f`, prospective integration and actual
normal merge all have tree `83412968806e8fe82ec835f7d8a5ce59fce1ae3c`.
Actual canonical merge `b00caf568d1753368729cbc519b77dac17d50399` at
2026-12-06T20:35:15Z has ordered parents
`236b1ed757b59a3da281599161f87753747ed42f` and the submitted head. Main was
fast-forwarded and verified clean. Historical #149 head `6a4810b` also had
26 successful checks, with 20 explicitly skipped AVX-512 invocations across
two jobs; those results do not qualify subsequent checkpoint source changes.

At 00:04:47Z, ordinary cancellation was requested and later confirmed for
superseded post-merge push/main run `47578517584` on #145's `14707859`; it still
occupied four runners while current main `2e1e48f` had replacement run
`47581006128`. This historical post-merge run is cancelled, not passed. It is
distinct from the 26 successful feature-head checks used for #145 integration.
Current main/#147/#148 gates were left untouched; no other repository was changed.
After #147 merged, the same independent/root check identified old-main
`2e1e48f` run `47581006128` as superseded by `47586357805` on current
`236b1ed`. The old run was normally cancelled, not passed; current canonical
and #148 gates remain untouched.

## Independent compile-only opportunity

While quiet-host timings were blocked, a single sub-second replay in
`/var/tmp/mdslc-pair-column-peel-rxv5hnj6` reproduced c1's control LLVM and full
object before applying fixed output-column tiling/peeling. It changed no frozen
producer or production issuer. The [independent object review](strict-pair-column-peel-object-review-v1.md)
finds register retention in both full three-column reductions, not their tails;
it also records narrower packing, a new wrapper-to-leaf call and code growth.
The [replay instrument](../../../compiler/experiments/pair_column_peel_v1/README.md)
and its falsifiers are inspection-only. Neither object was linked or executed;
this mechanism does not establish source/runtime qualification or speed.
