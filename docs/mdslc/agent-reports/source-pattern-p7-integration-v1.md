# P7 integration checkpoint

## Canonical identity and bounded result

[PR #131](https://github.com/onlyxItachi/MatcoreDSL/pull/131) normally merged as
`ef865b868e1640de1b54656c29262c749bc507cd`, with parents
`cfcf6157a31dac6585ddc000947933bab804708d` and reviewed head
`e309383ed9d4b31713b5ea80755aa8e31e0a4b20`. Its tree
`69baebb135048560b4e10c546fe4ddab318c2016` exactly equals the reviewed head.
Canonical local main fast-forwarded cleanly. Issue #129 closed completed.
This is an engineering checkpoint, not a release or default-policy change.

The [physical result](../../performance/cpu/source-pattern-p7-2026-12-03.md)
is **QUALIFIED / MATERIALLY_LOWER** under its predeclared bounded contract:
one strict M/K/N = 33/35/37 source call, explicit old/peeled 5x3 requests,
512 retained Results per aggregate, two normal publications per kind.
All eight peeled/old ratios were 0.334444–0.345716: 65.4–66.6% lower latency.
All 160 measured aggregates / 81,920 calls enter the estimate; 32 warmups /
16,384 calls are retained but excluded from that estimate.
Independent artifact and raw-data review passed, including 25 re-sealed
counterfactual refusals. No repeat, favourable-sample filtering, isolated
peeling causality, general ranking, automatic policy or BLAS parity follows.

The actual SDK producer remains `344c254e98ab4b36744c262320c68857b2d5041f`;
the frozen executed harness remains `7318371798e115114ac113fe00bca36cef9e14e6`.
Neither is relabelled with the merge SHA. A fresh pre-merge **offline** replay
returned QUALIFIED with the original hashes unchanged and no native child.
P1/P5 outcomes remain immutable; P6's method proof is a separate checkpoint.

## Local and independent evidence

See [preparation](source-pattern-p7-preparation-v1.md) and the
[independent source/artifact/raw review](source-pattern-p7-independent-review-v1.md).
Seven untimed issued products passed their respective preflight, connected
numerical/effect/failure and end-K controls. Seven author and 27 independent
Python test methods, two narrow CTests and all six benchmark registrations
passed. Repository hygiene and whitespace passed.

The full retained-producer replay was **348 passed / 1 failed / 0 skipped of
349**: an old benchmark stamped 344c254 was correctly refused by the runner
requiring 25fb987. Normal build-only provenance refresh then passed the failed
test and all 12 affected tests, without changing the installed SDK or weakening
authentication. That first run is not rewritten as a clean 349/349. The earlier
fresh producer's 347-test pass remains a distinct source/configuration record.

Two explicitly selected GPT-6.2 Astra Ultra lanes separated implementation and
adversarial source/artifact/data review. The author's subsequent hosted-log
inspection is not a second author-independent code review or a hosted maintainer
approval. Root separately checked source, identities, result reconstruction and
final integration gates. Agent agreement is not a substitute for these receipts.

## Final-head hosted qualification

All **26 jobs** below succeeded on attempt 1 at exact head e309383. All completed
logs were inspected independently; no final-head job was cancelled or substituted.
Push workers checked out the head. PR workers checked out initial test merge
`047ac10fd0e87474bf7e05fe8fa326f9997f7e4f`; after the P6 docs merge, GitHub
recomputed `656e99ba04c2004157d586145bd79b16d3a5fa20` with actual parents
cfcf6157/e309383. Both complete trees equal the head/normal merge tree above.
The workers did not check out the later merge hash. Post-merge workflows are
separate from these pre-merge gates.

| Workflow | PR run | Push run | Successful jobs |
| --- | --- | --- | ---: |
| Native Linux | [47011468225](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011468225) | [47011443328](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011443328) | 18 |
| Windows | [47011468262](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011468262) | [47011443158](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011443158) | 2 |
| Native ARM64 | [47011468193](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011468193) | Not triggered | 3 |
| Legacy | [47011468345](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011468345) | Not triggered | 1 |
| Hygiene | [47011468206](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011468206) | [47011443265](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47011443265) | 2 |

Actual CTest scopes (PR/push unless distinguished):

- No MLIR, OpenBLAS off: 91/91 each. OpenBLAS required: 91 passes plus one
  packed-AVX-512 skip of 92 each.
- MLIR, OpenBLAS required: 358/358 each. With OpenBLAS explicitly off:
  row-contiguous 356/356 each; parameterized tiles 354/354 each;
  Debug 356/356 each.
- MLIR, OpenBLAS off: PR 340 passed plus 19 AVX-512 skips of 359; push
  359/359. Both separate vector invocations passed 1/1 and are not distinct
  additional tests. The 19 skips comprise one packed runtime, 13 strict ISA
  and five output-pattern tests. Independent SPIR-V validation and test-free
  production-build checks passed; neither is physical GPU execution.
- Each ASan+UBSan lane: retained 236/236, separate SPIR-V 2/2, private peel
  44/44 and source peel 4/4. Each TSan lane: 4/4 runtime tests.
- Windows PR: 52 passed plus one skip of 53, 32 plus one skip of 33, and
  ASan 1/1. Push: 53/53, 33/33, 1/1. Both skips are packed AVX-512.
- ARM scalar/output-tiled: 130/130, 44/44, 4/4 each; row-contiguous:
  132/132, 44/44, 4/4. No skips in those native ARM selections.
- Legacy smoke and both hygiene scripts passed. Legacy SM90 low-precision
  cases were unavailable/skipped, not physical GPU qualification.

Both P7 synthetic registrations ran on 14 Linux full-suite workers. Their
absence from narrowly selected sanitizer, ARM or Windows groups is not a pass.
The 23 CTest skips above are invocations across four jobs, not 23 distinct tests.
No hosted worker collected new P7 timing data. No cross-job unique-test total
or universal hardware qualification is inferred.

External root `/var/tmp/mdslc-p7-compare.veyht1IL` retains the sealed evidence and:

| Receipt | SHA-256 |
| --- | --- |
| pr131-final-checks.json | `7f170f43d0cbf5b35510374815e0c61c7d7732ea7a8fe33348145bee324dfc76` |
| pr131-hosted-ci-independent.md | `6db832fd5de1057df2871996a23bdaaeddcad5712ba8df4487ba79e3f0624981` |
| pr131-reviewed-job-logs.json | `827a04f4384aa6e933493c30aefe0b4f080a6ee4d519d31fb407bee986815510` |

The last receipt binds individual downloaded-log digests, actual checkouts,
test counts, named skips and step results. Hashes are not backup copies,
signatures or executable-import authority. Preserve the originals.

## Exactly one next boundary

[#120](https://github.com/onlyxItachi/MatcoreDSL/issues/120): bound every logical
element count of the optional whole-static vector-readiness recipe before
upstream Transform. Canonical temporary vectors have M*N*K volume even though
the final contraction uses rank-two vectors. This is private representability
hardening, not a target width, source tensor-size cap or execution expansion.
Its separate candidate PR #132 must pass its own review/CI; P7 does not qualify it.
Issues #15/#20, existing execution routes, PR #84 and historical PR #109 remain
separate. Major architecture or performance-policy choices remain maintainer
discussions, not implied by this one measured improvement.
