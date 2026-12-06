# Same-producer fused versus unfused: independent receipt review

**The strict fused pair had lower whole-region wall latency on both routes
at M/K/N/P = 33/35/37/31.** The smaller cell was inconclusive. Neither
pipeline-to-pipeline comparison established directional separation in the
larger cell. This is the separate [preregistration](../../performance/cpu/strict-pair-mkn-four-way-protocol-20261206.md)
from `b5a5338`, not the old/new inner-schedule comparison.

I audited the completed `timing-pair-mkn-four-way-c1f1fcd/evidence.json`
(SHA-256 `7fbc2507e1f6b4f55811780d9329ffc6803776383bbe3a722863a3c6165ad4f6`)
without executing a product. All 45 frozen files rehashed and all 106 commands
succeeded. The clean `c1f1fcd2` source, Release build, driver `fc0f4ff78bbf…`,
both fixtures, Runtime, stock DSO, scalar/pair LLVM and objects, and pair
manifest match the preregistration. The producer's 28/28 affected and 370/370
full-test logs are distinct from this timing; the full log hash is
`7db50e9e093697c345a1a9288574e0557a25783048a2df6fa504cd63e55c4e0e`.

For A/C, I traced the public entry to the actual shell and constructor. At
`0x4645` each shell stores `$2` in `-0x29(%rbp)`, loads that same byte into
`%esi`, then calls the Session Options constructor at `0x4654`.
`Candidate::generated_strict` is 2; explicit requests survive
`selectedCandidate` unchanged. The strict switch calls the scalar wrapper
or returns unavailable; it does not try another implementation. The measured
dimensions are nonempty with nonzero reductions. Thus the scalar choice
rests on more than a path through the multi-candidate dispatcher; the launches
did not themselves emit a per-call candidate report.

Hybrid A reaches two checked single calls, B one checked pair. Source-private
C has two single calls/nine control branches; D one pair/eight, both three
reads. All paths retain the same canonical Runtime; A/B resolve to the pinned
stock DSO, C/D to the matching private scalar/pair DSOs (`ca096f39…` and
`f9edd0c8…`). I compared C with stock scalar and D with stock pair: complete
LLVM, object and all six retained math sidecars match byte-for-byte in each
case. D binds the postbuffer M/K/N Transform and payload hashes, not the old
pair or an AVX2 request. From each checked import I followed the owning DSO
to its wrapper. After normalizing addresses, all 188 scalar-wrapper
instructions match A/C, all 349 pair-wrapper instructions match B/D. The latter
contain four packed and two scalar multiply/add pairs spanning the two
contractions. These checks concern compiler-owned production outputs, not
imported IR.

I reconstructed the actual commands 40–103 and their stdout: two Williams
blocks per cell, 64 distinct child tokens, CPU 2, 64 warmups and 320 measured
aggregates with all calls verified. The same source/oracle checks prefix A
and final E, publications and success frontiers; private C is not observed.
Every unrounded group ratio reproduces the receipt:

| M/K/N/P | Minimum wall time | Raw max/min A / B / C / D | B/A hybrid pair/unfused | D/C native pair/unfused | C/A | D/B |
| --- | ---: | --- | --- | --- | --- | --- |
| 2/3/4/2 | 5.252 ms | 1.062 / 1.548 / 1.556 / 1.065 | 0.973–1.109 | 0.887–1.011 | 0.992–1.134 | 0.907–1.023 |
| 33/35/37/31 | 2.821 ms | 1.095 / 1.080 / 1.058 / 1.111 | 0.599826–0.618976 | 0.579625–0.610306 | 1.015672–1.061758 | 0.994258–1.023710 |

Small B/C violate the 1.20 raw-spread limit: **all** small-cell contrasts
are inconclusive. In the larger cell all four arms met stability and floor,
and all eight B/A and D/C ratios met the 0.95 rule. This is a bounded
comparison of the final fused implementation with unfused scalar math on one
host and source, not attribution to loop order, SIMD or fusion in isolation.
No BLAS comparison, faster-default claim, pooling, exclusion or retiming.
