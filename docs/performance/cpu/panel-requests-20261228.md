# Weighted panel materialization — 28 December 2026 UTC

**Local, untimed.** The installed compiler emitted fourteen libraries from one
[rank-five program](../../../compiler/examples/weighted_panel/panel.mdsl).
The [external consumer](../../../compiler/benchmarks/weighted_panel_requests/README.md)
intercepted ordinary C++ allocation requests during each synchronous invocation.
This isolates storage consequences; it is **not** latency, RSS or memory traffic.

## Where the bytes went

For shape 2×3×79×5×37, one dense panel has 87,690 float elements (350,760 B).
Its observed owner also requested 64 + 24 B. The weight tensor is smaller.
The program publishes a rank-four energy, observes that publication and
separately publishes a scalar. Neither output can simply disappear.

| Strategy | Full panel payloads | Requests | Cumulative B | Peak B, standard | Peak B, early |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unfused | 7 | 32 | 2,469,836 | 2,469,836 | 1,057,356 |
| Chain | 3 | 20 | 1,066,444 | 1,066,444 | 1,057,356 |
| Chain, input order | 3 | 20 | 1,066,444 | 1,066,444 | 1,057,356 |
| Chain, input order, loans | 1 | 14 | 364,748 | 364,748 | 360,180 |
| Bridge | 2 | 17 | 715,596 | 715,596 | 711,028 |
| Bridge, input order | 2 | 17 | 715,596 | 715,596 | 711,028 |
| Bridge, input order, loans | 0 | 11 | 13,900 | 13,900 | 9,332 |

Against each order-matched control, borrowing the two reads removes
2 × 350,848 B. Bridging the square across broadcast into the reduction
removes **one more** panel owner. It does not remove the weights, energy
or owning observation: the last row still requests 13,620 payload bytes
and retains 4,568 total bytes after result destruction. Early retirement
changes overlap, not cumulative bytes. In particular, fewer allocations
with chain alone did **not** reduce the early-release peak here.

## Identity and falsification

- Compiler `c74ca85c6f9724da530d17a303e7700bb4286bad`, probe
  `f798591a27245748082904991b5b212ce4d3fff0`. Relocated Linux x86-64
  scalar Release SDK, no OpenBLAS or sanitizers; Ubuntu Clang 21.1.8
  (6ubuntu1), C++20 -O2, x86-64, no fast math, contraction or LTO.
  The local SDK inventory was hashed before and after the run.
- SDK inventory SHA-256: `17146178e43057c0541cc3116145dd363d4ec58d954850d6ff51d66c4cef783b`.
  Probe receipt SHA-256: `cac2f31198e6ce7ddd02ef126cf630b3555a570c8eadf623e663f286806f2c5b`.
  These identify one retained run, not portable hashes for a different path.
- An independent replay reconciled 70 successful rows (five shapes ×
  fourteen arms), 1,196 request entries, one source identity and fourteen
  distinct bindings. In all seven matched pairs retirement changed the
  control artifact, not the arithmetic object. Replaying traces checks
  accounting; it is not an independent timing or execution run.
- For 2×3×5×4×7 the host denied every request in turn (262 slots).
  The source additionally repeats the five observation denials per arm
  with shifted overlap (70 more calls, not separately logged). Publication
  at site 10 must survive a site 11 failure; the later scalar must remain
  unchanged. The host also checks inaccessible outputs, exact result and
  observation bits, empty reductions, empty outputs and size overflow.
- Two probe revisions failed **before** the recorded run. `e5923c62`
  still expected the old scratch filename; `d3dc4c77` counted completion
  as a fallible operation. Use the actual panel file with exact line and
  column, and thirteen checked sites followed by completion at 14. Neither
  failure justified changing compiler behavior or weakening an oracle.

One synchronous installed workload and allocator layout cannot predict
other workloads. The comparison to make next is an uninstrumented,
order-matched latency run with the same publication and observation costs.
