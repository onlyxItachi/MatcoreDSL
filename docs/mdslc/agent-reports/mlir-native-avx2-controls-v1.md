# Forced strict AVX2: benchmark handoff

Based on `a49a77fd82edfd1469de33a9e6d0aa7f68b5348d`. The separate
[preregistered AVX2 phase](../../../compiler/benchmarks/mlir_native/README.md)
compares hybrid/native × forced scalar/AVX2 on the same observable-C source.
No production, build, workflow or runtime changes. This is not qualification
of new binaries or a performance result.

The executable shell's forced policy can be checked directly: a unique
reachable Session constructor receives the Options byte in ESI. The checker
requires the actual same-slot store/load and right constant (2 vs 7); unknown
encodings refuse. The existing forced runtime switch has no fallback. The
wide-source CandidateReport probe with its own private DSO must actually pass
on the measured CPU. Timed products are authenticated, must reach the right
wrapper in their owning DSO and verify every result; their calls are not
individually instrumented. No debugger, tracing privilege or new emitted
artifact is required.

The unchanged `measure.h` contains the admitted workload's timer and oracle.
Only `two_gemm.mdsl`'s host entry adds an optional per-process token envelope
around its output. New fixture SHA-256:
`1c61b64e8644446b00f795ef5cf2830432fdb901ccd9444aa5467389e52fb8b8`.
The prior pure-pair/measure header digests remain
`a2d17eb97ffe5f63d121203394d3d5397982984c2ccb8eff3a725ffd839095c5` /
`67f63138d35132aa602415943f2975a3a5d6a059a44c615d2abb1b53aa90598c`.

Lightweight Python tests: **9/9 passed**, including stale or spliced AVX2
records, launch order/completeness and malformed or unreachable policy setup.
As an independent parser sanity check, the four retained 387b65c benchmark
host disassemblies all yielded the expected scalar request, without executing
any artifact. The new AVX2 shell and package still need fresh physical checks.
No builds, generated program executions, benchmark preflight or timing here.
