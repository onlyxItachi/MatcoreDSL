# New pair versus unfused region: separate preregistered comparison

Subsequent status: the one registered run is [complete](mlir-native-pair-mkn-four-way-20261206.md).
The original preregistration below is retained unchanged.

Registered before either new MKN timing has run. The old/new pair experiment
answers whether the inner schedule improves the already fused pair. It cannot
establish whether that pair beats unfused execution. Answer the latter once,
with the existing `--phase fusion` runner, after the combined producer's own
affected, source/installed and full standalone gates pass. This run does not
depend on obtaining a favorable old/new result. If a quiet host is unavailable,
record it as unrun; do not knowingly time alongside builds or other workloads.

Use clean combined source `c1f1fcd2d89fe70229d8913d040072a6421eb96b`,
`build-pair-mkn-integration`, coherent 21.1.8 Release scalar/OpenBLAS disabled.
The registered driver SHA-256 is
`fc0f4ff78bbfa0a65c6cfa7c63ca39de4b56e7862a0ba763c3a8c1aa59049a28`.
The build is not yet qualified by this registration. Verify these identities
before launch and against the retained products afterward:

| Artifact | SHA-256 |
| --- | --- |
| Stock scalar LLVM | `171063e15ecf94bffdb881f9c7fb93db412731244cf07c74610abfe969ffc540` |
| Stock scalar object | `07a18b41182f864d2ddbf9332f7c476d02406290c7df4e14dec3cd4286eb95a4` |
| Stock pair LLVM | `ae8271384a05fb268e0872acf6571b6882e99a021fffe3bed80526c243fb5cf8` |
| Stock pair object | `66c9c31a58e7536240ab8abd1f4f1bd775e9d0a3bf47a76841f52de4c4bc2144` |
| Stock pair manifest | `ad424e275e83d1c141b7951e392cfe12c339ebc42e12665beef1263cf6eededa` |
| Stock candidates DSO | `1c50d5839599c61bc25cf34b0332124476e9d824dc6439165e00402b94d7b296` |
| Runtime | `77a36caa77ae6a2b3a3541756106abaa3dbeb9eacb1d0a745eb170870f79b49b` |
| `pure_pair.mdsl` | `a2d17eb97ffe5f63d121203394d3d5397982984c2ccb8eff3a725ffd839095c5` |
| `measure.h` | `67f63138d35132aa602415943f2975a3a5d6a059a44c615d2abb1b53aa90598c` |

The pair manifest must bind `both_postbuffer_generalize_mkn_v1`, unchanged
private aligned E22/panel29 facts, the original tensor schedule, pre-inner
buffer and actual postbuffer payload. Its inner Transform SHA-256 is
`ed133bffd85e9854cd2c53ea9b969054afa58f824b10a59c4173b2a5d40610c5`;
postbuffer payload is `94f127d11d430ceeced0b6af416711ad91d28d519c29022fedb022358ea043c2`.
Independently corroborate complete source/stock LLVM and object equality,
retained stages, actual loaded owners and reached wrappers. For unfused A/C,
inspect the shell's forced candidate value 2 and no-fallback contract: reaching
the multi-candidate `Session::gemm` is insufficient to prove scalar selection.
For B/D inspect the distinct checked pair import and both actual contractions.

The existing runner supplies A=hybrid/none, B=hybrid/pair, C=native/none,
D=native/pair, all strict generated math and baseline shims. Source publishes
and observes prefix A and final E; the private intermediate C is never observed.
Pass `--driver`, `--phase fusion`, `--stock-llvm`, `--stock-object`,
`--stock-pair-llvm`, `--stock-pair-object`, `--cpu 2` and a fresh `--output`.
This phase has no preflight-only flag. Do not modify the runner or use the
separate `pair-mkn` producer controls for this question.

Keep the original two cells 2/3/4/2 and 33/35/37/31, 8192/256 calls per
aggregate, two Williams blocks, 64 launches and 320 measured aggregates.
Keep every sample: 1 ms floor, all-arm raw max/min at most 1.20 per cell,
then all eight paired ratios at most 0.95 or at least 1/0.95 for direction.
Retain no-separation and inconclusive results. Verify every retained observation.
Artifact, policy, numerical or trace mismatch invalidates the run, not grounds
for a favorable retry. No pooling with the old fusion, private-output, AVX2
or new old/new pair measurements. This is whole-region latency on one host,
not BLAS parity, isolated SIMD benefit, a default policy or general fusion speed.
