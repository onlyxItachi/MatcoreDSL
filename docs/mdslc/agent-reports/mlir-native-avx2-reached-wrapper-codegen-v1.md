# Forced strict AVX2: what the two benchmark shapes can exercise

Static review of the Linux x64 Release artifacts from producer `b1c27cb41270ce0afa6fe8797c2349ed14f8de12`. The 256-bit loop in the linked AVX2 wrapper starts at **32 output columns**. Neither GEMM in the small cell reaches it; only the first GEMM in the large cell can. This follows from disassembly and the registered shapes, not dynamic instrumentation or timing.

| Artifact (relative to `build-avx2-v1`) | SHA-256 |
| --- | --- |
| `bin/mdslc-region` | `a57323a8d13349993e08c8b260af40ef6cb5385e1900cf2b295c1f9365ad9158` |
| `lib/regions/strict-normal.ll` | `171063e15ecf94bffdb881f9c7fb93db412731244cf07c74610abfe969ffc540` |
| `lib/regions/strict-normal.o` | `07a18b41182f864d2ddbf9332f7c476d02406290c7df4e14dec3cd4286eb95a4` |
| `lib/regions/strict-avx2-normal.ll` | `60ec6ced2fb15dc1e6ecb5caccfd61bcab0c61aee9991d6c970000b83a4878f8` |
| `lib/regions/strict-avx2-normal.o` | `4a5f5db48e844015ddbd4f672a463bd3956aaee97edaceddd7e76775dd7c007d` |
| `lib/libmatcore_closed_candidates_isolated_v1.so` | `5981669fae90860f14501380477f68fefaa6043199bc4038c132a2a2aeae723b` |

The two leaf manifests have identical semantic, structured and pre-schedule bufferized hashes. Both LLVM definitions take the same expanded descriptors, mark only the output aligned data formal `%15` as `noalias`, fill with f32 +0, and use separate unflagged `fmul` and `fadd`. The generated build commands differ: scalar MNK uses `-O2`; row-contiguous MKN uses `-O3 -ffp-contract=off` with LLVM function attributes preferring width 256 and enabling AVX/AVX2 but disabling FMA, F16C and AVX-512F.

In the stock candidate DSO, `SessionAbiV2::gemm` directly calls the local C-interface wrappers for both candidate cases. Addresses below are linked ELF addresses for **this DSO** (`objdump -d --no-show-raw-insn`), not runtime PCs. The wrappers contain the arithmetic; they do not just call the flattened leaf symbols.

- **Scalar:** call `0x81d9` → `_mlir_ciface___matcore_strict_gemm_f32_v1` at `0x35a0`. After the zero fill, the nonempty-K path loads one output accumulator at `0x3727`. The loop at `0x3750` unrolls K by four, using strided B accesses and a dependent scalar `mulss`/`addss` recurrence in increasing K. The leftover K iterations start at `0x37c0`. One scalar output store at `0x3710` follows the completed reduction.
- **AVX2:** call `0x81fb` → `_mlir_ciface___matcore_strict_gemm_f32_avx2_v1` at `0x6370`. At fixed row and K, the wrapper loads one A scalar and sweeps contiguous B and output columns. Width ≥32 takes the YMM broadcast/main loop at `0x6620`/`0x6630` (four 8-lane multiplies, adds and stores per 32 columns); remaining groups of four use XMM at `0x6697`/`0x66a0`; the final 0–3 columns use `vmulss`/`vaddss` at `0x66d0`. Each K step reads and writes its output row before advancing K. Independent columns occupy lanes: no horizontal reduction or FMA.

| Registered M/K/N/P | First GEMM output width | Second GEMM output width |
| --- | --- | --- |
| 2/3/4/2 | 4: one XMM group | 2: scalar only |
| 33/35/37/31 | 37: 32 YMM columns + 4 XMM + 1 scalar | 31: 28 XMM columns + 3 scalar |

These are static path predictions for nonempty contiguous inputs. The [four-arm protocol](../../../compiler/benchmarks/mlir_native/README.md) compares whole source calls, including publications and observations. B/A and D/C change the forced recipe: traversal, accumulator storage, locality, unrolling, optimization level and ISA change together. They cannot isolate a SIMD effect. C/A and D/B compare pipelines at fixed recipe. The benchmark preflight must still verify each freshly issued native LLVM/object, private DSO and reachable wrapper against the selected stock recipe, and record its separate physical selection probe. This report did not build or execute a candidate, run that preflight, or measure latency.
