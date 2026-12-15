# Last-use private destinations: end-to-end MSE, 12 December 2026

The [first comparison](region-sdk-mse-20261212.md) implicated private
materialization, not lack of SIMD alone. Test that hypothesis on source
`a8bd4a5cd0057a6799573e0b5603bb646b671d9b`. Two separately issued same-SDK
regions, not two loops called by a mock. A=fresh, B=reuse. On both, include
the call, two private snapshots, both checked arithmetic sites, publication,
status and Result destruction. No caller allocation, I/O or ATen dispatch.
Same disjoint buffers, no per-process allocator overrides, no concurrent build.
Linux Ryzen AI 9 HX 370, CPU 10, performance governor, scalar Release install,
Clang/MLIR 21.1.8. See [fixed harness](../../../compiler/examples/aten_mse/bench.cpp).

| Case | Calls/batch | A median ns/call | B median ns/call | Median paired B/A | A, B max/min | Verdict |
|---|---:|---:|---:|---:|---:|---|
| 1×1×16×16 | 131072 | 1065.51 | 972.82 | 0.91179 | 1.129, 1.074 | B lower here |
| 2×8×64×64 | 512 | 213953.94 | 103903.94 | 0.48736 | 1.380, 1.478 | **inconclusive** |

All eight small ratios 0.889–0.935. Predeclared: every batch >=1 ms,
both max/min <=1.20 and every B/A <=0.95 (or >=1.05 for A). The larger
case failed stability on **both** arms. No retries/filtering. A separate
native direct restrict loop vs fresh run: small 27.19 vs 1068.00 ns,
large 6567.07 vs 190290.34 ns (large inconclusive, native max/min 1.493).
The native loop omits general snapshots/checks. No general speedup, default
policy, provider comparison or ATen claim follows. Raw streams retained in
ignored benchmark_reports/reuse-{paired,vsnative}-20261212.

## Reproduce

In compiler/examples/aten_mse, issue producer.mdsl as libfresh.so with the
[SDK recipe](../../mdslc/REGION_SHARED_SDK_V1.md). In a second directory,
change only the entry name pipeline to recycled in producer.h and
producer.mdsl. Issue with --region recycled --optimization reuse-last-use
as libreused.so in the same output directory. Use the same relocated SDK
for both. Symbolic internal calls, both distinct external entries verified.
At f3 the checked subtraction takes x; at f4 the square reads and replaces
the old element once. Two consumeTensor calls; no user storage consumed.

```sh
clang++-21 -std=c++20 -O3 -fno-fast-math -ffp-contract=off -fno-lto \
  -I"$sdk/include" -DMDSLC_BENCH_REUSE bench.cpp \
  -L"$dir" -Wl,-rpath,"$dir" -lfresh -lreused -o "$dir/paired"
taskset -c 10 "$dir/paired"
```

Remove the define and -lreused for the native-vs-fresh binary. Bit-check
inputs and output against a separately rounded oracle after every batch.
SHA-256 local identities:

- mdslc-region 3e1b940a912928d2feecde66eafd49cec695ef77f99a99c7570e1df6e36a201d
- libfresh.so de42e61a78c3f3bedb72b566edf2d363221167b152ac703506ded1f723fd90b0
- libreused.so 265657012512e6ba082a8c9742d105ed931d13772dc3df6d5927bbb21b54e7a7
- paired ed1cd36606b5a4270ba21281503c1afeab918598f89a74af6ea9d87cb3377270
- vsnative 258ea2dbc0be785185d1409511cf28e24673b2984de142015f1a2756e3889737
