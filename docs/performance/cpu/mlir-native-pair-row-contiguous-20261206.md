# Strict pair row-contiguous schedule: timing remains inconclusive

**No qualified latency improvement or regression.** Both registered workload
cells failed the unchanged stability gate. Preserve every sample, including
large off-CPU delays; do not substitute thread CPU time for the wall endpoint,
pool historical results, or rerun this comparison for a favorable result.

## Controlled change and qualification

The old producer is `8af58bda4695914ec1e55222348a649843750216`; the new one
is frozen `7405e8f9165d513bd451aeb735f3f29b587af46b`, not the later combined
integration head. Both use coherent Clang/LLVM/MLIR 21.1.8, Release, baseline
x86-64, the same strict f32 contract, four-row panel, private E/panel data
facts, Runtime and pair-hole relink kit. Both original reduction orders and
the rounded intermediate remain. The sole mathematical recipe change applies
the existing upstream generalization/interchange to both bufferized matmuls.
No new source eligibility, FP permission, target, provider, automatic selection
or default is implied.

Old producer passed 367/367 local tests without skips. New producer passed
24/24 affected tests without skips, including actual normal/ASan arithmetic,
fault controls, source execution and relocated installation. Its full 368 suite
was not run. Separately, combined `c1f1fcd2d89fe70229d8913d040072a6421eb96b`
passed 28/28 affected and its own full 370/370 without skips; it is not silently
substituted for the frozen timing producer. See the
[integration ledger](../../mdslc/agent-reports/mlir-native-math-integration-20261206.md).

The [reached-object review](../../mdslc/agent-reports/strict-pair-postbuffer-mkn-objects-v1.md)
observes adjacent-column packed arithmetic in both new contractions, but also
per-term accumulator memory updates where the old private-output recipe used
register accumulation. This changes locality, traversal, packing and stores,
not SIMD alone. The small widths 4/2 stay scalar; the larger widths 37/31 use
packed groups covering 32/24 columns and scalar remainders 5/7. These are
object-derived path predictions, not dynamic instruction counts.

## Preregistered experiment

Use `compiler/benchmarks/mlir_native/run.py --phase pair-mkn` and its
[registered protocol](../../../compiler/benchmarks/mlir_native/README.md#both-contractions-row-contiguous-in-the-private-pair-preregistered).
The four arms are hybrid old/new A/B and MLIR-native old/new C/D, all explicitly
strict-fused-pair with baseline shims. The unchanged `pure_pair.mdsl` observes
prefix A and final E, never private C. Two cells M/K/N/P=2/3/4/2 and
33/35/37/31 use 8192/256 calls per aggregate, two Williams blocks, 64 fresh
processes, 320 measured aggregates and 1,351,680 checked measured region calls.
No warmed result or observation was imported from another experiment.

Host: AMD Ryzen AI 9 HX 370, Linux x64 7.0.0-44, glibc 2.43; one thread pinned
to CPU 2. Root observed no competing heavy process before launch at
00:25:43 UTC. The receipt finished at 00:26:23.708. A subsequent 00:26:37
snapshot showed newly started Python work and a compiler; this does not
establish which process caused a particular sample delay. No process belonging
to another project was stopped or modified. There was one run, no retry.

| Cell | Minimum measured aggregate | A / B / C / D raw max/min | Qualification |
| --- | --- | --- | --- |
| 2/3/4/2 | 5.504818 ms | 3.688351 / 2.777182 / 74.998958 / 20.796980 | All four contrasts INCONCLUSIVE |
| 33/35/37/31 | 5.867208 ms | 2.498709 / 3.454858 / 3.037935 / 2.880860 | All four contrasts INCONCLUSIVE |

The 1 ms floor passes; every arm violates the 1.20 stability ceiling. The
largest small-C aggregate is 622.904821 ms wall versus 5.904089 ms thread CPU,
with two involuntary context switches. This directly observes off-CPU delay,
not an optimization result or proof of a specific external cause. All 320
measured aggregates report at least one involuntary context switch. Do not
reinterpret apparently favorable larger-cell ratios as a qualified speedup.

## Retained identities and next evidence

Raw receipt: local `mdslc-work/mlir-native-optimization-v1/timing-pair-mkn-7405e8f/evidence.json`,
SHA-256 `c32202e3032fc284fdc39da1e061733bed7830ddc6de0bbec398650af71dbb0d`.
It records 131 successful commands and 67 frozen files; independent review
recomputed every identity and all 64 token-bound process captures. Source
LLVM/complete objects and all stage sidecars match each producer's own stock
recipe, while the actual loaded owners and reached math were checked. The
[preflight review](../../mdslc/agent-reports/strict-pair-postbuffer-mkn-preflight-v1.md)
records the separate pre-measurement gate, not a latency result.

Old/new driver hashes:
`7c58504e07ae718791f24d8de558f284fa69040b09a96079a88d35e878ecfdc6` /
`f5db3649f2ae122be81fa010184c8b3fedfae5b4728840b42551abdc09068d93`.
Old/new normal object hashes:
`06f9a47fd581341628bc41b9e8c1a1093d96fc0ca5628ccc42171aed5a7e970f` /
`66c9c31a58e7536240ab8abd1f4f1bd775e9d0a3bf47a76841f52de4c4bc2144`.

The separately [preregistered fused/unfused comparison](strict-pair-mkn-four-way-protocol-20261206.md)
on qualified combined c1 is now [complete](mlir-native-pair-mkn-four-way-20261206.md):
its larger cell qualified lower fused latency in both pipelines; the small
cell remained inconclusive. It answers a different question and cannot repair
this old/new run. The independent
[column-peeling inspection](../../mdslc/agent-reports/strict-pair-column-peel-object-review-v1.md)
shows another possible compiler mechanism, but has no execution or performance
authority. No BLAS parity or general target-performance claim follows here.
