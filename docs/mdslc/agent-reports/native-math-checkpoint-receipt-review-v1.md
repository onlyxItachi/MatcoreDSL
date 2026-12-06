# Independent review of the mathematical-visibility checkpoint

I compared `5f88d7b4880f736e5c7cb9f48ca9d22ae2a3d40a` to the frozen combined
producer `c1f1fcd2d89fe70229d8913d040072a6421eb96b`. Only sixteen documents
and two unregistered files in `compiler/experiments/pair_column_peel_v1/`
differed; compiler, runtime, tests, build, workflow and benchmark sources did
not. The #145–147 normal merge parents and trees match the integration ledger.
The retained c1 logs match its recorded hashes and 28/28 affected and 370/370
full passes, no skips. This review did not query hosted CI or qualify #148.

I rehashed three completed receipts and independently reconstructed both
Williams blocks per cell from their recorded launch commands and stdout, not
their analysis summaries. Across the three runs this covered 192 launches and
960 measured aggregates: six records per process including warmup, correct
cell/CPU/call counts, and fresh matching tokens for the two pair runs. All
six cells' raw spreads, floors and eight ratios per contrast reproduced.

| Experiment / receipt SHA-256 | What the registered gates establish |
| --- | --- |
| [Forced AVX2](../../performance/cpu/mlir-native-forced-avx2-20261206.md) · `40cfecbb688b8c6715851d53df0e50e45aff4ddb7656cefd36694353ea434834` | Small: higher whole-call latency in both pipelines. Large: all arms failed stability. |
| [Old/new fused pair](../../performance/cpu/mlir-native-pair-row-contiguous-20261206.md) · `c32202e3032fc284fdc39da1e061733bed7830ddc6de0bbec398650af71dbb0d` | Both cells failed stability. No direction for MKN versus the previous pair recipe. |
| [Combined producer, fused/unfused](../../performance/cpu/mlir-native-pair-mkn-four-way-20261206.md) · `7fbc2507e1f6b4f55811780d9329ffc6803776383bbe3a722863a3c6165ad4f6` | Small: inconclusive. At 33/35/37/31 the complete fused region used 38.1–40.0% less wall time in hybrid and 39.0–42.0% less in native. Neither pipeline comparison qualified a direction. |

The four-way preregistration `b5a5338` predates both pair receipts. Its actual
c1 driver and fixture match; C and D's complete LLVM, objects and available
math sidecars match their respective scalar and MKN stock artifacts. I also
checked kit, Runtime and private/stock DSO hashes, and C's two checked GEMMs
versus D's one checked pair. No historical samples were used to infer an
isolated loop-order, SIMD, allocation or pipeline advantage.

I rehashed the previously emitted peel control and prototype and checked
the existing object inspection: matching control LLVM/object, exit stores
for the two peeled full reductions, per-term tail stores, sole undefined
`memset`, new wrapper-to-leaf call, and `.text` growth from 2,899 to 3,345
bytes. I authored the diagnostic script; the [separate object review](strict-pair-column-peel-object-review-v1.md)
is the independent mathematical/code-generation review. Follow-up
`6a76090527d31716fc229f2b78b622a399e2c859` correctly calls the new call's
cost unmeasured and restricts replay to the trusted local c1 cache/tool paths.
No build, object execution, replay or benchmark was run in this review;
inspection artifacts confer neither runtime authority nor a speed claim.
