# Strict right contractions: carry versus slicing

**Local CPU development data, 2026-12-29 UTC.** Keeping the running
sum in SSA lowered the time of this four-step recurrence in both tested
cells in the first trial. Cutting the spare buffer to one row did **not**
establish a further time win. In the stable large comparison, even the
carried whole-state loop took about twice the time of a checked Clang
implementation. No default, parity, release or general speed claim.

## What is compared

See [programs and reproduction](../../../compiler/benchmarks/transition/README.md).
For each successive right multiplication of X[H,K] by A[K,K], every dot
uses +0, increasing k and separate FP32 multiply then add. One dynamic
`iterate(4,…)` (R), its ordered carry (K) and the row-local carry (S)
publish and observe only the final result. M and F spell out four
contractions, default and carried respectively. C is a separately compiled
Clang control with one spare row, checked reads, FP environment,
publication, owning observation and status; D is the direct math it uses
with preallocated disjoint caller buffers. Clang 21.1.8 `-O3 -march=x86-64
-fno-fast-math -ffp-contract=off -fno-lto`. Ordinary C++ and MDSL are
not interchangeable under failure. Different state allocation policies
and checked boundaries make C/D comparisons descriptive only.

Two **separate** experiments, each using one frozen host and four issued
shared libraries. Ryzen AI 9 HX 370, Linux x86-64, performance governor,
CPU 10, SMT sibling 22 not reserved, shared workstation lock. Release
Clang/LLVM/MLIR 21.1.8 scalar CPU SDK, generated-strict, baseline shims,
no OpenBLAS. No builds or linking in the measurement phase.

Warm latency per successful call. Clocked batches include repeated
entry calls. Checked arms include per-call checks and retain the last
observation across the boundary; D has neither. Setup, compilation, independent oracle,
guard words, final bitwise/ownership and image checks are outside.
5 × 9 uses 8,192 calls per arm and 127 × 33 uses 32 per **measured round**. Output digests
`d24d0933beb747d2` and `d0e35f25afe76177`, respectively. Independent
integer FP32 replay found that fused rounding changes 3/45 and 2,231/4,191
elements, reversing k changes 21/45 and 3,414/4,191. These inputs can
distinguish those alternatives; disassembly and FP checks are separate.

Each experiment: one predeclared launch, 1/8-size warmup, balanced six-arm
order then reverse row order, 12 measured rounds. All 156 raw batches
per experiment retained and independently checked. Before seeing times:
each arm must have minimum batch ≥1 ms, max/min ≤1.20, matching CPU
and elapsed clocks, thread time within [90%, 101% + 2 µs] of wall,
and clean guards (including no swap-out or OOM). Both arms must pass.
Each ratio below is the **median within-round raw time ratio [min, max]**;
lower requires all 12 ≤0.95, higher requires all ≥1.05. Do not compare
medians across processes or divide the displayed ns/call to recover ratios.

## Fold trial — keep each strict sum in SSA

Median ns/call (\* fails stability).

| H × K | R | K | M | F | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small-5x9 | 1278.4 | 1135.5 | 2310.7 | 2150.2 | 1146.2 | 796.9 |
| large-127x33 | 237537.7 | 180355.3 | 237123.8 | 183145.8* | 91524.2 | 95774.3 |

| Paired time | 5 × 9 | 127 × 33 |
| --- | --- | --- |
| K/R | 0.8822 [0.8036, 0.9463] lower | 0.7607 [0.7015, 0.8854] lower |
| F/M | 0.9475 [0.9150, 0.9952] inconclusive | 0.7730 [0.7109, 0.9239] inconclusive |
| R/M | 0.5533 [0.5322, 0.6050] lower | 1.0033 [0.9232, 1.0897] inconclusive |
| K/F | 0.5201 [0.4828, 0.5633] lower | 0.9894 [0.8290, 1.1093] inconclusive |
| R/C | 1.1035 [1.0366, 1.1740] inconclusive | 2.6100 [2.2920, 2.8025] higher |
| K/C | 0.9618 [0.8968, 1.0310] inconclusive | 1.9655 [1.7232, 2.3324] higher |
| M/C | 1.9619 [1.8217, 2.0702] higher | 2.5797 [2.2849, 2.8405] higher |
| F/C | 1.8582 [1.7339, 1.9632] higher | 2.0177 [1.7436, 2.3776] inconclusive |
| C/D | 1.4431 [1.3860, 1.5375] higher | 0.9619 [0.8924, 1.1032] inconclusive |
| K/D | 1.4142 [1.3385, 1.5068] higher | 1.8806 [1.8383, 2.2239] higher |
| F/D | 2.6826 [2.6498, 2.8006] higher | 1.9212 [1.8234, 2.2508] inconclusive |

The recurrence carry wins both cells here; the same change on the
four explicit sites does not qualify. F/M in the small case includes
a 0.9952 round; in the large case F spread is 6,962,627 / 5,801,166 =
1.200212, just **outside** the 1.20 gate. The large K/C median ratio
1.9655 is an unfavorable, meaningful gap on this workload. Even when
the fold stays in SSA, the path is not competitive with that Clang
control on this input. C and D share a function; a small C/D gap is
not evidence that checks are free.

## Slice trial — same math, less spare state

Median ns/call (\* fails stability).

| H × K | R | K | S | F | C | D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small-5x9 | 1261.6 | 1098.4 | 1159.5 | 2138.3 | 1192.0 | 797.7 |
| large-127x33 | 236550.1* | 181331.4* | 183301.9* | 182616.4* | 90962.1* | 95447.4* |

| Paired time | 5 × 9 | 127 × 33 |
| --- | --- | --- |
| S/K | 1.0569 [1.0432, 1.0752] inconclusive | 1.0100 [0.9545, 1.0668] inconclusive |
| S/R | 0.9201 [0.8923, 0.9422] lower | 0.7807 [0.7470, 1.0869] inconclusive |
| K/R | 0.8723 [0.8422, 0.8924] lower | 0.7717 [0.7420, 1.0772] inconclusive |
| K/F | 0.5130 [0.4984, 0.5239] lower | 0.9910 [0.9404, 1.0493] inconclusive |
| S/F | 0.5403 [0.5259, 0.5503] lower | 1.0025 [0.9926, 1.0166] inconclusive |
| R/C | 1.0701 [1.0385, 1.1271] inconclusive | 2.6363 [2.5648, 2.9809] inconclusive |
| K/C | 0.9314 [0.9049, 0.9639] inconclusive | 1.9978 [1.9793, 2.9662] inconclusive |
| S/C | 0.9852 [0.9441, 1.0183] inconclusive | 2.0306 [1.9926, 2.9928] inconclusive |
| F/C | 1.8017 [1.7452, 1.9002] higher | 2.0080 [1.9930, 3.0032] inconclusive |
| C/D | 1.4930 [1.4117, 1.5151] higher | 0.9546 [0.9329, 1.0014] inconclusive |
| S/D | 1.4486 [1.4108, 1.4771] higher | 1.9270 [1.8925, 2.9767] inconclusive |
| F/D | 2.6863 [2.6234, 2.6961] higher | 1.9177 [1.8703, 2.9815] inconclusive |

For more than one trip the extra payload falls from H×K floats to K:
180 → 36 B and 16,764 → 132 B, respectively. This is requested payload
derived from the checked recipe, not process RSS. S/R is lower in the
small case, but includes a change to carry. **S/K** isolates the
increment, and all small rounds took longer on S; rounds 1, 3 and 12
miss the minimum 5% regression threshold. There is no qualified win or
regression there. Every large arm fails the spread check (1.23–1.92).
Maxima concentrate in the last two rounds with thread time close to
elapsed. One system-wide page swapped **in** during this study; no
swap-out or OOM in either. This does not demonstrate a cause.

## What the machine code supports

The generated external entries reach the checked Session adapters and
the private dispatcher. Compare its linked bytes with the corresponding
`math.o` (resolve five x86-64 PLT32 calls to memset for R/M, none for
K/F/S). Leaf sizes in bytes: R 960, K 686, M 660, F 461, S 830.
The carried kernels use one static scalar result-store site versus
three in R/M; these are static code counts, not dynamic traffic.
The direct Clang function (596 B) has packed `mulps/addps` pairs and
scalar cleanup. In contrast, the arithmetic found in the issued leaves
was scalar. This suggests testing an interchange that exposes adjacent
independent output columns, not reassociating K, guessing a target tile,
or attributing the entire gap to SIMD.

## Local identities

Under `benchmark_reports/alpha-advancement-20261217/` (ignored), retain
the complete preflight trees, frozen/check and measure logs, plans and
pinned images. Use each matching replay revision; hashes identify these
local receipts, not portable release artifacts. The run windows were
04:16:07–09 and 04:32:04–06 UTC. In the first trial an earlier dry
guard refused after a launcher revision; there was no measured batch,
and all original 255 preflight pins plus mapped images were verified
before the 259-pin launch (262 final). In the second, 256 grew to 260
before launch and 263 including
launcher, checked outputs and replay inputs.

### transition-fold

- Compiler: `6da895bbde32934e960222080d14ebc94b9e82d3`
- Preflight sources and harness `70f05b57f5e475023eab01dc34d110654f1fed7b`
- Planned replay `a11221b05d42240176d6bdf995e28e24c1cc39cf`;
  actual launch and replay `22e5fdd88b798f79176ab0f2383963e7b94f3e15` also
  reject reuse of the preflight token. No timing or threshold changes.
- SDK receipt: `6c156eaa460b93886e2ec187a276cd6b84a78bf2fdfdafa92d6f49ba524b42a5`
- PLAN.md: `a56418e19682c8298d58c7d4422f716b5bd9fcc4cc428222a7ad0f29a04f5f8b`
- launch.json: `19a2276db71577f811cad08ce380cda6b2e3453b8b484067a4f8b88b6bfc2ed1`
- frozen/report.json: `b6600275db671effe43f0b79e79b559c8c4390d53aefac6b91d8f71b90238dcc`
- frozen/measure.txt: `ec0a2c4796494b0f5c7a380cdaefbd7145ab2e1d850fc2852f5d9c6c5925b1a9`
- paired.json: `937f85e234ee8efcbe08056d40f91ed087f2849ca657d096104317e6099e7efb`

### transition-slice

- Compiler: `2ef3cc633e8f70cc87ba9e8bc14af491e43328a8`
- Preflight sources and harness `dd1739c8070dfb7ecb2e82d2919e85e388a720b0`
- Replay `dd1739c8070dfb7ecb2e82d2919e85e388a720b0`
- SDK receipt: `3b9d6d6fe0557bd1f9b88362fdfcc8907a4558bc96a3ac505e79478c09220e7e`
- PLAN.md: `e0055fe2c10a6c38273e6a168c0484e440a28c12a81b8fd374fad04592031be2`
- launch.json: `37fcede943f5e43e9242a779f13990e0781280993ec0b8a73fcf6d1b89961123`
- frozen/report.json: `e2d9bafa4122789c0e7a4845452a89868b1a110d4866f230cbb4ab093dd93b9d`
- frozen/measure.txt: `c7c510a4d29b389a5b0253ad884941539dfe9437799ce205c3b6607dd11a17e1`
- paired.json: `405bcd23716d078552026c39491e05e254e08e6eb3ebd3de29492ea99393bf1e`

The second SDK receipt has a stale descriptive `install_log` label:
read `driver.typed_math_iterate_slice_installed_relocated` (41.73 s),
not the general iteration suite, which ran separately. The driver,
SDK bytes and build identity are unchanged. Original retained;
local correction `sl-dev-sdk-label-correction.json` SHA-256
`5277bf0a9541659337e7a3059e2ea269cbc52479edac34dd9c4e5166b21c964f`.
