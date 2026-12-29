# Fuse a tensor map chain into one ordered sum | 28 December 2026 UTC

One whole-call study on experimental compiler revision
`27b822478f61861f98fc2d3c2f5fbad3c3c8d904`. This is not a timing of
the later composable implementation or a default-selection rule. On
both shapes the chain cleared the predeclared primary against unfused
calls. It still took over twice the checked Clang time on the small
input. The larger external comparison was inconclusive, **not parity**.

## What changed

Read dense X and Y at their own frontiers. For every (b,h,d), start
at +0 and add the squared difference in increasing r, rounding after
each f32 sub, multiply and add. Publish, observe, complete. No FMA.
Four source-connected generated-strict, MLIR-native scalar shared
regions, differing in policy and entry name. No retirement or reuse.
Each caller, candidate binding and private artifact is checked separately.

- N: separate subtraction, self-multiply and axis sum (sites 3/4/5).
- P: fuse the pair at 4; check 3; retain the sum at 5.
- S: materialize 3; check 4; self-multiply and sum together at 5.
- T: check 3 and 4, compute all three at 5 from X,Y. The x,x shape
  guard at 4 isn't the terminal's arithmetic. Fused body
  `8606974997_pre3` visits b,h,d,r and subscript b,r,h,d.
- C: separate strict Clang TU with X/Y snapshots, one sub/square
  traversal, private squared tensor, then a zeroed reduction across
  contiguous output lanes. Includes two scoped FP transitions, checked
  publication and owning observation. A bounded external **implementation**;
  not identical allocators, diagnostics, fault behavior, ABI or dispatch.

Linux x86-64, Ryzen AI 9 HX 370, CPU 10, performance governor, single
thread. Release 21.1.8. C++20 controls use Clang -O3 -march=x86-64
-fno-fast-math -ffp-contract=off -fno-lto. One fresh launch under the
shared heavy-work lock. No controlled frequency or core exclusivity claim.

## Comparison

NPSTC warmup at one eighth of a batch. Ten five-arm Williams rows
per shape, 32,768/128 calls per arm per row. Same data and buffers
within each size. Raw monotonic elapsed around the disjoint call loop,
including status checks, destruction and retaining the last observation.
Compare final bits, guards, caller FP and handles after clobber outside
timing. Exclude input generation, compiler, startup and reference work.

Whole-call median [min, max] in µs:

Arm | 2×3×4×17 | 2×95×8×67
--- | --- | ---
N | 1.862 [1.852, 1.873] | 343.888 [342.089, 361.922]
P | 1.849 [1.836, 1.855] | 268.721 [267.117, 281.925]
S | 1.781 [1.773, 1.788] | 269.686 [268.900, 276.057]
T | 1.706 [1.700, 1.711] | 196.703 [194.929, 203.598]
C | 0.795 [0.794, 0.799] | 201.085 [198.827, 208.603]

Paired latency ratios, first/second (median [min, max]). Primary T/N
per size; other SDK pairs secondary. All comparisons to C descriptive only.
Require raw max/min ≤1.20, CPU and integrity gates, all ten paired ratios
≤0.95 for lower or ≥1.05 for higher. Ranges are not confidence intervals.

Ratio | Small | Large
--- | --- | ---
T/N | 0.916838 [0.910492, 0.921080] lower | 0.571128 [0.562545, 0.585793] lower
P/N | 0.992997 [0.986674, 1.000322] inconclusive | 0.782432 [0.773920, 0.815052] lower
S/N | 0.956069 [0.947780, 0.964053] inconclusive | 0.784504 [0.748062, 0.798087] lower
T/P | 0.922593 [0.916462, 0.929110] lower | 0.727797 [0.718719, 0.732876] lower
T/S | 0.959287 [0.950941, 0.962431] inconclusive | 0.726416 [0.718517, 0.752004] lower
P/S | 1.037059 [1.032539, 1.043950] inconclusive | 0.997593 [0.980408, 1.034567] inconclusive
N/C | 2.336182 [2.328120, 2.358336] higher | 1.713111 [1.675262, 1.734982] higher
P/C | 2.324410 [2.302974, 2.333420] higher | 1.342510 [1.328529, 1.365425] higher
S/C | 2.237032 [2.228729, 2.249491] higher | 1.342698 [1.297873, 1.360243] higher
T/C | 2.144104 [2.134322, 2.150887] higher | 0.977924 [0.955731, 0.982629] inconclusive

The child took 3.424 s user plus 0.923 s system CPU, 1,746,016 minor
faults, no major faults (whole process including controls). Cannot
assign those counts to particular arms. Fewer private tensors are real,
but the traversals and vectorization differ too. The linked T body uses
scalar subss/mulss/addss, while C includes packed arithmetic. No isolated
causal or machine-wide performance claim.

## Checks and reproduction

The original chain-five dry run rejected an incorrect inspection
expectation (logical axis 1 versus physical loop 3, zero-based).
Preserve that refusal. Before timing, require actual b,h,d,r bounds and
index correspondence and a bound source context. Independent review of
the new gate included five negative controls. New chain-axes preparation
and replay verified all policies, SDK, dependencies, loaded objects,
caller/leaf evidence and 51+52+52+52 stage hashes. 42 companion stages
unchanged. Independent recomputation matched all 200 ratios and both
checksums from a separate integer ties-even oracle (136 and 1,072
components). Controls include subnormals, fold and contraction probes,
overlap, validation failures and FP state. Full output checks per batch,
not every transient result.

Retained in local `alpha-advancement-20261217/chain-axes`. Use
`/usr/bin/python3 -IB run.py replay --revision SHA --prepared DIGEST`
with this study's source revision and prepared digest on the pinned
installation. Follow PLAN for a **new** prospective run elsewhere;
do not retime this capture or transfer it to later branches.

File | SHA-256
--- | ---
PLAN.md | `ce8b93ebd0bcc63d43c8b7fa963e6725fc9276250cc4e9e21d16d8ced04785c1`
audit.py | `ba53645376be11a904112a458d79fa07a00d89ff73983ebaf033c6d8a9469b69`
run.py | `189ae2a1644a93628db8e9a5a777791aeb01bf1a0d4e71320330cbb3d5776d5c`
consumer.cpp | `192aacfeee12887945271cbef910611f6187ee84c95fed1a47f2fca833acdc3d`
checked.cpp | `7324d9baccf65df215ac0f520fd49cbffd1b1047bb7be8920d2ae1387e2ed51f`
direct.cpp | `ce745df5b76df3be0940df7f6b8acc8b82d2aa41768a769556632afa192af0c9`
chainT.mdsl | `9b7543dc070e938c43fbe47585afba7d8c35e6e562e19b1a6caf678cf93bd150`
prepared.json | `1265bc2ec9bd13d1e9305260cdf16d9e39d7082370f88d35e088056194defdc6`
launch.json | `cc5cf73c79d94b3bda5cc668d4e9f9daecb2f851ba0c0a3192fa771b3e8c889c`
raw.json | `026a4473479a3fc19e037c5756ab538916dfd1974b72b967698e424e65dacf2a`
stdout.csv | `6501724d137f0d01f9227a8823962b9deb55c3ffb9ff05740fd1cecffe8b2922`
summary.json | `6a99274ee9729146b2ee1af446014c630399c1ad3e67d7dc608af3029e1fa4b2`
SDK receipt | `d2e14f8165d6e08988e78263e3802225c48c4cd8e3e116c75a5ea7846cc8fa37`
