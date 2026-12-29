# How traversal changes the value of map fusion | 28 December 2026 UTC

At `9c0c067d8aa66f41b1fbc759af30aba53a5fd5f2` (#179), input-order
traversal reduced paired whole-call latency for a fused squared residual
by **8.72% small and 26.18% large**. The additional fusion itself cleared
the threshold in input order, not in output order. Neither size showed
a win against the external checked C++ implementation.

## Isolating two decisions

Read X and Y (dense B × R × H × D). Subtract, square, sum on axis 1
from positive zero in increasing R, publish, observe and complete.
Strict f32 at each step. Shapes are dynamic. Four separately issued
`--shared-region` DSOs with distinct names from the same source pattern,
MLIR-native generated-strict scalar Release. No retirement or reuse.

| Arm | Policy | Guard only | Arithmetic | Loop axes at sum |
| --- | --- | --- | --- | --- |
| S | fuse-map-sum | 4 | 3 sub; 5 self-multiply and sum | B,H,D,R |
| T | fuse-map-chain | 3,4 | 5 sub, self-multiply and sum | B,H,D,R |
| U | T + --mapped-sum-input-order | 3,4 | as T | B,R,H,D |
| V | S + --mapped-sum-input-order | 4 | as S | B,R,H,D |

Changing loop order puts consecutive independent outputs next to each
other without reordering any one sum. The fused chain avoids the dense
difference. The producer checks still have their original places.

The paired schedules differ at frontier 5 alone in scheduled SCF and
in the linked tensor LLVM arithmetic. Each pair had identical dispatch,
sites, controls, structured and fused graphs. Only five of 52 tracked
stages changed in each pair (scheduled tensor MLIR, tensor and math LLVM,
and the two corresponding manifests). The comparison checked SSA operand
order, not just output numbers: reversing the subtract can be invisible
after squaring. A separate ELF walk matched batch symbols to entries and
checked linked tensor dispatcher bytes including PLT displacements.

C is a separately compiled checked Clang control: same descriptors and
observation, two snapshots, a full private squared temporary, then an
increasing-row sum across contiguous output strips. Two FP scopes.
Different storage, ABI, validation precedence, allocator and fault
contracts. Clang 21.1.8, x86-64, C++20, no contraction or fast math;
C uses -O3 without LTO, issued objects -O2 -fPIC. This is not an equal
code-generation or equal-implementation comparison.

## Results

Warm RAW microseconds per call (arm medians), then paired latency
ratios: median [minimum, maximum]. Below 1 favors numerator. U/T is
primary at each size. V/S, T/S and U/V are secondary. Comparisons
with C are descriptive. No division of arm medians.

| Shape | S | T | U | V | C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 1.770652 | 1.675058 | 1.526559 | 1.678159 | 0.807439 |
| Large | 215.372824 | 198.552180 | 147.197094 | 168.637352 | 146.472914 |

| Ratio | Small | Large |
| --- | --- | --- |
| U/T | 0.912825 [0.898754, 0.921885] lower | 0.738249 [0.708663, 0.749800] lower |
| V/S | 0.946901 [0.937067, 0.967090] inconclusive | 0.784510 [0.756538, 0.814352] lower |
| T/S | 0.942703 [0.939294, 0.955601] inconclusive | 0.921768 [0.892288, 0.965172] inconclusive |
| U/V | 0.911836 [0.888076, 0.920130] lower | 0.870291 [0.840863, 0.889811] lower |
| S/C | 2.198527 [2.177543, 2.241832] higher | 1.482812 [1.430822, 1.525897] higher |
| T/C | 2.079541 [2.054343, 2.121615] higher | 1.363768 [1.315969, 1.415005] higher |
| U/C | 1.888530 [1.872433, 1.955886] higher | 1.007341 [0.986714, 1.015817] inconclusive |
| V/C | 2.071203 [2.058279, 2.125662] higher | 1.151208 [1.141610, 1.202818] higher |

All ten U/T pairs cleared the gate at each size. T/S missed at trial
eight in both cells; V/S missed at eight and ten on small. Large U/C
is inconclusive, **not** evidence of parity. Schedule and fusion should
be evaluated together. These results neither select a default nor
identify a unique machine-level cause.

## Reproduction and limits

Ryzen AI 9 HX 370, Linux 7.0.0-56-generic, CPU 10 performance governor,
single task, exclusive cooperative lock. Operator preflight at low
priority; one normal-priority pinned measurement. Same addresses reused;
no residency assumption. Reset unsigned 32-bit seed to 20261217 per cell,
draw all X then Y by state = 1664525 × state + 1013904223 modulo 2³²;
subtract 8388608 from the high 24 bits, divide by 2²³ for X, 2²⁴ for Y.
FNV-1a-64 over dense little-endian output bytes:

| Shape | Calls per batch | Digest |
| --- | ---: | --- |
| Small 2 × 3 × 4 × 17 | 32768 | 1acb8502078a0d85 |
| Large 2 × 95 × 8 × 67 | 128 | ed2b14424a02c8ce |

Warm STUVC at 1/8 count, then STCUV TUSVC UVTCS VCUST CSVTU
VUCTS CVSUT SCTVU TSUCV UTVSC. Include checks of call status and
counts, destruction and retention of one observation per batch. Check
FP state, inputs, bounds, outputs and retained observation outside the
timed interval, not each call's contents. Controls include altered FP
environment, empty, subnormal, rounding, contraction, overlap and
competing failure cases. Require checked clocks, owners and CPU accounting,
each measured batch ≥1 ms, spread ≤1.20, thread CPU 90–101% of RAW
(+2 µs upper tolerance), and **all ten** ratios ≤0.95 or ≥1.05 for a
directional result. Minimum 18.466 ms, widest spread 1.076944 rounded
up, child CPU 3.641262 s vs outer RAW 3.641901 s. No excluded trials.

Local, ignored `benchmark_reports/alpha-advancement-20261217/chain-guide`
(see PLAN.md for prepare, measure and non-executing replay). Not a
shipped benchmark bundle. Independent review regenerated both checksums,
110 rows and 160 paired ratios were checked, and replay passed without a
second launch. No claim of external clean-room timing reproduction.

```text
PLAN.md      968a2ef145f638a4db1f2b606c953a3eea328e008f078fc7c5804b110837eb82
SDK receipt  44f528f354e4e7ee40fd7968c1dd0b2a8f6f0b321b86ee2bc3744e08f955da04
prepared     dfc4caf43c99fd7a24f8e060b18749740f31703e5d95d32bd78455c9c8824b23
ELF walk     8981cac8d498cde72a9a84c98d8aef3cd7041aca722a18dd4b362a7add685567
raw.json     45263224ef4773ca2845909cff23d2b3d780a3af89080b175e4f5fd7aad24cf9
stdout.csv   2921ef40c3263c58bd6a60acdc349255621d7209f75347ac85a636708597eef0
summary.json 6cc76a567f199c135884681faa01a22de3c807b51fc47f247a92db8b162f43dd
```
