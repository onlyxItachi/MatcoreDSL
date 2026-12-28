# Map then axis sum: change traversal, not mathematics (2026-12-28)

Local research revision `f706c67c2188b3ab41a571f853160daed36bed5e`.
One scalar Release production SDK (Clang/LLVM/MLIR 21.1.8, Linux x86-64,
relocated receipt SHA-256 `6f8503d544cf624eb1b51d61f26741c6ec010389339636b53b6e71c8e5dacfa1`).
This predates the broader scheduling modifier; neither timings nor this
prototype option qualify another compiler or establish a default.

H: `--optimization fuse-map-sum`. P: `--optimization fuse-map-sum-input-order`.
Generated strict shared regions, mlir-native, baseline shims. Both remove
the map temporary. The same MLIR computation and bufferized body reach
different schedules: change residual loops [0,2,3,1] to [0,1,2,3], stack
[1,2,0] to [0,1,2]. Each output still sees its own +0 seed and ascending
reduction, with separately rounded map and add. This trades output locality
for contiguous spans of inputs and independent outputs. No reassociation.

## Whole successful call, warm disjoint inputs

X−Y axis 1 for 2×3×4×17 (32,768 calls/batch) and 2×95×8×67 (128);
secondary X×Y axis 0 for 1021×7×13 (128). Changing rank, operation, shape
and axis together is not a controlled comparison between cells. Single
process, CPU 10, shared machine, 6 warm and 72 measured batches, six HP and
six PH per cell. Raw clock µs/call min / median / max / max:min; paired
ratios min / median / max (not ratios of medians). Predeclared: both
max:min ≤1.20 and **every** pair ≤0.95 for lower or ≥1.05 for higher,
else inconclusive. No exclusions.

Cell | H | P | Paired P/H | Decision
---|---|---|---|---
residual-small | 1.331323 / 1.341679 / 1.371546 / 1.030213 | 1.199074 / 1.207633 / 1.252129 / 1.044247 | 0.876493 / 0.901298 / 0.933860 | lower
residual-large | 195.292687 / 199.547180 / 217.603336 / 1.114242 | 145.439203 / 148.425066 / 152.674289 / 1.049746 | 0.687595 / 0.740231 / 0.769580 | lower
stack | 225.422398 / 227.374359 / 233.869750 / 1.037473 | 146.213500 / 149.274164 / 156.609297 / 1.071100 | 0.644524 / 0.653396 / 0.687557 | lower

Includes snapshots, allocations, checks, execution, publication, observation,
status/frontier checks and result destruction, retains the last observation.
Final output and retained observation checked bitwise **per batch**, not
every store. Not kernel-only, application, provider or compilation timing.
The 50-call untimed sweeps exercised shifted aliasing, early competing
errors, late output rejection, empty and rounding cases, retained lifetime
and FP-environment restoration. Independent readback recomputed 3 f32
oracles, 78 rows and 36 pairs. No allocation-failure coverage implied.

The timing child accumulated 993,355 minor faults and 20 involuntary
switches. Boost, temperature, allocator history, unrelated host work and
code placement are not isolated; no causal or target-wide speed claim.
See [allocator study](materialization-trim-timing-20261228.md).

## Separate execution check, not instrumented timing

After measurement, GDB check-mode only on the same app and four DSOs
(file hashes checked before/after; live executable and mapped path/inode
checks, not memory attestation). The input-order code retains scalar tails. For both residual sizes H hit subss/addss
at DSO offsets 0x12496/0x1249c and P hit subps/addps at 0x12621/0x12632.
Stack H hit mulss/addss at 0x121c6/0x121cc, P mulps/addps at 0x122c1/0x122d2.
Six entry samples, 12 arithmetic single-steps, eight distinct sites inside
`__matcore_strict_tensor_v2`; 50-call check completed. This demonstrates
executed packed arithmetic for these controls, not lane occupancy, dynamic
mix, an entirely vectorized loop, or attribution of the timing difference.

## Evidence

Operator-local `benchmark_reports/alpha-advancement-20261217/axis-study/`,
not distributed. With original files, environment, pinned dependencies and
build intact, follow PLAN.md; replay checks saved evidence without timing:
`/usr/bin/python3 -IB run.py replay --revision f706c67c2188b3ab41a571f853160daed36bed5e --prepared bfb637cddc13fabb5dd4fef3fac070a2254cf9c95c04bbbf7ff14af9814f3fcd`.
Use the workstation lock and a fresh output area for a different study.
The sibling probe is detached evidence; its runner checkout does not
identify the measured compiler.

File | SHA-256
---|---
PLAN.md | `2ffa1da42e6a4d975af085f0853369fb2fe041e4be93c4c823162fb27030038f`
run.py | `b5fb2b9e24426362fba751c860ada1c9f657b5ffd14fd837e2f2432b6cbba9c9`
caller.cpp | `a717cc53ae196ee7676034ce9067f286577522c209a6471f77694ed70c3c0b09`
stack.mdsl | `cd4d4e42a9e74507330bac8a1d7a2bf9b4c67156f9117a99338fbe93a84965f3`
prepared.json | `bfb637cddc13fabb5dd4fef3fac070a2254cf9c95c04bbbf7ff14af9814f3fcd`
child.stdout | `7465b9476d6ade77120989200bb8d6254b6e89ddc10fbcb0d52b25456d90ee59`
launch.json | `c854a46cd5b5672d7830ca739181fc16f9cbd28167d2dd37bcc35acb1f4deed4`
raw.json | `66d002605392d717e342fa329cace4d35eb9fa18ecff65ddf9ef85966a400b28`
summary.json | `a6bd50fa9d9c4aa2931067df9622965df0862cb0cadc97d3aaaf9979893f8fe8`
../axis-opcode-trace/follow.py | `8e0f4c74bc5cd251a44f88a8e1075582dbebd9eaec12bc50a703b87a3f111b83`
../axis-opcode-trace/check-v1.json | `ed34c3ee314045d98879a8f75dbb18dc5250023a518b1662c7ad263fa2c9e9ad`
