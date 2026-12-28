# When fewer intermediates cost more: packed Attention Residuals

**Do not promote the combined policy.** With last-use retirement enabled,
adding two mapped reductions to projected/reused execution increased large
whole-call latency in every pair. Without retirement the same comparison
missed the prespecified lower gate. This is not a filter-bank result.

## Controlled experiment (27 December 2026 UTC)

Experimental source `f9fa7af23ac68787e8b902ed6d25d37bfaa5c304`, based on
`ec685cf1e460e440d129e8c45847af6ec5df53e8`. This research branch does **not**
describe the default compiler. One installed, relocated Release SDK, scalar
CPU, no sanitizers, OpenBLAS or GPU, BUILD_TESTING off. Clang, LLVM and
MLIR 21.1.8. [Packed program](../../../compiler/examples/experimental/attention_residuals.mdsl)
through complete; change only the entry names. Ryzen AI 9 HX 370, Linux
x86-64, thread pinned to logical CPU 10. Serialized workstation lock,
not exclusive physical hardware.

- H/P: `--optimization project-then-reuse`, without/with `--retire-temporaries`.
- R/C: experimental `--optimization project-broadcast+fuse-map-sum+reuse-last-use`,
  without/with retirement. All four use MLIR-native generated-strict.
- Projection at 9/15/19 and consumption at 6/7/12 agree. The trio keeps
  the checked frontiers at 4/22 but folds their arithmetic into 5/23.
  4→5 removes the square buffer. 22→23 displaces an existing take at 22:
  no second fresh allocation saved there. P/C retire 16/15 handles.
  Separate source, dispatch, binding, stage and loader checks; issued
  bodies, not an imported or hand-written replacement.

Warm, disjoint inputs. Includes checks, snapshots, allocation, arithmetic,
publication, observation, status and destruction. Excludes input setup,
oracle, printing and caller allocation. Oracle rounds each double operation
to f32, shares host expf. Status checked per call, inputs and output bits
per aggregate. Untimed checks cover effect counters, snapshot lifetime
and failure prefixes at 3 and 24. Not an allocation-fault or general
transcendental qualification.

Small first (2048 calls per batch), large second (64); HRPC warmup at
one eighth, then HRCP PCRH RPHC CHPR PCRH HRCP CHPR RPHC. One launch.
Eight measured pairs per contrast; every measured batch ≥1 ms, within-arm
max/min ≤1.20. Every ratio must be ≤0.95 for lower or ≥1.05 for higher;
integer tests before rounding. C/P primary, R/H secondary. µs/call medians
(wall max/min); paired ratios are **not** ratios of arm medians.

S×B×T×D | H | R | P | C
---|---:|---:|---:|---:|
4×1×8×32 | 9.571 (1.140) | 9.654 (1.008) | 9.955 (1.010) | 9.598 (1.040)
8×2×32×64 | 167.831 (1.072) | 154.871 (1.062) | 117.565 (1.022) | 140.049 (1.055)

S×B×T×D | Contrast | Median ratio [min, max] | Decision
---|---|---|---
4×1×8×32 | C/P | 0.963143 [0.958908, 0.994816] | inconclusive
4×1×8×32 | R/H | 1.007750 [0.890943, 1.016334] | inconclusive
8×2×32×64 | C/P | 1.195179 [1.175860, 1.239330] | higher
8×2×32×64 | R/H | 0.918652 [0.878512, 0.954678] | inconclusive

Large R/H pair 5 was 0.954678; it stays in. Outer child counters include
191,052 minor faults, 0 major faults across the process, **not**
attributed per arm. The axis-0 reduction has a 16 KiB source step in the
large shape. Fusing the product can expose two such streams instead of
one. Test this by holding retirement on, isolating the first fold and
then changing the traversal of the second while preserving each sum's
order. Nothing here establishes a cache mechanism.

## Replay boundary

Ignored local archive `benchmark_reports/alpha-advancement-20261217/trio-study/`.
All 72 aggregates retained; independent review of checksum/order, decisions
and 206 bound stages; replay succeeded on the recorded host. No timing retries.
The code, SDK and machine-local receipts are required, not reconstructed by
this report. In that archive use `/usr/bin/python3 -IB run.py replay` with
`--revision` above and `--prepared` below under the operator lock. SHA-256:

```text
6833ce359b02159a2a376e86b5d419e43a17baf12c8e605d8bd49ec4f86666a5  trio-sdk-receipt.json
9ea4407d7cacf96305c8c5fa488f34652694ff4d68606ec4c20c86a026a5c49a  PLAN.md
518093846d39a59fde522c77019c617677ebb996d1c3e7d16b99101715870657  run.py
cdf45849da4e9c387a9f92c878b942b3cd082a3f8a176a1c5bd080a8c9eaf518  host.cpp
886b3b83475733d889229e1e9df5ef13d17e5133e06225723979a2438db1307a  prepared.json
54132bf15f4eea4b88563310c588e2b213b6e2a57e3770a49f23a750c9de93ca  launch.json
aabe680b78a760bb50b39b8c45ae592f9157f4db0b3f28c0d7fe746dd7daa9ee  raw.json
ab665d9143335b2d2a26f1b033569328eac2efc7f141d0ecbee20251576701ad  summary.json
```
