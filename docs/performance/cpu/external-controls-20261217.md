# Source-connected external controls, 2026-12-17

Linux x86-64, Ryzen AI 9 HX 370, performance governor, CPU 10, sibling
22 not reserved. Clang/LLVM/MLIR 21.1.8, scalar uninstrumented Release
SDK, OpenBLAS off. Local ignored receipts below are relative to
`benchmark_reports/alpha-advancement-20261217/`. The measurements concern
complete successful calls, **not kernel throughput or application startup**.
Each protocol is separate. Negative, unstable and invalid cells stay visible.

## Two GEMMs against ordinary C++: inconclusive

Compiler `7b5a6dca2ba9696c2519a489cece89823ea695b4`. Two ordered GEMMs
with an unobserved intermediate. A/C use checked MNK. B/D use the
checked four-row MKN panel. E/F share optimized Clang MKN math, separate
multiply/add, -O3 -ffp-contract=off, no LTO or fast math. A–D use SDK
production leaves at -O2. Their frozen caller IR goes through Clang
-O2; E/F's caller is compiled at -O0. No host or code-layout equality
assumption.

E validates shapes, spans and access, snapshots inputs, scopes FP per
operation, materializes both private results and preserves the tested
publication/observation and failure prefix. No dynamic dispatch, SDK Result ABI
or general fault equivalence. F assumes valid disjoint inputs, available
allocations and default FP, stores directly to the final destination and
still owns both observations. Compare implementations, not just checks.

M/K/N/P small 2/3/4/2 (16,384 calls per batch), large 33/35/37/31 (256).
Figures are medians of twelve five-batch row means in µs/call plus all-60
max/min wall spread. Descriptive even where all comparisons fail to qualify.

Arm | Realization | Small µs | Spread | Large µs | Spread
---|---|---:|---:|---:|---:
A | Hybrid, none | 1.022 | 1.055 | 29.461 | 1.148
B | Hybrid, strict-fused-pair | 1.025 | 1.314 | 17.632 | 1.215
C | MLIR-native, none | 1.020 | 1.209 | 29.364 | 1.124
D | MLIR-native, strict-fused-pair | 1.009 | 1.060 | 17.706 | 1.107
E | Checked C++ | 0.804 | 1.063 | 18.419 | 1.207
F | Disjoint C++ | 0.184 | 1.145 | 16.212 | 1.111

Each shape used two Williams blocks, fresh processes per arm and row;
clock covers invocation, moving each Result into a reserved vector and
destruction of the moved-from temporary, excluding destruction of retained
payloads. Independent review verified 91 pins, 144 launches, all 720
measured batches, output checksums and 312 within-row ratios. All batches
≥1 ms. Any arm above 1.20 invalidates direction for the whole cell:
B,C small; B,E large. Otherwise a direction would require all twelve
ratios ≤0.95 or all ≥1/0.95. **All 26 contrasts inconclusive**, not equivalence.
No pooling with the December 6 pair trial. Host sibling activity observed.

From `pair-external` (README.md), replay only on that unchanged workstation:

```sh
python3 -B run.py replay --output attempt1 --prepared 78a0ceabad0bdca702b02738c377cdd4290ccc1361a7e40f58ee19bd655ccbd9
```

Summary SHA-256 `b6365e5bda8591bd7b0bd84d9984987ccc20cb5fc8ad9cb4213f1eb12e66a2a1`.

## Standalone normal GEMV and DOT: timing invalid

Same SDK. Untimed checks included checked and direct Clang, source shared
regions and external pthread OpenBLAS 0.3.32, one thread, Cooperlake.
CBLAS was a separate reference, **not** the compiler's provider route
or a guarantee of strict reduction order. All 144 output checksums and
PASS markers matched across four cells. After spawning the one-shot
measurement the local Python lacked `os.pidfd_open`. No wait4, independent
child status, complete lock interval or clock closure. No latency, ratios,
retiming or parity inference. See `gemv-dot/INVALID-TIMING.md`, launch,
stdout and `host-profiles/mv-measure1/`; preflight SHA-256
`c782266a37a762dba1d787767f1b979a70511738e9ae33517db48b7559535d63`.
Subsequent independent protocols requiring pidfds check the system
interpreter before launch.

## Residual RMS normalization and affine map

Same compiler as the pair trial. A separate ordinary C++ consumer links
four MLIR-native `generated-strict` producers; H means **no optimization**,
not hybrid. D uses ordinary checked C++ with the same tested read, alias,
shape, effect and FP obligations. It puts the math in one FP scope, uses
row loops and overwrites a private input snapshot. It is not a complete
SDK or allocation-failure emulator. N assumes valid disjoint buffers and
is **descriptive only**. External TUs use -O3, no fast math, FP contraction
or LTO, with rounding-math. Compare real calls, not identical machine flags.

Warm disjoint successful calls, including status, two publications, owning
observations and destruction except the last retained handles. Time per
call in µs, median [min, max] over 12 balanced blocks per size. Shapes
`2×3×4×17` (4,096 calls/batch) and `2×96×8×64` (16). No retiming.

| Arm | Small | Large |
| --- | ---: | ---: |
| H none | 6.106 [5.998, 6.180] | 1066.762 [992.612, 1280.889] |
| R reuse-last-use | 5.748 [5.654, 6.254] | 718.177 [674.083, 870.891] |
| P project-broadcast | 5.672 [5.616, 5.751] | 781.023 [739.357, 922.080] |
| C project-then-reuse | 5.549 [5.437, 5.771] | 693.508 [657.332, 784.432] |
| D checked Clang | 1.322 [1.303, 1.342] | 463.417 [455.738, 534.559] |
| N direct Clang | 1.129 [1.109, 1.140] | 315.492 [310.047, 326.033] |

All 144 batches passed clocks, ordered output, checksums, CPU and
receipt checks. Ratios are paired by block, not ratios of table entries.
Require max/min ≤1.20 on both arms and **all** 12 ratios ≤0.95 or ≥1.05.
Ranges are not confidence intervals.

- Small: C/H 0.912 [0.880, 0.945], P/H 0.929 [0.926, 0.941] lower.
  C/D 4.189 [4.100, 4.364] and H/D 4.619 [4.529, 4.670] **higher**.
  C/R, C/P and R/H inconclusive.
- Large: C/D 1.480 [1.261, 1.699] **higher**. H, R and P each exceed
  the spread gate. All six other comparisons inconclusive.
- A separate untimed allocation probe found H/R/P/C counts of 55/37/46/37;
  large peak requested bytes 4,745,136/3,159,520/3,565,248/3,159,520.
  Each large Result retained 786,656 bytes (small 3,488). Not RSS or a
  timing attribution. Reducing
  materialization is useful here but insufficient to match D.

See `external-contract/{precommit.txt,envelope.md,build.sh}`, `run1/`
and `storage-probe/untimed-MIX-khnksgwk/` (result SHA-256
`d09eb9980945ee2c97263c2942b1aa3172a7852d4cb5773182c9d54aa6af2b65`).
Replay in the original environment from `external-contract`:

```sh
python3 -IB analyze.py "$PWD/run1/raw.json" f2b3be2c99bb1b4e1823fe9af0800f121e0590c24d9348d604b7ec5e3dc2cdd9 a0e53f5756fed4eeb3b32b6f27d3ebe2538c3eee9e22861ce0bf97c308607e6d
```
