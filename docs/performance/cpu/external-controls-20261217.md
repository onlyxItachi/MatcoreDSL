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
production leaves at -O2. No host or code-layout equality assumption.

E validates shapes, spans and access, snapshots inputs, scopes FP per
operation, materializes both private results and preserves the tested
publication/observation and failure prefix. No dynamic dispatch, SDK ABI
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
B,C small; B,E large. **All 26 contrasts inconclusive**, not equivalence.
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
