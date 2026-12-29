# Checked right contractions in an installed SDK

Three separate single-thread CPU experiments. All apply `X ← X A` four
times for X[H,K] and fixed A[K,K]. Each output element starts at +0 and
accumulates separately rounded FP32 products in increasing K order.
Strict operations are compared at the bit level. No provider dispatch,
accelerator or fast math is under test. No default change is proposed.

| Arm | Program | Scope of comparison |
| --- | --- | --- |
| R | Dynamic-count `iterate`, default | Whole-state baseline |
| K | Same with `carry-reductions` | Replace inner accumulation traffic with one ordered SSA fold |
| T | R with `stream-columns` | Advance independent columns inside each reduction step |
| M | Four explicit contracts, default | Fixed count, four checked steps |
| F | Same with `carry-reductions` | Ordered SSA fold at each explicit site |
| S | Dynamic-count `iterate`, `slice-iterate` | Per-row time traversal, one spare row, same SSA fold |
| C | Ordinary checked Clang C++ | Snapshots, count, shape, status, FP controls, publication and owning observation |
| D | Optimized direct Clang C++ | Valid disjoint caller storage, no checks or allocation in the math |

R/K/T/S use one checked transition, M/F use four contractions, C/D share
one row-oriented arithmetic implementation. C approximates the six
successful R/K/T/S boundaries, **not** the same failure or allocation trace.
D is useful as a narrower baseline, not a contract match. See
[controls](../../../docs/mdslc/agent-reports/transition-controls-v1.md).
K/R, T/R and F/M isolate a schedule within one program; S/K changes both
physical traversal and spare allocation. Do not subtract C or D to
estimate the price of dispatch.

## Reproduce

Use a matching Release Linux x86-64 Clang/LLVM/MLIR 21.1.8 installation
(OpenBLAS disabled) with generated-strict MLIR-native shared regions.
Record the compiler and harness commits and the trusted installed driver
digest independently. Use an allowed quiet CPU, a fresh absolute output
parent per experiment and sufficient space. Never run untrusted
executables or use an archived report as import authority.

From this directory, with `sdk`, `pin`, `cpu`, `parent` set:

```sh
python3 -IB run.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --out "$parent/check"
# Inspect the commands, ownership, disassembly and strict arithmetic first.
python3 -IB run.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --out "$parent/run" --measure
sha256sum "$parent/run/report.json"
# Set report_pin to this digest; retain the entire tree in place.
python3 -IB replay.py "$parent/run" --report-sha256 "$report_pin"
```

For the second experiment use `slice.py` instead of `run.py` and append
`--sliced` to replay. For the third, use `stream.py` and `--stream`
instead. The [stream study](../../../docs/performance/cpu/transition-stream-20261229.md)
uses R/K/T/S/C/D, omitting the explicit M and F controls. Keep the
order and flags of each experiment separate. The normal procedure builds a fresh application
for each new directory. The retained studies used the already checked
executable with new launch tokens, no rebuild. Those are distinct runs,
not bit-reproducible elapsed times. Replay reads local evidence without
running the measured program; it still needs the exact pinned files.

Inspect the producer and linked `__matcore_strict_tensor_v2`, not unrelated
code in the DSO. Confirm the caller reaches the right Session adapter and
dispatch; check for a strictly ordered K chain and inspect scalar vs packed
work in the linked functions. A full-state contraction has a distinct
private tag from a row-local one. Full evidence requirements, limits,
negative results and host qualification:
[paired studies](../../../docs/performance/cpu/transition-20261229.md).
