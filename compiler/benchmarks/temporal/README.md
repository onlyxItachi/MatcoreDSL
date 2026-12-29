# Four steps, six simultaneous controls

Use the [installed scalar SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
under the [shared-region contract](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
This is a developer experiment for Linux x86-64, not a dispatch policy.
N = eight explicit maps, F = fuse-map-chain, L = four-step literal,
R = parameter set to four, U = unroll-iterate on L, C = checked C++,
D = unchecked C++ arithmetic only. Both commands measure R, L, F, C, D.
The sixth arm is N in [run.py](run.py) or U in [specialize.py](specialize.py).
Only compare pairs **inside the same run**. See the [study](../../../docs/performance/cpu/temporal-expansion-20261229.md)
for the two source programs, controls and limits.

## Reproduce

Use Python 3.11+, GNU bfd, binutils, libstdc++, `/usr/bin/clang++-21`,
the matching uninstrumented Clang/MLIR 21.1.8 compiler, Release, scalar,
no OpenBLAS, standard bin/lib/include layout. Requires `/proc`, taskset
and CPU FTZ/DAZ control support. Record source SHA, installed SDK digests,
allowed CPU, clock policy, isolation and hardware before starting. Use
an otherwise idle host; avoid competing builds, tests and SMT activity.
Use a new private parent outside the worktree and the SDK. Set `sdk`,
`pin` (trusted installed mdslc-region SHA-256), `cpu`, and `parent`.
From this directory:

```sh
python3 -IB specialize.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --out "$parent/check"
```

Check the compiler receipts, source, loaded libraries, independent
oracle, output, and intended schedule. If accepted, use a fresh output
path and capture one campaign under the same conditions:

```sh
python3 -IB specialize.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --out "$parent/run" --measure
sha256sum "$parent/run/report.json"
```

Preserve that digest independently as `report_pin`. Retain all inputs and
outputs where they were. [Replay](replay.py) checks the pinned local files
and mappings, owners, CPU, clocks and exact order before reporting paired
ratios and stability. It neither re-executes programs nor authenticates
artifacts from another party.

```sh
python3 -IB replay.py "$parent/run" --report-sha256 "$report_pin" --specialized
```

For the map comparison, use `run.py` for both launcher commands and omit
`--specialized` on replay. Do not combine results across the two commands.
Record host conditions and the plan separately: a self-consistent local
report alone cannot establish uncontended execution. Keep failed, skipped
and inconclusive outcomes. Do not retry an unfavorable result.
