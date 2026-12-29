# Four steps, six simultaneous controls

Use the [installed scalar SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
under the [shared-region contract](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
This is a developer experiment for Linux x86-64, not a dispatch policy.
N = eight explicit maps, F = fuse-map-chain, L = four-step literal,
R = parameter set to four, U = unroll-iterate on L, V = vectorize-iterate
on R, B = R with a borrowed input, P = V with a borrowed input,
C = checked C++, D = unchecked C++ arithmetic only. Only compare pairs
**inside the same run**.

| Launcher | Arms | Replay flag | Study |
|---|---|---|---|
| [run.py](run.py) | NFLRCD | none | [maps](../../../docs/performance/cpu/temporal-expansion-20261229.md) |
| [specialize.py](specialize.py) | UFLRCD | `--specialized` | [short count](../../../docs/performance/cpu/temporal-expansion-20261229.md) |
| [spatial.py](spatial.py) | UVLRCD | `--spatial` | [pack coordinates](../../../docs/performance/cpu/temporal-coordinates-20261229.md) |
| [seeds.py](seeds.py) | PVBRCD | `--seeds` | [borrow the seed](../../../docs/performance/cpu/temporal-seeds-20261229.md) |

## Reproduce

Use Python 3.11+, GNU bfd, binutils, libstdc++, `/usr/bin/clang++-21`,
the matching uninstrumented Clang/MLIR 21.1.8 compiler, Release, scalar,
standard bin/lib/include layout. The first three studies require OpenBLAS
**off**. For seeds only, see below. Requires `/proc`, taskset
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

For another study, change **both** launcher commands and use only the
corresponding replay flag above. For V/R also inspect the linked
`libadvanceV.so` and `libadvanceR.so` via the
[iteration artifact checks](../../tests/typed_math/iterate.py):
one checked runtime count, four-lane carry and scalar tail only in V.
Inspect the caller's actual mapped objects, not just the private sidecars.
Record host conditions and the plan separately: a self-consistent local
report alone cannot establish uncontended execution. Keep failed, skipped
and inconclusive outcomes. Do not retry an unfavorable result.

### Borrowed seeds

Use the [issuer and harness revisions](../../../docs/performance/cpu/temporal-seeds-20261229.md#exact-local-record)
separately. The recorded SDK enabled OpenBLAS. Set `provider` to the
verified library from that installation and pass it on **both** calls:

```sh
python3 -IB seeds.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --openblas "$provider" --out "$parent/check"
# Inspect the preflight as above before starting the single measured run.
python3 -IB seeds.py --sdk "$sdk" --driver-sha256 "$pin" --cpu "$cpu" --openblas "$provider" --out "$parent/run" --measure
sha256sum "$parent/run/report.json"
# Preserve that SHA-256 as report_pin before replaying.
python3 -IB replay.py "$parent/run" --report-sha256 "$report_pin" --seeds
```

Verify the provider digest in each `source-pattern.manifest` and its path
in both mapping records. This recurrence uses no BLAS. For a separate OpenBLAS-off study,
omit `--openblas` and its value. Check the linked P/B entries for
`borrowRanked` and V/R for `readRanked`. Only P/V pack coordinates.
Compare each linked `__matcore_strict_tensor_v2` body with its issued
`math.o`: P/V must match each other, as must B/R. Verify the build commands
and recorded environment against the plan separately from replay.
