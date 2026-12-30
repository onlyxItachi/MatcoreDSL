# Two-channel sensor energy

[sensor.mdsl](sensor.mdsl) adds two dense row-major captures with axes
`[device, shot, row, column, band, tap]`. It subtracts a calibration grid
and squares the residual. `broadcast<2>` aligns the grid with row and
column; `sum_axis<1>` sums over shots in increasing order. The region
publishes and observes the rank-five profile, then sums that value in
row-major order and publishes one float. Each step rounds to f32.

## Build two libraries and call each separately

From this directory or a copy, set `sdk` to the absolute prefix of a matching
[installed SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
(e.g. `sdk='/opt/Scalar SDK'`). Use Linux x86-64, scalar CPU-only Release,
Clang/LLVM/MLIR 21.1.8, libstdc++ and no sanitizers. Producer and caller
share [sensor.h](sensor.h) and one SDK. Keep the SDK and output directories
in place.

```sh
set -eu
out=$(realpath -e -- "$(mktemp -d)")
printf 'Sensor artifacts: %s\n' "$out"
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" --version
clean clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" -c consumer.cpp -o "$out/consumer.o"

sensor() {
  dir="$out/$1"
  shift
  mkdir "$dir"
  clean "$sdk/bin/mdslc-region" sensor.mdsl --region sensor_energy \
    --pipeline mlir-native --candidate generated-strict --shared-region \
    "$@" -o "$dir/libsensor.so"
  clean clang++-21 --no-default-config "$out/consumer.o" "$dir/libsensor.so" \
    -Xlinker -rpath -Xlinker "$dir" -o "$dir/check"
  clean "$dir/check"
  grep -E '^(optimization|fused_map_frontiers|projected_broadcast_frontiers|bridged_broadcast_frontiers|mapped_input_frontiers|borrowed_tensor_reads|retired_tensor_handles)=' \
    "$dir/libsensor.so.mdslc-private/source-pattern.manifest"
}
sensor plain --optimization none
sensor fused --optimization fuse-broadcast-reduction --mapped-sum-input-order \
  --borrow-inputs --retire-temporaries
```

Expect 16 `ok:` lines per library, including eight expected failures,
followed by the policy and selected manifest entries. Use a fresh output
directory each time. Both libraries define the same entry; link only one
per executable.

## What changes in the fused library?

Number operations from the first `read` at 1. The plain library snapshots
all three inputs. In the fused library, look for:

- `fused_map_frontiers=4,6,7` and both `projected_broadcast_frontiers=5`
  and `bridged_broadcast_frontiers=5`. The addition supplies both shape
  and data. Checks stay in place; the shot sum computes the terms directly
  from the captures and the smaller grid.
- `mapped_input_frontiers=8`: visit inputs in dense order without changing
  shot order for any output. The full sum at 11 stays separate.
- `borrowed_tensor_reads=1:8,2:8`: both captures are borrowed through 8,
  before the first publication. Keep buffers live and unchanged except
  by the region until return.
- `retired_tensor_handles=8:3,11:8`: release the owned calibration after
  the shot sum and the private profile after the full sum.

These [policy choices](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md)
describe the issued code, not measured speed or memory use.

## What the caller checks

[consumer.cpp](consumer.cpp) compares bits with independent output-first
loops, including cancellation, rounded squares, both sum orders, zero shots
(nonempty +0 profile) and zero bands (empty profile). The profile can start
at `x` or `x+1`: writing the first shifted output too early would overwrite
an unread tap. The caller checks all backing buffers, overwrites nonempty
profiles and destroys caller storage and the `Result` before checking the
saved observation.

| First failure in `sensor.mdsl` | Failed / completed / last effect | Publications / observations |
| --- | --- | --- |
| None | 0 / 13 / 12 | 2 / 1 |
| Grid shape mismatch at `12:15` | 5 / 4 / 0 | 0 / 0 |
| Profile one element short at `16:3` | 9 / 8 / 0 | 0 / 0 |
| Read-only total at `19:3` | 12 / 11 / 10 | 1 / 1 |

The grid read has its own valid dimensions. A swapped grid (even with
zero shots), extra row or extra column must fail at broadcast. A bad grid
wins over both output faults; short profile wins over a denied total.
A denied total alone keeps the earlier profile and owning observation.
