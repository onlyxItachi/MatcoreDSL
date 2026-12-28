# A rotor drag-work ledger

At each station, a moving belt can brake a rotor or drive it. Given rim
speeds `v[trial,station,tick,rotor]` and belt speeds `u[station,tick]`,
compute signed work removed from each rotor, not total heat loss:

    draw[trial,station,rotor] = sum over ticks of ((v - u) * v) * drag_dt

`drag_dt` is the drag coefficient times the tick duration. In
[rotor.mdsl](rotor.mdsl), `broadcast<1>` aligns the two belt axes with
station and tick; `sum_axis<2>` removes tick. Publish and observe the
draw **before** reading the reserve. Then subtract the draw from that
snapshot of the reserve, publish the balance and observe it.

## Run with the installed SDK

Copy this directory anywhere. In the copy, set `sdk` to the absolute
prefix of a trusted [experimental SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install):
Linux x86-64, scalar CPU-only Release, Clang/LLVM/MLIR 21.1.8 and libstdc++.
Use a clean shell without compiler or loader path overrides. The region
and ordinary C++ caller share the declaration in [ledger.h](ledger.h).

```sh
set -eu
out=$(mktemp -d)
"$sdk/bin/mdslc-region" rotor.mdsl --region rotor_ledger --shared-region \
  --pipeline mlir-native --candidate generated-strict --optimization none \
  -o "$out/librotor.so"
/usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" check.cpp reference.cpp "$out/librotor.so" \
  -Xlinker -rpath -Xlinker "$out" -o "$out/check"
ldd "$out/check"
```

Check that `librotor.so` resolves inside `$out`, the Matcore runtime
inside `$sdk/lib`, and no dependency is missing. Keep both directories
in place. Run `"$out/check"`; expect `rotor ledger: PASS (10 cases)`.

For the second run, repeat from `out=$(mktemp -d)`, replacing
`--optimization none` with `--optimization fuse-map-chain --retire-temporaries`.
Run the new checker in its own process. Expect the same results.
In `$out/librotor.so.mdslc-private/source-pattern.manifest`, look for
`projected_broadcast_frontiers=3` and `fused_map_frontiers=4,5,6`: the
sum at 7 computes the increments directly. `retired_tensor_handles` lists
private lifetimes as `after:producer` pairs. Neither this receipt nor the
ten examples establish a speedup.

## Read the diagnostics

Count the checked calls from 1 at the first read through 14 at `complete()`.
The [caller](check.cpp) checks the following traces, including physical
lines for the unedited producer. The three errors are intentional.

| Case | Error and line | Failed | Completed | Last effect | Publications / observations |
| --- | --- | ---: | ---: | ---: | ---: |
| Success | none | 0 | 14 | 13 | 2 / 2 |
| Different station counts, zero ticks | shape_mismatch, 10 | 3 | 2 | 0 | 0 / 0 |
| Swapped reserve axes | shape_mismatch, 17 | 10 | 9 | 9 | 1 / 1 |
| Balance one float short | insufficient_capacity, 19 | 12 | 11 | 9 | 1 / 1 |

All three errors use a short balance descriptor. Only the third reaches
that publication: the subtraction succeeded at 11, but the last visible
effect is still the work observation at 9. There is no rollback.

With overlap, work, reserve and balance start at offsets 1, 2 and 3 in
one allocation. The reserve sees the work publication; writing balance
can overwrite work. The caller destroys the `Result`, checks the entire
allocation including guards, overwrites the storage and checks the
saved owning observations. Keep the library loaded and an owning handle
alive while using its `data()` pointer.

The [scalar reference](reference.cpp) uses no SDK. Each operation rounds
to f32; the sum starts at +0 and advances in tick order. Compare NaNs by
class and other values by bits. The cases distinguish separate multiply/add
from FMA and ordered cancellation from reassociation, and cover empty
dimensions, signed zero, subnormals, infinity and NaN. The caller also
checks restoration of downward rounding and exception flags.
