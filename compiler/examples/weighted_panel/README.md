# Weighted squared differences across receivers

[panel.mdsl](panel.mdsl) compares two dense row-major panels `x[a,b,r,c,d]`
and `y[a,b,r,c,d]`. At each position it subtracts, squares, multiplies by
`weights[b,r,c]`, then by a scalar `scale`. The `1` in `broadcast<1>` aligns
the weights with axes 1–3, repeating them over `a` and `d`. The `2` in
`sum_axis<2>` removes the receiver axis `r`. The region publishes and
observes `energy[a,b,c,d]`, then sums that value into a rank-zero output
(one float). All arithmetic rounds separately to f32.

## Build the library and call it

From this directory or a copy, set `sdk` to the absolute prefix of a matching
[installed SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install):
Linux x86-64, scalar CPU-only Release, Clang/LLVM/MLIR 21.1.8, libstdc++,
no sanitizers. Both translation units include [panel.h](panel.h). Use
the same install for both and keep the SDK and output directories in place.

```sh
set -eu
out=$(realpath -e -- "$(mktemp -d)")
printf 'Panel artifacts: %s\n' "$out"
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" --version
clean clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" -c caller.cpp -o "$out/caller.o"

panel() {
  dir="$out/$1"
  shift
  mkdir "$dir"
  clean "$sdk/bin/mdslc-region" panel.mdsl --region panel_energy \
    --pipeline mlir-native --candidate generated-strict --shared-region \
    "$@" -o "$dir/libpanel.so"
  clean clang++-21 --no-default-config "$out/caller.o" "$dir/libpanel.so" \
    -Xlinker -rpath -Xlinker "$dir" -o "$dir/check"
  clean "$dir/check"
  grep -E '^(optimization|projected_broadcast_frontiers|fused_map_frontiers|mapped_input_frontiers|borrowed_tensor_reads)=' \
    "$dir/libpanel.so.mdslc-private/source-pattern.manifest"
}
panel baseline --optimization none
panel chain --optimization fuse-map-chain --mapped-sum-input-order
```

Expect `panel: eight cases passed` for each library, followed by its policy
and selected sites. Each call to `panel` needs a new directory name.

## Read the manifest

Number the operations from 1 at the first `read`. With `none`, all three
reads take snapshots and the five panel-sized intermediates are `delta`,
`square`, `grid`, `weighted` and `scaled`. The chain keeps the snapshots
but only **one** panel-sized intermediate:

- `fused_map_frontiers=4,7,8`: site 5 computes the difference and square
  together. The square stays materialized: it supplies both the shape at 6
  and data at 7. Site 9 computes the weighted and scaled terms as it sums.
- `projected_broadcast_frontiers=6`: indexing the smaller weights directly
  removes the expanded grid.
- `mapped_input_frontiers=9`: visit contiguous `[c,d]` slabs in input
  order. Each output still starts at +0 and adds in increasing `r` order.
  The full sum at 12 remains separate. These are not timing results.

Optional: change only the producer's [input lifetime policy](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs):

```sh
panel loans --optimization none --borrow-inputs
panel chain_loans --optimization fuse-map-chain --mapped-sum-input-order --borrow-inputs
```

Expect `borrowed_tensor_reads=1:4,2:4,3:6` then `1:5,2:5` (`read:last-use`).
Only read-only uses in eligible math before the next publication qualify.
The fused subtraction needs both panels through the square; the projected
chain capturing `scale` still needs an owned weight snapshot. Keep buffers
live and unchanged except by the region until return. Adding
`--retire-temporaries` to the chain loan request drops the owned weight
and square after 9 and energy after 12. The region releases neither
borrowed panel. The shorter `fuse-map-sum` policy cannot match this source:
the map immediately before the sum has a scalar RHS.

## What the caller checks

[caller.cpp](caller.cpp) compares bits with independent loops, including
cancellation, zero receivers (nonempty +0 output) and `d=0` (empty output).
When energy starts at `x+1` and the scalar overwrites its first element, the
observation retains the original energy even after all caller storage and
the `Result` are gone.

| Case | Failed / completed / last effect | Publications / observations |
| --- | --- | --- |
| Success | 0 / 14 / 13 | 2 / 1 |
| Scalar read-only: `panel.mdsl:19:3` | 13 / 12 / 11 | 1 / 1 |
| Empty energy and scalar both read-only: `panel.mdsl:16:3` | 10 / 9 / 0 | 0 / 0 |

Both failures report `access_denied`. Even an empty publication requires
write access. Give **only energy** write access on that same empty shape
and the later scalar denial preserves the empty publication and observation.
See [Writing regions](../../../docs/mdslc/WRITING_REGIONS.md) and the
[shared-library contract](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
