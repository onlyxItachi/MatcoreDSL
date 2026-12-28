# Squared distances from a reference vector

For each row of `points[rows,columns]`, subtract `reference[length]` element
by element, square and sum across columns. In [region.mdsl](region.mdsl)
the `1` in both templates means the **column axis**: match the vector to
axis 1, then reduce that axis. Keeping `length` independent lets two valid
reads reach a checked broadcast even when `length != columns`.

Copy this directory anywhere. From the copy, set `sdk` to the absolute
prefix of a matching [experimental region SDK](../../../docs/mdslc/REGION_SHARED_SDK_V1.md):
Linux x86-64, scalar CPU-only Release, Clang/LLVM/MLIR 21.1.8, libstdc++.
Use the same [declaration](api.h) and installed headers on both sides.
Use a trusted install with chain fusion, reduction carry, map/sum fusion and
temporary retirement (see `--help`). The commands use a clean environment and check both library
paths so a stale search path cannot silently substitute a different policy.

```sh
set -eu
prefix=$(realpath -e -- "$sdk")
[ "$sdk" -ef "$prefix" ]
sdk=$prefix
out=$(realpath -e -- "$(mktemp -d)")
clean() { /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" --help > "$out/options"
grep -qF -- 'fuse-map-sum' "$out/options"
grep -qF -- 'fuse-map-chain' "$out/options"
grep -qF -- 'carry-reductions' "$out/options"
grep -qF -- '--retire-temporaries' "$out/options"
clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" -c client.cpp -o "$out/client.o"
run_case() {
  dir="$out/$1"
  shift
  mkdir "$dir"
  clean "$sdk/bin/mdslc-region" region.mdsl --region row_distance \
    --pipeline mlir-native --candidate generated-strict --optimization "$@" \
    --shared-region -o "$dir/librow_distance.so"
  clean /usr/bin/clang++-21 --no-default-config "$out/client.o" "$dir/librow_distance.so" \
    -Xlinker -rpath -Xlinker "$dir" -o "$dir/client"
  clean /usr/bin/ldd "$dir/client" > "$dir/loaded"
  for lib in "$dir/librow_distance.so" "$sdk/lib/libmatcore_runtime.so.0"; do
    grep -qF -- "${lib##*/} => $lib (" "$dir/loaded"
  done
  clean "$dir/client"
  grep -E '^(optimization|reuse_lhs_frontiers|projected_broadcast_frontiers|fused_map_frontiers|carried_reduction_frontiers|retired_tensor_handles)=' \
    "$dir/librow_distance.so.mdslc-private/source-pattern.manifest"
}
run_case baseline none
run_case reuse reuse-last-use
run_case project project-broadcast
run_case combined project-then-reuse
run_case fused fuse-map-sum
run_case lifetime fuse-map-sum --retire-temporaries
run_case carry carry-reductions
run_case chain fuse-map-chain
```

Expect `PASS` eight times, each followed by the requested policy and any
selected source sites. For a first build, run just `run_case baseline none`.
These are alternative implementations, each in its own process. Keep the
SDK in place and use fresh outputs if you rebuild.

Read the site numbers in source order, starting at 1 for the first read.
The fused run reports `fused_map_frontiers=5`: the square is computed inside
the sum. The carry run reports `carried_reduction_frontiers=6` instead:
the ordered sum keeps its partial result in loop state but does **not**
eliminate the square or broadcast.

The chain run reports `projected_broadcast_frontiers=3` and
`fused_map_frontiers=4,5`. The sum at site 6 now computes each difference
and its square directly, with no separate grid, delta or square tensor.
It does not select the carry schedule. No policy here changes rounding.

The [C++ client](client.cpp) compares output bits with an ordered f32 loop
and checks the snapshot after overwriting the output. The first case gives
`[30,16777216]`: adding each of the last two ones to 2²⁴ rounds back to
2²⁴. It also checks a single row, zero columns (two positive zeros) and
a short reference (shape error, no publication or observation, untouched
output). See [Writing regions](../../../docs/mdslc/WRITING_REGIONS.md).
