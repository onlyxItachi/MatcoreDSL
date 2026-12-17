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

```sh
set -eu
out=$(mktemp -d)
/usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" -c client.cpp -o "$out/client.o"
run_case() {
  dir="$out/$1"
  shift
  mkdir "$dir"
  "$sdk/bin/mdslc-region" region.mdsl --region row_distance \
    --pipeline mlir-native --candidate generated-strict --optimization "$@" \
    --shared-region -o "$dir/librow_distance.so"
  /usr/bin/clang++-21 --no-default-config "$out/client.o" "$dir/librow_distance.so" \
    -Xlinker -rpath -Xlinker "$dir" -o "$dir/client"
  "$dir/client"
  grep -E '^(optimization|reuse_lhs_frontiers|projected_broadcast_frontiers|fused_map_frontiers|retired_tensor_handles)=' \
    "$dir/librow_distance.so.mdslc-private/source-pattern.manifest"
}
run_case baseline none
run_case reuse reuse-last-use
run_case project project-broadcast
run_case combined project-then-reuse
run_case fused fuse-map-sum
run_case lifetime fuse-map-sum --retire-temporaries
```

Expect `PASS` six times, each followed by the requested policy and any
selected source sites. For a first build, run just `run_case baseline none`.
These are alternative implementations, each in its own process. Keep the
SDK in place and use fresh outputs if you rebuild.

The [C++ client](client.cpp) compares output bits with an ordered f32 loop
and checks the snapshot after overwriting the output. The first case gives
`[30,16777216]`: adding each of the last two ones to 2²⁴ rounds back to
2²⁴. It also checks a single row, zero columns (two positive zeros) and
a short reference (shape error, no publication or observation, untouched
output). See [Writing regions](../../../docs/mdslc/WRITING_REGIONS.md).
