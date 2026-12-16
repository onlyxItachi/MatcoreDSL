# Score a bank of filters from ordinary C++

This is a small external consumer of the [experimental SDK](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
The compiler did not need a filter-bank operator. One dynamic-size region
contracts samples `[scene, band, row, col]` with filters `[bank, channel, band]`
over the band axis. It publishes and observes the rank-five predictions,
**then** reads the target table, which may overlap the predictions. It
broadcasts the table over scenes and pixels, squares the residuals, then
sums channels, columns and rows in that order. The second output is loss
per scene and bank. The calls are synchronous.

Use a matching **Linux x86-64, Clang/LLVM/MLIR 21.1.8, scalar Release**
installation with experimental regions enabled. Copy this directory out of
the repository. From the copy, set `sdk` to the absolute install prefix:

```sh
set -eu
out=$(mktemp -d)
for caller in check rounding; do
  /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -I"$sdk/include" \
    -c "$caller.cpp" -o "$out/$caller.o"
done
for policy in none reuse-last-use project-broadcast project-then-reuse; do
  dir="$out/$policy"
  mkdir "$dir"
  "$sdk/bin/mdslc-region" score.mdsl --region score --pipeline mlir-native \
    --candidate generated-strict --optimization "$policy" --shared-region -o "$dir/libscore.so"
  for caller in check rounding; do
    /usr/bin/clang++-21 --no-default-config "$out/$caller.o" "$dir/libscore.so" \
      -Xlinker -rpath -Xlinker "$dir" -o "$dir/$caller"
    "$dir/$caller"
  done
done
```

Expect two PASS lines per policy. Use separate processes and library
directories: all four libraries intentionally implement the same entry.
Keep the SDK in place. The adjacent private directories are issuance
evidence, not interchangeable inputs.

- `check.cpp` uses an independent integer scatter oracle on exactly
  representable inputs. It tests ten cases including a late overlapping
  read, empty dimensions, zero contracted length, a transposed target
  shape with the same count, competing failures, partial publication and
  observation lifetime. Source line checks refer to the unedited score.mdsl.
- `rounding.cpp` distinguishes contraction order, separate multiply/add
  and ordered axis accumulation. It requires restoration of the caller's
  upward rounding and pre-raised exception flag.

The [installed regression](../../tests/typed_math/shared.py) also verifies
that the loader uses the intended library and checks the realized plan:
fresh destinations, reuse at sites 8/9, projection at site 7, or
`project-then-reuse` (project 7, keep 8 fresh, reuse the self-map at 9).
The combined policy avoids the same number of dense destinations here as
reuse alone. That is not a timing claim.
