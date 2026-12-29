# Repeated right multiplication with an observable checkpoint

The [producer](power.mdsl) starts at a square matrix A and computes
each next value as `previous * A`, in strict binary32. It publishes the
first checkpoint **over A**, observes it, and takes additional steps
with the original multiplier. It does not use repeated squaring: changing
the grouping could change the answers.

The [separate caller](caller.cpp) also aliases the final output with the
input. For a 3×3 unit upper triangular matrix with ones just above the
diagonal, power p has p on that diagonal and p(p−1)/2 in the top right.
This gives an exact independent oracle for the small counts here. It
also checks a retained observation and a bad second count before a denied
publication. Both TUs use [power.h](power.h).

On Linux x86-64 with a matching installed experimental SDK, set `sdk`
to its absolute prefix. From this directory:

```sh
set -eu
out=$(realpath -e -- "$(mktemp -d)")
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" power.mdsl --region advance_power \
  --pipeline mlir-native --candidate generated-strict --shared-region \
  --optimization slice-iterate -o "$out/libpower.so"
clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 \
  -fno-fast-math -ffp-contract=off -I"$sdk/include" caller.cpp \
  "$out/libpower.so" -Xlinker -rpath -Xlinker "$out" -o "$out/caller"
clean "$out/caller"
```

Expected: `PASS: matrix powers`. Keep the same SDK and the library
available while results are live. Use fresh outputs on each build.
See [row-local iteration](../../../docs/mdslc/ITERATE_SCALAR_V1.md#advance-one-row-at-a-time)
for restrictions; omitting the optimization requests the full-state schedule.
