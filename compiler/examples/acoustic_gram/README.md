# Microphone Gram matrices from ordinary C++

Starting with samples X[room,frame,mic,band], compute all channel dot
products over time. Then pool the result over the right microphone axis:

```text
G[r,m,b,s,n,c] = sum_t X[r,t,m,b] * X[s,t,n,c]
S[r,m,b,s,c]   = sum_n G[r,m,b,s,n,c]
```

In [gram.mdsl](gram.mdsl), `contract<1,1>` removes both frame axes and
keeps the remaining left axes followed by the remaining right axes.
That puts the second microphone at zero-based axis 4, **not** 2. The
region publishes and observes G before computing and publishing S.
Do not replace this with a formula that reassociates the two sums.

Copy this directory outside the checkout. From that copy, set `sdk` to
the absolute prefix of a trusted, matching [SDK](../../../docs/mdslc/REGION_SHARED_SDK_V1.md)
with `carry-reductions` (scalar Release, Linux x86-64, standard lib/
layout, Clang/LLVM/MLIR 21.1.8). Use a new working directory for each
build. Keep the installation, inputs and output paths fixed.

```sh
set -eu
prefix=$(realpath -e -- "$sdk")
[ "$prefix" -ef "$sdk" ]
sdk=$prefix
out=$(mktemp -d)
clean() { /usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
cxx() { clean /usr/bin/clang++-21 --no-default-config "$@"; }
cxx -std=c++20 -O2 -fno-fast-math -ffp-contract=off \
  -I"$sdk/include" -c host.cpp -o "$out/host.o"
for policy in none carry-reductions; do
  dir="$out/$policy"
  mkdir "$dir"
  lib="$dir/libacoustic.so"
  clean "$sdk/bin/mdslc-region" gram.mdsl --region acoustic_gram \
    --pipeline mlir-native --candidate generated-strict --shared-region \
    --optimization "$policy" -o "$lib"
  cxx "$out/host.o" "$lib" -Xlinker -rpath -Xlinker "$dir" -o "$dir/check"
  clean /usr/bin/ldd "$dir/check" > "$dir/loaded"
  for dep in "$lib" "$sdk/lib/libmatcore_runtime.so.0"; do
    grep -qF -- "${dep##*/} => $dep (" "$dir/loaded"
  done
  clean "$dir/check"
done
grep -Fx 'carried_reduction_frontiers=2,5' \
  "$out/carry-reductions/libacoustic.so.mdslc-private/source-pattern.manifest"
```

Expect `acoustic_gram: 7 cases passed` twice. Each process uses **one**
implementation of [the same entry](api.h). In the carry version, sites 2
and 5 use loop-carried partial sums. This does not remove either publication.

[The caller](host.cpp) compares f32 bits against ordered loops, checks
overlapping outputs, then rechecks snapshots after the result dies and
the output buffer changes. Three diagnostics at site 6 (line 12) are
intentional: insufficient capacity, wrong axes with the same number of
elements, and a read-only empty destination. All three must preserve the
first publication and observation and refuse the second. Empty cases
need not execute arithmetic. This is a correctness example, not a benchmark.
