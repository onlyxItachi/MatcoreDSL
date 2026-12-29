# Two gain stages and an ordered exposure sum

The [region](exposure.mdsl) updates each sample of a dense FP32 signal
`[a,b,k,d,e]` by `x ← x + x * rate`. Each stage has its own count and rate.
After stage one it writes the whole signal and takes an owning snapshot
of that storage. Stage two continues from the first **value**, then sums
axis 2 in increasing order to produce `[a,b,d,e]`.

## Run from the repository root

Set `sdk` to the absolute prefix of a matching experimental
[scalar CPU Release SDK](../../../docs/mdslc/REGION_COMPILER_V1.md#build-and-install)
for Linux x86-64, Clang/LLVM/MLIR 21.1.8 with libstdc++, supporting
[dense iteration](../../../docs/mdslc/ITERATE_SCALAR_V1.md) in shared regions.

```sh
set -eu
src=compiler/examples/iterate_exposure
out=$(realpath -e -- "$(mktemp -d)")
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" "$src/exposure.mdsl" --region exposure \
  --pipeline mlir-native --candidate generated-strict --shared-region \
  -o "$out/libexposure.so"
clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 \
  -ffp-model=strict -ffp-contract=off -I"$sdk/include" \
  "$src/main.cpp" "$out/libexposure.so" -Xlinker -rpath -Xlinker "$out" \
  -o "$out/exposure"
clean "$out/exposure"
```

Expect `PASS: exposure`. Both files use [api.h](api.h). Keep the SDK
in place and use fresh outputs when rebuilding.

## What the caller checks

The [C++ caller](main.cpp) compares bits against independent loops. With
zero steps the checkpoint preserves negative zero, and summing
`[2²⁴, 1, −2²⁴]` gives +0 because the middle addition rounds back to 2²⁴.
For `x = 1 + 2⁻²³` and `rate = −1 + 2⁻²⁴`, rounding the product to −1
before adding gives 2⁻²³; a fused multiply-add would differ. One case
reuses input storage for the checkpoint. Overwriting it after success
must leave the snapshot unchanged.

For `[2,3,0,2,4]`, the empty axis still produces 48 positive zeros. Even then,
a count of 2⁶³ at the second `iterate` must fail there (step 5). With valid counts
but a read-only output, the final publication fails instead (step 7).
Both failures preserve the first publication and snapshot and leave all
48 output cells untouched.
