# Two mathematical producers, one ordinary program

Use a fresh output directory and a matching installed MDSLC SDK (Linux
x86-64, CPU-only scalar installation, Release, Clang/MLIR 21.1.8).
The first region converts interleaved channel data to planar form, the
second thresholds a calibrated score to select original or fallback samples.
An ordinary host function keeps an owning observation after the original
result dies. Copy this directory anywhere. From that copy, set `sdk` to the absolute
install prefix; the consumer does not include private compiler headers.

```sh
out=$(mktemp -d)
for entry in orient choose; do
  "$sdk/bin/mdslc-region" "$entry.mdsl" --region "$entry" \
    --pipeline mlir-native --candidate generated-strict \
    --shared-region -o "$out/lib$entry.so" || exit 1
done
for host in step main; do
  /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -I"$sdk/include" \
    -c "$host.cpp" -o "$out/$host.o" || exit 1
done
/usr/bin/clang++-21 --no-default-config "$out/main.o" "$out/step.o" \
  "$out/liborient.so" "$out/libchoose.so" -Xlinker -rpath -Xlinker "$out" -o "$out/demo"
"$out/demo"
```

Expected stdout: `PASS`. Both mathematical definitions and ordinary callers
include the same declarations. Link both libraries from the same SDK; do
not unload either or move the SDK during use. Reissue into a fresh output
directory on source, header or toolchain changes. This is native linking,
not cross-region optimization or a stable ABI. See
[the shared SDK contract](../../../docs/mdslc/REGION_SHARED_SDK_V1.md).
