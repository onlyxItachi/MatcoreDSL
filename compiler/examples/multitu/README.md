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

## CMake + Ninja

Alternatively use the [consumer CMake project](CMakeLists.txt) in the
same directory, with an out-of-tree build and the installed package.
Example for the standard lib directory:

```sh
build=$(mktemp -d)
cmake -G Ninja -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DMatcoreDSL_DIR="$sdk/lib/cmake/MatcoreDSL"
cmake --build "$build" -j1
ctest --test-dir "$build" --output-on-failure
```

This uses the region driver next to the imported compiler and the matching
SDK headers. It is a build recipe for these two producers and their shared
`api.h`, not a general header scanner. A host-only edit rebuilds the affected
object. A producer or interface edit regenerates the build and issues both
regions into a new private directory. Configuring again also requests a
fresh generation; prior outputs are not overwritten. Keep the SDK and
toolchain fixed. Rerun the configure command after
`ninja clean`, deleting a generated library, or any failed or interrupted
issuance: private evidence directories survive clean. After a failed build do not use a stale detector.
Use a new build tree for a different SDK.
