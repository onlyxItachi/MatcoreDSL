#!/usr/bin/env bash
# Linux x86-64, scalar CPU-only Release SDK, matching Clang/LLVM/MLIR 21.1.8.
set -euo pipefail
export PATH=/usr/bin:/bin LC_ALL=C
unset LD_PRELOAD LD_AUDIT LD_LIBRARY_PATH
die() { echo "$*" >&2; exit 1; }
[[ $# == 2 ]] || die "usage: bash $0 SDK_PREFIX NEW_WORKDIR"
[[ $(uname -sm) == 'Linux x86_64' ]] || die "need native Linux x86-64"
# Command substitution would strip trailing newlines, possibly selecting
# an existing sibling rather than the new directory supplied by the caller.
IFS= read -r -d '' script < <(realpath -ze -- "$0") || die "cannot locate example"
IFS= read -r -d '' sdk < <(realpath -ze -- "$1") || die "cannot locate SDK"
IFS= read -r -d '' out < <(realpath -zm -- "$2") || die "cannot resolve output"
src=${script%/*}
for path in "$sdk" "$out"; do
  [[ $path != *[$'\r\n:;$']* ]] || die "SDK and output must be single-line paths without ':', ';' or '$'"
done
[[ $out != "$src/"* && $out != "$sdk/"* && ! -e $out && ! -L $out ]] ||
  die "choose a new directory outside source and SDK"
driver="$sdk/bin/mdslc-region"
runtime="$sdk/lib/libmatcore_runtime.so.0"
clang=/usr/bin/clang++-21
linker=/usr/bin/x86_64-linux-gnu-ld.bfd
mkdir -m 700 -- "$2"
[[ "$2" -ef "$out" ]] || die "output directory identity changed"
cd -- "$out"
clean=(/usr/bin/env -i PATH="$PATH" LC_ALL=C TMPDIR="$out")
[[ $("${clean[@]}" "$driver" --version) == *"Linux x86-64, Clang/MLIR 21.1.8, uninstrumented;"* ]] ||
  die "need a matching uninstrumented SDK"
sha() { sha256sum < "$1" | cut -d' ' -f1; }
field() { sed -n "s/^$2=//p" "$1"; }
expect() {
  local actual
  actual=$(field "$1" "$2")
  [[ $actual == "$3" ]] || die "$1: expected $2='$3', got '$actual'"
}

libraries=()
owners=()
cmp <(sed 's/sdkBilinearH/sdkBilinearP/' "$src/bilinearH.mdsl") "$src/bilinearP.mdsl"
issue() {
  local name="sdkBilinear$1" policy=$2 lib="$out/libsdkBilinear$1.so"
  local dir="$lib.mdslc-private" symbol
  local receipt="$dir/source-pattern.manifest" shared="$dir/shared-region.manifest"
  echo "$name: $policy"
  "${clean[@]}" "$driver" "$src/bilinear$1.mdsl" --region "$name" --pipeline mlir-native \
    --candidate generated-strict --native-shims baseline --optimization "$policy" \
    --shared-region -o "$lib"
  expect "$receipt" optimization "$policy"
  expect "$receipt" realization source-scalar-strict-f32
  expect "$receipt" provider_sha256 none
  expect "$receipt" accelerator_count 0
  expect "$receipt" carried_reduction_frontiers "$3"
  expect "$dir/gemv-normal.ll.manifest" schedule "$4"
  expect "$receipt" clang_sha256 "$(sha "$clang")"
  expect "$receipt" linker_sha256 "$(sha "$linker")"
  expect "$receipt" canonical_runtime_sha256 "$(sha "$runtime")"
  expect "$shared" library_sha256 "$(sha "$lib")"
  symbol=$(field "$shared" entry)
  [[ $symbol == "_Z${#name}$name"* ]] || die "unexpected entry: $symbol"
  libraries+=("$lib")
  owners+=("$symbol" "$lib")
}
issue H none              '' scalar-output-k
issue P carry-reductions  3  scalar-output-k-carry-v1
cmp libsdkBilinear{H,P}.so.mdslc-private/dot.ll

cxx=("${clean[@]}" "$clang" --no-default-config -std=c++20 -O3 -march=x86-64
     -fno-fast-math -ffp-contract=off -fno-lto -fPIC -I "$sdk/include")
for tu in consumer checked direct; do
  "${cxx[@]}" -c "$src/$tu.cpp" -o "$tu.o"
done
"${cxx[@]}" --ld-path="$linker" consumer.o checked.o direct.o "${libraries[@]}" \
  -Xlinker -rpath -Xlinker "$out" -ldl -lm -o compare
loaded=$("${clean[@]}" ldd "$out/compare")
for lib in "${libraries[@]}" "$runtime"; do
  [[ $loaded == *"${lib##*/} => $lib ("* ]] || die "expected loader path: $lib"
done
[[ $loaded != *$'\tlibmdslc-'* ]] || die "unexpected private dependency"
"${clean[@]}" "$out/compare" "${owners[@]}"
