#!/usr/bin/env bash
# Linux x86-64. Issue four distinct entries into a new private work directory.
set -euo pipefail
die() { echo "$*" >&2; exit 1; }
[[ $# == 2 ]] || die "usage: bash $0 SDK_PREFIX NEW_WORK_DIRECTORY"
# Command substitution would strip trailing newlines, possibly selecting
# an existing sibling rather than the new directory supplied by the caller.
IFS= read -r -d '' script < <(realpath -ze -- "$0") || die "cannot locate example"
IFS= read -r -d '' sdk < <(realpath -ze -- "$1") || die "cannot locate SDK"
IFS= read -r -d '' out < <(realpath -zm -- "$2") || die "cannot resolve output"
src=${script%/*/*}
for path in "$sdk" "$out"; do
  [[ $path != *[$'\r\n:;$']* ]] || die "SDK and output must be single-line paths without ':', ';' or '$'"
done
[[ $out != "$src/"* && $out != "$sdk/"* && ! -e $out && ! -L $out ]] ||
  die "choose a new directory outside source and SDK"
driver="$sdk/bin/mdslc-region"
clang=$(command -v clang++-21) || die "need clang++-21 on PATH"
linker=$(command -v x86_64-linux-gnu-ld.bfd) || die "need x86_64-linux-gnu-ld.bfd on PATH"
[[ $(uname -sm) == 'Linux x86_64' ]] || die "need native Linux x86-64"
[[ $("$driver" --version) == *"Linux x86-64, Clang/MLIR 21.1.8, uninstrumented;"* ]] ||
  die "need a matching 21.1.8 uninstrumented SDK"

mkdir -m 700 -- "$2"
[[ "$2" -ef "$out" ]] || die "output directory identity changed"
cd -- "$out"
run=(env -i PATH="$PATH" LC_ALL=C TMPDIR="$out" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1)
sha() { sha256sum < "$1" | cut -d' ' -f1; }
clang_sha=$(sha "$clang")
linker_sha=$(sha "$linker")

# Inspect the requested realizations and host tools. Never link a private adapter.
expect() {
  local actual
  actual=$(sed -n "s/^$2=//p" "$1")
  [[ $actual == "$3" ]] || die "$1: expected $2='$3', got '$actual'"
}
libraries=()
issue() {
  local name="score$1" policy=$2 lib="$out/libscore$1.so"
  local receipt="$lib.mdslc-private/source-pattern.manifest"
  echo "$name: $policy"
  # Only rename the entry and include, preserving source line numbers.
  sed "s/score(/$name(/" "$src/api.h" > "$name.h"
  sed "s/score(/$name(/; s/\"api[.]h\"/\"$name.h\"/" "$src/score.mdsl" > "$name.mdsl"
  "${run[@]}" "$driver" "$out/$name.mdsl" --region "$name" --pipeline mlir-native \
    --candidate generated-strict --native-shims baseline --optimization "$policy" \
    --shared-region -o "$lib"
  expect "$receipt" optimization "$policy"
  expect "$receipt" reuse_lhs_frontiers "$3"
  expect "$receipt" projected_broadcast_frontiers "$4"
  expect "$receipt" fused_map_frontiers "$5"
  expect "$receipt" retired_tensor_handles ''
  expect "$receipt" clang_sha256 "$clang_sha"
  expect "$receipt" linker_sha256 "$linker_sha"
  libraries+=("$lib")
}
#                         reuse  projection  fusion
issue H none                ''     ''          ''
issue R reuse-last-use      8,9    ''          ''
issue C project-then-reuse  9      7           ''
issue F fuse-map-sum        ''     ''          9

cxx=("${run[@]}" "$clang" --no-default-config -std=c++20 -O3 -march=x86-64
     -fno-fast-math -ffp-contract=off -frounding-math -fno-lto)
for tu in app native; do
  "${cxx[@]}" -I "$sdk/include" -I "$out" -c "$src/controls/$tu.cpp" -o "$tu.o"
done
"${cxx[@]}" --ld-path="$linker" app.o native.o "${libraries[@]}" \
  -Xlinker -rpath -Xlinker "$out" -lm -o app
loaded=$("${run[@]}" ldd "$out/app")
for lib in "${libraries[@]}" "$sdk/lib/libmatcore_runtime.so.0"; do
  [[ $loaded == *"${lib##*/} => $lib ("* ]] || die "expected loader path: $lib"
done
[[ $loaded != *$'\tlibmdslc-'* ]] || die "unexpected private dependency"
"${run[@]}" "$out/app"
