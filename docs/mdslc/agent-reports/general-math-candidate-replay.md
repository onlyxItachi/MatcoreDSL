# Replaying the generalized math candidate

This is an **engineering checkpoint**, not a version tag or a release. Use
the #167 engineering merge in the [integration ledger](math-expansion-integration-20261212.md).
Its source tree must match the tested head
`dbd9bfed8c3009a3505979934eba0e68d1aa157d`:
`git rev-parse HEAD^{tree}` prints `56cbfa32d8dd5b54f3f7e01f9b118ec7fa61adac`
at the engineering checkpoint, not at a later documentation commit.
Keep producer and consumer on one trusted SDK. Do not install over another
build, reuse a published output path or move a worktree under test.

## Build

The tested Linux x86-64 environment used Clang/LLVM/MLIR 21.1.8, Ninja,
libstdc++, the native frontend, strict scalar CPU schedule and OpenBLAS
off. Start with the [prerequisites](../REGION_COMPILER_V1.md#build-and-install)
and include Git, a recent Python 3 and matching LLVM tools (including
llvm-nm, llvm-objdump and llc). Even Release tests need compiler-rt for
sanitizer controls and C++ multilib for the ELF32 compile/link probe
(`libclang-rt-21-dev`, `g++-multilib` on Ubuntu). Local tools: CMake
4.3.2, Ninja 1.13.2, Python 3.14.3. Reproducing zero CTest skips needs
host/OS support for the separate AVX, AVX2 and AVX-512F execution tests;
those are not requirements for scalar general math.

Set `mlir` to the matching MLIR CMake package directory. From the clean
repository root, with a temporary directory **outside any Git tree**:

```sh
set -eu
repo=$PWD
: "${mlir:?set mlir to the MLIR 21.1.8 CMake package directory}"
scratch=$(mktemp -d /var/tmp/mdslc-verify-XXXXXXXX)
export TMPDIR="$scratch"
# Keep local symbolization, without fetching remote debug info during ASan controls.
export DEBUGINFOD_URLS=
configure() {
  cmake -S compiler -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/clang-21 -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
    -DMDSLC_CLANGXX_EXECUTABLE=/usr/bin/clang++-21 \
    -DLLVM_DIR=/usr/lib/llvm-21/lib/cmake/llvm -DClang_DIR=/usr/lib/llvm-21/lib/cmake/clang \
    -DMLIR_DIR="$mlir" -DMDSLC_ENABLE_NATIVE_FRONTEND=ON \
    -DMDSLC_ENABLE_MATCORE_MLIR=ON -DMDSLC_ENABLE_EXPERIMENTAL_REGIONS=ON \
    -DMDSLC_EXPERIMENTAL_CPU_GEMM_SCHEDULE=scalar -DMDSLC_ENABLE_OPENBLAS=OFF "$@"
}
configure -B "$scratch/release" -DBUILD_TESTING=ON -DMDSLC_ENABLE_BOOTSTRAP_FRONTEND=ON \
  -DMDSLC_ENABLE_EXPERIMENTAL_MLIR_VECTOR_READINESS=ON -DMDSLC_ENABLE_EXPERIMENTAL_GPU_ISSUER=ON
cmake --build "$scratch/release" -j1
ctest --test-dir "$scratch/release" -j1 --output-on-failure --no-tests=error -O "$scratch/ctest.log"
configure -B "$scratch/prod" -DBUILD_TESTING=OFF -DMDSLC_USE_CCACHE=OFF
cmake --build "$scratch/prod" -j1
cmake --install "$scratch/prod" --prefix "$scratch/stage"
sdk="$scratch/production sdk"
mv "$scratch/stage" "$sdk"
"$sdk/bin/mdslc-region" --version
```

## Installed consumers

Copy [the CMake project](../../../compiler/examples/multitu/README.md) and
[the filter bank](../../../compiler/examples/filter_bank/README.md) to separate
directories outside the checkout. Use their commands without changing the
producer, and no compiler-private headers. Also run the packed aggregation:

```sh
cd "$repo"
for policy in none reuse-last-use project-broadcast; do
  "$sdk/bin/mdslc-region" compiler/examples/experimental/attention_residuals.mdsl \
    --region pipeline --pipeline mlir-native --candidate generated-strict \
    --optimization "$policy" -o "$scratch/agg-$policy"
  "$scratch/agg-$policy"
done
```

For [ATen MSE](../../../compiler/examples/aten_mse/README.md) verify the
2.12.0+cpu wheel revision `7661cd9c6b841b62b7f411aa52ec51f05457263b`
first. Use the absolute installed driver, `-I"$sdk/include"` in place of
`-Icompiler/include` and the same Clang++ with `--no-default-config` for
both consumer compilation and linking. Check `ldd` on the application:
the issued library, SDK runtime and wheel's libtorch/libtorch_cpu/libc10
must come from the intended locations. Only synchronous rank-four f32
**unreduced** MSE under the documented inference preconditions is compared.

## Independent observations, December 15

- Clean #167 Release test build: 426/426 CTests passed in 2,582.23 s
  (no CTest skips; two nested native Windows Python cases skipped on
  Linux). Log SHA-256
  `e4dea3101c496923b187ae2207f993f772d8cbe7cd005477f726d8eed1121120`.
  GPU issuance was enabled, not physical GPU execution; SPIR-V was off.
- #166 clean test-disabled Release build: 209 build actions. Relocated
  driver SHA-256 `8cfc98167d21619f9d2002fc7a81c117136fae9fdf88759ebf571c5c6ee7a2ee`.
  The CMake detector built and passed 1/1, then reported no work. The ATen
  consumer passed five comparisons and nine refusals. All three packed
  aggregation executables passed. This is one packed inter-block operation,
  not training or a whole model.
- The filter bank was independently written after the #166 compiler was
  built. No compiler or runtime change was needed. Two ordinary callers
  passed all three policies: ten cases plus strict rounding probes. For
  a 2×3 spatial probe the prescribed fold gives 16,777,218; reversing the
  two axes gives 16,777,220 and flattening gives 16,777,216.
  Release (#166) and ASan+UBSan (#165) also passed the expanded installed
  test script locally. #166 added only the CMake example and its README.
- Separately, checked the three production libraries against the shared and
  candidate hashes. Following static call/tail-jump edges from the exported
  entry with objdump found `__matcore_strict_tensor_v2` in all three,
  `consumeTensor` only for reuse and `checkBroadcast` only for projection.
  Site 7 disappeared from projected arithmetic, not from the checked program;
  site 8's subtracted operand maps five loops to the last two coordinates.
  Reuse took the lhs at 8 and used the self-map at 9. The strict tensor
  function contained separate x86 multiply and add instructions and no FMA.
  This is static mechanism evidence plus execution checks, not instruction
  counts at runtime, universal floating-point proof or a timing result.

Additional **off-tree**, non-CI probes on that #166 SDK: 42 executable
sources covered 476 single-axis contraction signatures, using integer
scatter oracles for uniform lengths 2, 3 and 0 plus mismatches at the first
contraction. Fourteen more programs exercised 35 sums, 35 maxima and 112
contiguous broadcasts (1,484 results); another 14 covered 168 ordered
swaps and 64 reshape rank pairs (2,552 results, 696 nonempty). Thirteen
chains under each of three policies checked 112 broadcast placements
per policy, including late shape failures. All passed. This is signature
coverage, not exhaustive data, extent, precision or target coverage.
The optional local maintainer archive `alpha-signature-replay-dbd9bfe.tar.gz`
(SHA-256 `0606ab003cc3971c7235de453569240cee6b0786d23f20e431906c1e103f75e4`)
contains the extra sources and its own replay instructions; it is not
in Git or needed for the in-tree tests above.

Identity hashes describe individual artifacts; source paths, runpaths and
SDK bindings matter. Reproduction means rebuilding, checking the **new**
identities and running the oracles, not loading the old evidence as code.
