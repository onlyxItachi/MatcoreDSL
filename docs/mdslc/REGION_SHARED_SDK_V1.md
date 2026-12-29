# Separate compilation of an experimental region

Linux x86-64, exact Clang/LLVM/MLIR 21.1.8, CPU-only scalar installation.
Use the same SDK and C++ toolchain configuration as the
producer throughout the application (qualified here: Clang with libstdc++).
Start with the [standalone two-library C++ project](../../compiler/examples/multitu/README.md);
it requires no third-party tensor library.

Example with the [optional ATen consumer](../../compiler/examples/aten_mse/README.md):

```sh
mdslc-region compiler/examples/aten_mse/producer.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict --shared-region -o libmse.so
```

A producer is valid C++20 with one external region definition. Share a plain
declaration header with each consumer and include it from the producer: return
type and noexcept need not be encoded in a link name. The one exception for
[scalar, elementwise and coupled recurrence](ITERATE_SCALAR_V1.md) is a compiler-authenticated
static step used only as an iteration operand. It is removed, not linked
as an extra function. Keep `--native-shims baseline` (the default) even
with explicit time expansion. Other definitions,
startup, globals and ordinary C++ computation belong in separate translation
units. Include the SDK's installed include directory in the consumer build.
Link the resulting libNAME.so with the ordinary Clang++ driver, using an
appropriate runpath for that library. No compiler or LLVM headers. The SDK
may relocate **before** issuing a library; keep its resulting runtime location
stable thereafter. Match instrumentation in the final link.

The issuer binds PIC at preprocessing and replays the original source and
private shell with that profile. The final shared object contains the
authenticated host thunk, its verified implementation and the very same
checked archive and arithmetic object used by the private adapter. The
adapter remains evidence, not an interchangeable dynamic dependency.
Verify the exported strong entry, 22 public owning/diagnostic symbols, local
arithmetic leaves, symbolic internal binding, SONAME, dependencies and SDK
runpath before atomic publication. The adjacent .mdslc-private directory
contains inspection receipts, not importer inputs.

Use distinct library and entry names. Keep all DSOs loaded for the lifetime
of every result, owning observation and borrowed source string. Public
result method resolution is shared by same-SDK DSOs. A trusted consumer,
matching headers and ordinary trusted native loader are required; no
interposition, mixed SDKs, ABI stability, arbitrary plugin loading, automatic
cross-module optimization or post-install tamper resistance is claimed.
Eligible graphs can request one checked optimization:
[`project-broadcast`, `reuse-last-use` or `project-then-reuse`](GENERAL_TENSOR_EXECUTION_V1.md#project-first-then-reuse-elsewhere),
[`fuse-map-sum`](GENERAL_TENSOR_EXECUTION_V1.md#strict-mapped-sums),
[`fuse-map-chain`](GENERAL_TENSOR_EXECUTION_V1.md#strict-adjacent-map-chains),
[`fuse-broadcast-reduction`](GENERAL_TENSOR_EXECUTION_V1.md#fuse-across-an-interior-broadcast),
[`carry-reductions`](GENERAL_TENSOR_EXECUTION_V1.md#carry-one-strict-reduction),
[`unroll-iterate`](ITERATE_SCALAR_V1.md#expand-short-static-steps) for strict
scalar or dense steps with at least one literal count in 1…8,
[`vectorize-iterate`](ITERATE_SCALAR_V1.md#pack-independent-coordinates)
for independent dense coordinates, including dynamic counts,
[`slice-iterate`](ITERATE_SCALAR_V1.md#advance-one-row-at-a-time)
for coupled right-edge steps only (rank 2–8), or
[`stream-columns`](GENERAL_TENSOR_EXECUTION_V1.md#stream-independent-contraction-columns)
for dense contractions with a free final RHS axis throughout.
All three fusion policies also accept [input-order traversal](GENERAL_TENSOR_EXECUTION_V1.md#traverse-a-mapped-sum-in-input-order)
when at least one fused sum drops a non-final axis.

A [fixed tensor field](ITERATE_SCALAR_V1.md#use-a-fixed-field) requires
`--optimization none` and standard owned lifetimes throughout its region.
[Coupled contractions](ITERATE_SCALAR_V1.md#couple-coordinates-with-a-contraction)
also use owned lifetimes. If all iterations are coupled, producers may
request [inner reduction carries](ITERATE_SCALAR_V1.md#carry-the-inner-reduction).
For iteration with scalar invariants only, [retirement alone](ITERATE_SCALAR_V1.md#drop-dead-outer-handles)
is available at producer compilation for a region containing a dense step
under the default schedule. Alternatively, [borrow eligible seeds](ITERATE_SCALAR_V1.md#borrow-dense-seeds)
with the default schedule, expansion or packing. Do not combine these
lifetime flags for iteration.

For general tensor code **without iteration**, select lifetime options at
**producer** compilation. [`--retire-temporaries`](GENERAL_TENSOR_EXECUTION_V1.md#early-release-of-dead-private-handles)
can shorten private handle lifetimes except with carry.
[`--borrow-inputs`](GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs) works only with
`none`, `fuse-map-sum`, `fuse-map-chain` or `fuse-broadcast-reduction` and
at least one eligible read.
Request both only if a separate private owner can still be retired.
The caller keeps the same signature and must keep buffers live, with no changes
except region publications, until return. No input loan escapes through
`Result` or its owning observations.

Raw MLIR-native -c, GEMM scheduling requests, accelerator kits and extra
producer definitions are outside this profile. Other modes retain their gates.

## Local evidence

Compiler changes through ecfcc1d. Relocated Release, no OpenBLAS. Two region
libraries, two separate host objects and both link orders passed, including
ownership after source Result destruction and a failed publication. Against
the pinned PyTorch CPU 2.12.0 build the optional unreduced rank-four MSE
sample passed five differential cases and nine explicit refusals. No ATen
dispatcher replacement. Local SHA-256 receipts for that run:

- libmse.so: 6e734383a874047d423c9dff5205fb15a212da92966998778607d0cd49b7cd55
- consumer object: fc43674592236ff5a5bb2621c2d542d7902696734467c503150240be33eb3569
- executable: 41aceab2d862914918e2431f5b4d8ec7d6312827e73954e6d87b5858fe970284
