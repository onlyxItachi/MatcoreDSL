# Writing a mathematical region in C++

Start with [row distances](../../compiler/examples/row_distance/README.md):
one declaration, one `.mdsl` definition and one ordinary C++ caller with an
independent check. A region is a named C++20 function describing **what**
to compute. The host allocates storage, chooses sizes, calls it synchronously
and checks the returned `Result`. No Python, special array class or hand-written
MLIR. The language and ABI are experimental.

## Pick an execution route

For new dense math use an [installed SDK](REGION_COMPILER_V1.md#build-and-install)
with experimental regions enabled, Linux x86-64, coherent Clang/LLVM/MLIR
21.1.8, scalar CPU-only Release (no OpenBLAS or accelerator kits).
For a single file with `main`, from the repository root and with `sdk` set
to that install prefix:

```sh
set -eu
out=$(mktemp -d)
"$sdk/bin/mdslc-region" compiler/examples/experimental/typed_projection.mdsl \
  --region pipeline --pipeline mlir-native --candidate generated-strict \
  -o "$out/demo"
"$out/demo"
```

Expect `score = -11.5`. The [source](../../compiler/examples/experimental/typed_projection.mdsl)
mixes a scalar snapshot, tensor maps, GEMM, GEMV and DOT. `--region` names
the definition (namespace-qualified if needed). `--pipeline` selects the
compiler path and `--candidate` selects an implementation. Neither changes
numerical permissions. Use both flags as shown for general math. The default
[hybrid route](REGION_COMPILER_V1.md) uses rank-two `Storage` GEMMs and
supports [bounded shape branches and pure helpers](EXPERIMENTAL_REGION_FRONTEND_V1.md).
It does not accept `tensor_view`. The mutating `mdslc++` API in `<matcore/mdsl.h>` is separate.

## Write the body

Include the SDK's `<matcore/region.h>`. Use `namespace m = matcore::mdsl;`.
Define a free function in the main `.mdsl` file, with named by-value parameters,
one direct `MATCORE_REGION` marker, `m::Result` return and plain `noexcept`.
Here's the [example](../../compiler/examples/row_distance/region.mdsl) with its
[aliases and declaration](../../compiler/examples/row_distance/api.h):

```cpp
#include "api.h"

MATCORE_REGION
m::Result row_distance(Matrix points, Vector reference, Vector distances,
                       Shape rows, Shape columns, Shape length) noexcept {
  auto x = m::read(points, rows, columns);
  auto v = m::read(reference, length);
  auto grid = m::broadcast<1>(v, x, m::Numerics::strict_f32);
  auto delta = m::sub(x, grid, m::Numerics::strict_f32);
  auto square = m::mul(delta, delta, m::Numerics::strict_f32);
  auto sums = m::sum_axis<1>(square, m::Numerics::strict_f32);
  m::publish(sums, distances);
  m::observe(distances);
  return m::complete();
}
```

Name each intermediate once. Use direct calls, one initialized local per
declaration and exactly that final return. Include at least one supported
math operation. Keep ordinary C++ loops, branches, helpers, macros,
callbacks, pointer access, assignments and host arithmetic out of MLIR-native
regions. For repeated updates see [iteration](ITERATE_SCALAR_V1.md):
a named, statically bound step describes a closed mathematical body, **not**
a callable host helper. Define the step in the same TU as the region;
the [separate caller](../../compiler/examples/iterate_library/README.md)
does not declare or invoke it. A pointwise step can take a shared float or
a [fixed value of identical shape](ITERATE_SCALAR_V1.md#use-a-fixed-field).
For a [coupled contraction](ITERATE_SCALAR_V1.md#couple-coordinates-with-a-contraction),
the step takes the entire previous value and a fixed square matrix.
With tensor invariants start without optimization or lifetime flags. Only if
all iterations are coupled steps, you can request
[an inner carry](ITERATE_SCALAR_V1.md#carry-the-inner-reduction).
When all contract on the right at ranks 2–8, compare with
[`slice-iterate`](ITERATE_SCALAR_V1.md#advance-one-row-at-a-time) for a
single row of scratch. See the [power example](../../compiler/examples/iterate_power/README.md).

## Bind shapes and values

- `m::tensor_view<float,R>` describes caller-owned contiguous row-major host
  storage. Rank is fixed at compile time. For R=1…8 use
  `{ptr, {d0, ...}, capacity, access}`; for R=0 use `{ptr, capacity, access}`
  for **one** float. Capacity is in float elements. Access defaults to
  `m::Access::read_only`; publish requires `m::Access::read_write`, even
  for empty output. The caller guarantees live initialized float objects,
  truthful capacity, lifetime and race freedom. Descriptors may overlap.
- `m::read(view, d0, ...)` gives the immutable contents **at that read**,
  not necessarily a private copy. Supply one requested extent per axis,
  matching the descriptor. Use `m::Shape` parameters,
  exact nonnegative integer literals or previously bound dimensions:
  `auto n = m::extent(x, 1);` (in-range literal axis), or `m::rows(x)` and
  `m::cols(x)` on matrices. Rank two yields `m::Value`; ranks 1 and 3…8
  yield `m::tensor_value<float,R>`. These are source-only math values.
  `m::Storage{ptr, rows, columns, capacity, access}` also reads as a matrix.
- `m::read(scalar_view)` takes no dimensions and yields a scalar `float`,
  not a view. A by-value `float` parameter supplies a scalar directly.
  Scalar results publish to rank-zero views. Don't use a length-one vector
  as a scalar.
- Every extent must fit a nonnegative signed 64-bit index, even if another
  axis is zero. Element count, byte range and capacity are checked too.
  A zero axis makes a tensor empty; consuming that axis can still produce
  a nonempty result. Known contradictions can fail compilation; dynamic
  obligations are checked where the operation executes.

## Compose the math

Axes start at zero. Specify only the shown axes or predicate as template
arguments; let C++ deduce the rest. In the table, `x`, `y`, `t`, `f` and
`like` are dense values. Use the explicit final argument `m::Numerics::strict_f32`
except on `exp`. For example, `auto y = m::sqrt(x, m::Numerics::strict_f32);`.
The table omits the function prefix `m::` and this last argument.

| Call before the numerical argument | Meaning |
| --- | --- |
| `add(a,b)`, `sub(a,b)`, `mul(a,b)`, `div(a,b)` | Two scalars, two identical shapes, or tensor left and scalar right. Elementwise; no singleton expansion. |
| `sqrt(a)`, `exp(a)` | Scalar or elementwise tensor. Only `exp` requires `m::Numerics::host_libm_f32`. |
| `broadcast<I>(x,like)` | Match **all** x axes to contiguous axes starting at I in strictly higher-rank like. Replicate over the remaining axes. |
| `swap_axes<I,J>(x)`, `reshape_like(x,like)` | Exchange distinct axes, or preserve flat order with like's shape (equal counts). Preserve bits; not strided views. |
| `sum(x)`, `max(x)` | Fold the whole tensor in row-major order to a scalar. |
| `sum_axis<I>(x)`, `max_axis<I>(x)` | Fold axis I in increasing order, removing that axis. Input rank ≥2. |
| `select_cmp<m::Predicate::less>(x,y,t,f)` | Choose t's bits where x < y, else f's. All four shapes equal. Both arms already evaluated. |
| `dot(x,y)` | Two equal-length vectors → scalar. |
| `gemv(x,y,m::Orientation::normal)` | Matrix [M,K] × vector [K] → [M]. With `m::Orientation::transpose`, its transpose × [M] → [K]. |
| `gemm(x,y)` | [M,K] × [K,N] → [M,N]. Fresh logical result, no output argument. |
| `contract<I,J>(x,y)` | Sum products along equal axes I of x and J of y. Remaining x axes followed by remaining y axes; result rank 1…8. No implicit batching. |

Additional predicates: `less_equal`, `equal`, `not_equal`, `greater`,
`greater_equal`. Only `not_equal` is true for unordered comparisons.
`like` supplies shape, not contents, but must be a valid prior value.
For example, given [B,N,D] and [N], broadcast at **1** to match N.
Contracting [B,N,D] with [H,D] over **2,1** yields [B,N,H].

Strict f32 uses nearest-even and gradual underflow. Products accumulate
from +0 in increasing contraction index with separate f32 multiply and
add, no FMA or reassociation. Sums start at +0; maxima start at negative
infinity, propagate NaNs and prefer +0 over −0. Empty folds return the
seed. Host `expf` is not a cross-libm bit guarantee. The caller's FP state
(and for exp, errno) is restored on normal return. See the
[math contract](GENERAL_TENSOR_EXECUTION_V1.md) and
[exact signatures](../../compiler/include/matcore/region.h).

## Check the effects

`m::publish(value, dst)` replaces a matching writable destination.
`m::observe(dst)` takes a separate owning snapshot **of storage**, accessible
as `result.observation(0)` for the first one. An earlier read keeps its old
bits; a later read sees intervening writes, including through aliases.

Check `if (!result)` first. Inspect `error()`, `message()`, `failure_location()`
and `failed_frontier()` on failure. Frontiers identify checked steps, not
line numbers. Even unused computations retain required checks. The first
failure stops later work: earlier successful publications and observations
remain (`publication_count()`, `observation_count()`). A failed publication
leaves its own destination unchanged on normal return. No whole-call rollback.
Check `snapshot.valid()`, `rank()` and `extent(i)` before accessing `data()`;
keep the owning handle alive. See the [caller](../../compiler/examples/row_distance/client.cpp).

For the straight-line [rotor ledger](../../compiler/examples/rotor_ledger/README.md),
number checked operations from 1 in source order, even with map fusion.
On success, `failed_frontier()` is 0 and `completed_frontier()` is 14
(`complete()`). A short second output fails at 12: the last successful
step is 11, but `completed_effect_frontier()` is 9, the first observation.
Expect one publication, one snapshot at index 0 and no second write.
These are diagnostics for this body, not stable IDs across edits.

## Link a separate caller

From [`compiler/examples/row_distance`](../../compiler/examples/row_distance/),
set `sdk` to the absolute prefix of a matching scalar CPU Release install.
Build the region above with the default optimization policy
and [its ordinary C++ caller](../../compiler/examples/row_distance/client.cpp):

```sh
set -eu
out=$(realpath -e -- "$(mktemp -d)")
clean() { env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$out" "$@"; }
clean "$sdk/bin/mdslc-region" region.mdsl --region row_distance \
  --pipeline mlir-native --candidate generated-strict --shared-region \
  -o "$out/librow_distance.so"
clean /usr/bin/clang++-21 --no-default-config -std=c++20 -O2 -ffp-model=strict \
  -ffp-contract=off -I"$sdk/include" client.cpp "$out/librow_distance.so" \
  -Xlinker -rpath -Xlinker "$out" -o "$out/client"
clean "$out/client"
```

Expect `PASS`. The library contains the compiled region. The caller uses
the same declaration, links to the library and finds it at run time via
the embedded search path. See [the full example](../../compiler/examples/row_distance/README.md)
for loader checks and alternative policies.

Keep one external region definition per producer. No `main` or other emitted
functions; authenticated scalar steps are retired before linking. Put the
plain prototype in a shared header; annotate only the producer definition.
Compile ordinary callers against the same installed SDK with matching
Clang++, C++ ABI and instrumentation. For a strict f32 host reference,
use `-std=c++20 -O2 -ffp-model=strict -ffp-contract=off` with Clang++.
The region's numerical permissions do not apply to separately compiled
host arithmetic. Link the issued library, set its
runpath and keep it loaded while any result, snapshot or source string
is live. Use fresh output paths, keep the SDK in place after issuance
and reissue after changes. Neither raw `-c` output, imported IR nor the
adjacent `.mdslc-private` receipts are library inputs.
[SDK contract](REGION_SHARED_SDK_V1.md) ·
[Two libraries with CMake](../../compiler/examples/multitu/README.md).

## If it fails

| Symptom or nonexample | Fix |
| --- | --- |
| `m::add(x, 1.0f, ...)`, `x + y`, nested calls | Pass a named float parameter; use one direct intrinsic per binding. |
| `m::extent(x, axis)` with runtime axis; `m::sum_axis<0>` on a vector | Use an in-range literal for extent; use full `sum` on vectors. |
| Valid C++ but missing intrinsic definitions at link | Compile the producer with `mdslc-region`, not ordinary Clang++. Don't copy or shadow the SDK header. |
| `shape_mismatch` despite equal counts | Check each axis at the failing step, including empty inputs. Only reshape compares counts instead of matching dimensions. |
| `insufficient_capacity` or `access_denied` | Check the actual allocation, element count and writable flag; never increase the declared capacity beyond live objects. |

## Optimize only an eligible graph

Start with `--optimization none` (default). General tensor code, including
shared regions, can request **one** of these with baseline shims and no
tiles. The driver refuses an ineligible request. Compare against the same
oracle before measuring performance.

- `reuse-last-use`: a binary map can reuse its left operand's private buffer
  if uniquely owned and no later operand or shape query needs it. Repetition
  (`m::mul(delta, delta, ...)`) is fine. This never reuses a caller buffer.
  Requires [general tensor lowering](../../compiler/lib/codegen/GeneralTensor.cpp);
  a vector add/multiply-only graph is insufficient.
- `project-broadcast`: index the small tensor directly for a single-use
  broadcast immediately followed by a binary map, as in `grid` then
  `delta`. The broadcast must be the right operand; its shape source must
  be the exact left value. Both checks remain.
- `project-then-reuse`: project first; allow reuse at other eligible
  maps. Requires both mechanisms to apply. The projected map itself needs
  a fresh output.
- [`fuse-map-sum`](GENERAL_TENSOR_EXECUTION_V1.md#strict-mapped-sums):
  a tensor/tensor binary map feeds only the immediately following sum.
  In the example `square` feeds the row sum; `delta` can still be
  read twice. The check on the map remains. No faster math is implied.
- [`fuse-map-chain`](GENERAL_TENSOR_EXECUTION_V1.md#strict-adjacent-map-chains):
  combine 2–8 adjacent strict operations starting with a tensor/tensor
  map. In the example the generated loop indexes the bias directly and
  computes `delta` and `square` on the way to the ordered sum. Publishing
  a temporary or using its shape later changes which runs are legal.
  Unlike standalone projection, a chain may also index a single-use
  broadcast on the left. Keep the written operand order. When borrowing
  is requested the left broadcast remains owned so a previously admitted
  loan is not lost.
- [`fuse-broadcast-reduction`](GENERAL_TENSOR_EXECUTION_V1.md#fuse-across-an-interior-broadcast):
  a strict map result defines a broadcast shape and immediately consumes
  that grid on the right, on its way to an ordered sum. For example, the
  [weighted panel](../../compiler/examples/weighted_panel/README.md) can
  skip storing both the square and the expanded weights. Check
  `bridged_broadcast_frontiers` for the eliminated grid.
- [`carry-reductions`](GENERAL_TENSOR_EXECUTION_V1.md#carry-one-strict-reduction):
  use a loop accumulator for GEMV or an eligible one-axis dense reduction.
  A fixed vector sum or DOT alone is not eligible. Check
  `carried_reduction_frontiers`. Do not combine with retirement.
- [`stream-columns`](GENERAL_TENSOR_EXECUTION_V1.md#stream-independent-contraction-columns):
  traverse contiguous output columns inside each reduction step. Every
  general contraction needs a free final RHS axis. Compare against the
  default and carry on the same inputs; do not assume SIMD.

For `fuse-map-sum`, `fuse-map-chain` or `fuse-broadcast-reduction`, try
[`--mapped-sum-input-order`](GENERAL_TENSOR_EXECUTION_V1.md#traverse-a-mapped-sum-in-input-order)
only if a fused sum drops a non-final axis. The row example above drops
the **last** axis, so this request would fail. The [packed aggregation](../../compiler/examples/experimental/attention_residuals.mdsl)
has both: with `fuse-map-sum` the weights-times-values sum over axis 0
qualifies, but the squared-norm sum over axis 3 does not. Check
`mapped_input_frontiers` for the scheduled sums.

General tensor code also offers two lifetime options. You may request
both if at least one read can be borrowed and a separate owned value can
still be retired:

- [`--borrow-inputs`](GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs) with
  `none`, `fuse-map-sum`, `fuse-map-chain` or `fuse-broadcast-reduction`
  lets checked math use eligible inputs directly. Ordinary map chains must
  be unprojected and capture no scalar to borrow. A bridged reduction can
  borrow its full-size inputs through the sum, not its smaller weights.
  In `row_distance` above, `points` is last used by the subtraction and
  `reference` by the broadcast, both before publication. Look for
  `borrowed_tensor_reads=1:4,2:3` in `source-pattern.manifest`. If a read
  is needed across **any** publication it keeps its copy. At least one
  read must qualify. Keep the storage live and let only the region's
  publications change it until the call returns.
- [`--retire-temporaries`](GENERAL_TENSOR_EXECUTION_V1.md#early-release-of-dead-private-handles)
  drops eligible dead private handles before completion. Not with
  `carry-reductions`. This does not shorten the lifetime of your storage.

Legacy `Storage` GEMMs have separate options. In MLIR-native mode the
following are limited to specific two-GEMM executables:
[`--optimization publication-read-forwarding`](PUBLICATION_READ_FORWARDING_V1.md),
[`--optimization strict-fused-pair`](MLIR_NATIVE_STRICT_PAIR_V1.md) (adjacent lhs chain),
[output schedules](MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1.md) (`--gemm-output-tiles M,N`
or `--gemm-output-tiles-peel-n M,N`), `--native-shims optimized` and
[`--candidate generated-strict-avx2`](MLIR_NATIVE_AVX2_V1.md). Don't assume
these options combine. See [hybrid candidates](REGION_COMPILER_V1.md#numerical-permissions-and-candidate-choice)
for other CPUs, optional staged GPUs and GEMM-only
`m::Numerics::reassociate_f32` (permits reordering and FMA within that
GEMM). These are not general tensor options or performance guarantees.
