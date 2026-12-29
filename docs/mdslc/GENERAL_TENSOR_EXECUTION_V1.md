# Index-driven region math (experimental, Linux x86-64)

Use the exact LLVM/Clang/MLIR 21.1.8 scalar installation, experimental regions
enabled. Example (also a standalone oracle with a main):

```
mdslc-region compiler/tests/typed_math/general_bound.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict -o new-program
./new-program
```

The frontend admits explicit, contiguous row-major host `tensor_view<float,R>`
reads with R=1..8 compile-time axes and dynamically checked extents. R=0
storage snapshots are distinct from ordinary f32 SSA. R=2 retains the matrix
value. This is neither a strided-view API nor runtime-dynamic rank.

A [scalar step can evolve each coordinate](ITERATE_SCALAR_V1.md#lift-a-scalar-step-over-tensor-state)
with the original dynamic shape and an explicit invariant. It changes no
other coordinate. Use generated-strict with the default schedule.
With scalar invariants, see [short expansion](ITERATE_SCALAR_V1.md#expand-short-static-steps),
[coordinate packing](ITERATE_SCALAR_V1.md#pack-independent-coordinates),
[borrowing](ITERATE_SCALAR_V1.md#borrow-dense-seeds) and
[early release](ITERATE_SCALAR_V1.md#drop-dead-outer-handles) for exact
eligibility. A [coupled contraction](ITERATE_SCALAR_V1.md#couple-coordinates-with-a-contraction)
instead reads the previous **whole state**. Except for its inner reduction
schedule below, the remaining policies do not admit iteration.

The executable graph needs at least one supported mathematical operation.
Reads, publications and observations alone do not qualify. An otherwise
legacy GEMM-only graph cannot acquire vector I/O by adding a vector
descriptor. See the [graph refusal tests](../../compiler/tests/mlir_native/proposal_test.cpp).

- Add, subtract, multiply, divide: same-shape tensors or a right-hand f32
  scalar. Square root preserves the input shape. No implicit rank promotion.
- `broadcast<I>(x,like,...)` matches x's complete shape to contiguous axes
  starting at I in a strictly higher rank and replicates over other axes.
  The pattern never reads like's elements. Its source value must exist.
- `sum_axis<I>` removes exactly one axis from rank >=2. Full sum folds
  flattened row-major order into f32 SSA. Start at +0.
- `contract<I,J>` removes matching axes I and J, concatenates remaining
  left axes then remaining right axes, and folds products in increasing
  contracted index from +0. Output rank 1..8; use dot for vector-vector.
  One axis, no implicit batch or transpose. No contraction of multiply/add
  into FMA or reassociation. All these operations require strict_f32.
- Full `max` and `max_axis<I>` use the same axes/order as sum. Start at
  negative infinity; propagate NaNs and prefer positive zero. Do not rely
  on adding no fast-math flags alone: the lowered maximum recurrence also
  needs its loop order protected from the LLVM vectorizer.
- `select_cmp<Predicate::less>(a,b,t,f,...)` eagerly selects f32 bits from
  two existing tensors. All four shapes must agree, even when empty. Also
  supports less_equal, equal, not_equal, greater and greater_equal.
  Only not_equal is true on unordered comparisons. No standalone mask,
  short-circuiting, implicit broadcast or new control flow.
- `swap_axes<I,J>` exchanges distinct axes. `reshape_like(x,like,...)`
  preserves flat row-major order, requires equal element counts, and uses
  only the shape of like. Both preserve f32 bits in fresh storage. Neither
  is a promise of a strided or zero-copy view.
- Arithmetic, square root and exponential also compose directly on f32
  SSA (including reduction results). Use `Numerics::strict_f32` except
  on `exp`, which **requires** `Numerics::host_libm_f32` and calls host
  expf with caller errno and FP environment restored. No cross-libm bit
  equality, correct rounding of exp or relaxation of other operations.

The verified Program owns operand types, axes, shape obligations and ordered
effects. The original MLIR witness remains immutable. In the executable
derivation, the new general kit has **one** strong arithmetic slot beyond
the existing scalar/GEMV/GEMM closure. A private signature encodes operation,
ranks and axes, not extents, schedules or execution authority. Source frontiers
point to distinct checked applications of authenticated bodies. Equal recipes
share code, never values. Each checked invocation binds site and signature.

The session checks shapes, result footprint (including disappearing zero axes),
FP state and private destination before invocation. No noalias from descriptor
identity. Most dense recipes start directly at memory-DPS Linalg generic with affine
maps and explicit reduction iterators; upstream loop, SCF, Arith/Math, MemRef
and LLVM conversions lower the actual transported bodies. The map
fusion policies below run One-Shot Bufferize. None require a Transform script here.
Contiguous descriptors are expanded
at the private boundary. Scalar bodies return f32 directly. There is no
imported execution, dynamic callback or fallback. The private v2 slot's optional
pointer array carries the two eager arms for selection or the smaller weight
and a null slot for a bridged reduction; old kits are not interchangeable.

On a CPU-only scalar installation, `--optimization reuse-last-use` may
consume a unique, dead private binary-map lhs, not an external resource.
It requires the general tensor path **and** an eligible site. For example,
a rank-one add/multiply-only graph may execute normally but cannot request
reuse merely because its lhs is dead. This does not eliminate mandatory
checks, reorder effects or fuse reductions. See [gates](agent-reports/reuse-gating-v1.md)
and [paired measurements](../performance/cpu/last-use-mse-20261212.md).
For separate host compilation use [the shared SDK](REGION_SHARED_SDK_V1.md).

## Checked projection instead of an expanded temporary

Use `--optimization project-broadcast` with a CPU-only scalar installation
and baseline MLIR-native generated-strict. It is separate from last-use
reuse. This is a source-derived indexing choice, not a new mathematical op:

```cpp
auto expanded = m::broadcast<1>(v, x, m::Numerics::strict_f32);
auto result = m::sub(x, expanded, m::Numerics::strict_f32);
```

For shape [P,N,D] and a length-N vector, the derived Linalg map reads
`x[p,n,d]` and `v[n]` directly. The second input map is `(p,n,d) -> (n)`.
This also works for addition, multiplication and division, with an adjacent
RHS broadcast of any admitted lower rank and offset. No operand exchange,
algebraic cancellation or floating-point relaxation.

The original Program and witness keep *both* operations. Only a single-use
broadcast whose shape source is the very same SSA value as the binary lhs
is eligible. No other uses, including shape-only references. The first
checked branch validates shape, footprint, candidate and FP environment.
It creates no dense output, does no replication and cannot fail to allocate
a nonexistent temporary. The second revalidates the axes, allocates a fresh
checked result and calls the exact projected body. Both retain their
source locations and sticky failure order. No intermediate can escape.
At least one eligible pair is required. Other sites retain their ordinary
lowering; there is no fallback from a refused request.

[Guard tests](agent-reports/projected-map-adapter-v1.md) ·
[Admission and substitution tests](agent-reports/project-broadcast-gating-v1.md) ·
[Example](../../compiler/tests/typed_math/projected.mdsl).
In packed attention 9→10, 15→16 and 19→20 qualify. Site 11 uses a different
shape source and site 21 feeds the left operand. Logical output storage
avoided is `4*S*B*T*(D+2)` bytes of dense elements for this expression.
That is not a measurement of allocator overhead or memory traffic.
See the [controlled latency comparison](../performance/cpu/packed-attnres-projection-20261212.md).

## Project first, then reuse elsewhere

`--optimization project-then-reuse` is one explicit opt-in on the same
scalar route. It requires **both** an eligible adjacent projection and
at least one remaining eligible take. Repeating the option is an error.
Neither single policy changes, and no policy is selected automatically.

Project each eligible producer at p, keep its guard, and use fresh storage
for its map at p+1. This extends the small tensor's lifetime through p+1.
Earlier takes were already excluded by its use at p; there is no intervening
site. Only the other maps can consume their last-use private lhs. This
reasoning does not extend to nonadjacent projections or host control flow.
The source binding records both ordered site lists. Execution retains the
same checks, effect order and sticky failure rules, not identical physical
allocation counts or failure on the same allocator call.

For packed aggregation the guard sites are 9, 15 and 19 and the takes are
6, 7, 12 and 22. Sites 16 and 20 **cannot** also take a destination.
See the [filter bank](../../compiler/examples/filter_bank/README.md) for
the analogous decision when an earlier publication aliases a later read.

## Strict mapped sums

Request `--optimization fuse-map-sum` with MLIR-native generated-strict,
baseline shims and no tiles on a CPU-only scalar installation. The driver
requires at least one adjacent pair like this (x and y are rank-two values):

```cpp
auto products = m::mul(x, y, m::Numerics::strict_f32);
auto per_row = m::sum_axis<1>(products, m::Numerics::strict_f32);
```

The first operation must be an equal-shape tensor/tensor add, sub, mul or
div. The only use of its result must be the next full sum or single-axis
sum. A later use, including as a shape or selection operand, disqualifies
that pair. No scalar RHS, max, intervening observation or second
`--optimization`. The original Program and witness are unchanged.

The producer still checks both operands at its own frontier. The consumer
checks its result footprint separately, including when removing a zero
axis, and uses the two original immutable inputs. The private mapped value
needs neither a handle nor an allocation. Its allocation failure therefore
does not have to occur; failures of **remaining** operations still stop the
region in order without rolling back earlier publications or observations.

The issuer transports two tensor-SSA Linalg operations per distinct pair
recipe. Upstream Linalg fuses the checked SSA edge; One-Shot Bufferize must
yield the supplied fresh destination without extra allocation or copying.
The lowered fold keeps the reduction order, positive-zero seed and
separately rounded map and add. The source binding covers the map frontiers
and both the original structured and fused stages. No arbitrary imported
MLIR executes. For some low ranks this explicit request changes the whole
graph from a fixed kit to the general kit; a timing difference would not
isolate fusion alone. See the [end-to-end test](../../compiler/tests/typed_math/map_sum.py).

## Strict adjacent map chains

On the same CPU route, `--optimization fuse-map-chain` asks for at least
one run of **two to eight arithmetic operations**. For example:

```cpp
auto grid = m::broadcast<1>(bias, x, m::Numerics::strict_f32);
auto delta = m::sub(x, grid, m::Numerics::strict_f32);
auto square = m::mul(delta, delta, m::Numerics::strict_f32);
auto sums = m::sum_axis<1>(square, m::Numerics::strict_f32);
```

- Start with a dense f32 tensor/tensor add, sub, mul or div (`X op Y`).
  A following binary map uses the previous rounded value twice, combines
  it with X or Y in either order, or uses a scalar f32 SSA value on the
  right. A final full or single-axis sum counts toward the limit.
- Each intermediate may feed only the very next operation. A later use,
  even for shape, ends the run. Scan left to right, taking maximal legal
  runs. A longer run or two distinct scalar operands within one run
  rejects the request. Equal addresses do not imply the same SSA value.
- If Y is the immediately preceding broadcast of a smaller tensor like X
  and has no other use, index that smaller tensor directly. The same
  applies with X broadcast like Y **only** when the region ends with
  publication or observation before completion and input borrowing is
  **not** requested. Otherwise X stays materialized: removing it can
  eliminate the last qualifying temporary or displace every input loan.
  The broadcast does not count toward the arithmetic limit. A projected
  left operand stays on the left, including for subtraction and division;
  [this example](../../compiler/tests/typed_math/oriented.mdsl) uses both orders.
- Each source check remains ordered. Only the terminal computes the
  chain, into a fresh result. The mapped-sum allocation qualification
  applies. No distinct allocation is promised for a virtual value.

Look for `fused_map_frontiers` and, if projected, `projected_broadcast_frontiers`
in the binding. Check the actual structured, fused and scheduled tensor IR
beside the issued object. This is not reassociation, FMA, or a speed claim.
See [mixed operands and effects](../../compiler/tests/typed_math/mixed_run.mdsl).

## Fuse across an interior broadcast

Use `--optimization fuse-broadcast-reduction` for a different case from
`fuse-map-chain`. In the [weighted panel](../../compiler/examples/weighted_panel/panel.mdsl),
the square supplies both the **shape** of the weight grid and the **data**
multiplied by that grid. Materializing the square is not required to check
that shape: the subtraction first checks both dense inputs, and each map
preserves the shape of its lhs. Neither temporary needs a buffer.

- Match 2–7 adjacent strict f32 add/sub/mul/div maps plus a final `sum` or
  `sum_axis`. Start with a tensor/tensor map. Keep the previous result P
  on the left. The right operand can be P itself or one shared scalar SSA
  value. Exactly once, place `grid = broadcast<I>(W, P, ...)` immediately
  before `map(P, grid, ...)`, with W smaller and its axes matched exactly.
- P at this pair can have just those two uses, and the grid just that
  one use. All other internal map results feed only the next operation.
  A later use (including an extent query) or an intervening effect cuts
  the match. Scan in source order and skip matched sites. A longer prefix
  may stay materialized while a legal suffix qualifies. No match rejects
  the request. This policy does not select unrelated map chains.
- Keep each map and broadcast check at its source site, including for
  empty shapes. The checked full-shape lhs stands in for P's dimensions.
  Compute only at the reduction: project W, preserve every intermediate
  rounding, start at +0 and add in order. The allocation qualification for
  mapped sums still applies. There is no publication or loan of P or grid.

Check `bridged_broadcast_frontiers` (a subset of
`projected_broadcast_frontiers`), `fused_map_frontiers` and the reduction's
entry in `tensor.ll.sites.txt`. In the panel the first five math sites
(4–8) become guards, 9 computes the weighted reduction and 12 still reads
the resulting energy. See [the two-signature example](../../compiler/tests/typed_math/bridge_mixed.mdsl).

## Traverse a mapped sum in input order

With `--optimization fuse-map-sum`, `fuse-map-chain` or
`fuse-broadcast-reduction`, add
`--mapped-sum-input-order` to traverse each eligible fused fold in dense
input order. For example, a product of two [B,R,D] inputs reduced over R
visits B,R,D instead of B,D,R. Consecutive D elements can contribute to
independent outputs; each output still accumulates from +0 in increasing R
order with separate f32 arithmetic. The schedule may revisit output storage
more often. It does not guarantee SIMD or lower latency.

Only sums over a **non-final** axis at the end of a fused run qualify.
Other operations, including full sums, stay on their existing schedules.
No eligible consumer means rejection. Private handle retirement remains
independent. In `source-pattern.manifest`, `mapped_input_frontiers` lists
the sum sites, not the guarded producers in `fused_map_frontiers`.
The compiler uses Linalg interchange after bufferization, rechecks maps,
loop coordinates and arithmetic, and binds the schedule and lowered bytes.
See the [execution checks](../../compiler/tests/typed_math/mapped_input.py).

## Carry one strict reduction

Use `--optimization carry-reductions` with MLIR-native, generated-strict,
baseline shims, a scalar CPU installation and a fresh executable or
`--shared-region` output. No `-c`, program mode, tiling, retirement or
second optimization. This is an explicit schedule request, not a numerical
permission or a change to candidate dispatch.

- Carry the used normal or transposed GEMV body. In general tensor lowering,
  carry each dense contraction, single-axis sum and full **rank-one** sum.
  An iteration is eligible only if every iteration in the region uses
  [one whole-state contraction](ITERATE_SCALAR_V1.md#carry-the-inner-reduction).
  The inner fold, not the time loop, receives the scalar accumulator.
  Deduplicated bodies keep all one-based source sites. The request must
  select at least one eligible operation. A standalone vector sum in the
  fixed vector kit is not promoted. DOT, maxima, higher-rank full sums and
  GEMM are not rewritten.
- After conversion to loops, [match the complete fill and fold](../../compiler/lib/mlir/StrictReductionCarry.cpp).
  Use an SCF loop argument for the exact f32 accumulator starting at +0,
  yield the original add result in ascending order and store once per
  free coordinate. Multiplication, where present, still rounds separately.
  Recheck the result before lowering. The destination is private and fresh;
  there is no assertion that external inputs are disjoint. No snapshot,
  allocation, failure check, publication or observation is moved or removed.
- Check `carried_reduction_frontiers` in the source manifest and inspect
  the corresponding scheduled body. The [example](../../compiler/tests/typed_math/carry_reductions.mdsl)
  carries sites 3,6,7,8,12,13. Empty output and zero-length reduction
  tests cover the existing runtime shortcuts, not physical loop execution.
  This schedule need not be faster.

## Stream independent contraction columns

On the same strict CPU pipeline, try `--optimization stream-columns`
instead of carrying an accumulator. Use a source-issued executable or
shared region, standard owned inputs, no other schedule or lifetime
flags. This is a request for the general dense `m::contract` path, not
a change to GEMM, GEMV or a provider.

- At least one such contraction must occur. In **every** such site,
  the **last** axis of the right operand must survive the reduction.
  `contract<0, 1>(weights, samples, …)` qualifies for [K,R] × [B,K,C]
  → [R,B,C]. Contracting axis 2 of samples would not.
- Every iteration must be a [whole-state contraction](ITERATE_SCALAR_V1.md#carry-the-inner-reduction)
  satisfying the same rule, even at zero trips. For a fixed matrix on
  the **right**, reduce its axis 0. On the **left**, either orientation
  works if the state on the right has rank at least two.
- The issued Linalg interchange changes the final two loops from
  `for j: for k:` to `for k: for j:`. It does not transpose the operands.
  Independent j coordinates read contiguous RHS data and update a
  contiguous row of the private result. Every element still starts at
  +0 and accumulates in increasing k with separately rounded FP32
  multiply and add. The whole previous state, time loop, check sites,
  visible storage and observation order remain unchanged.
- Look for `streamed_contract_sites` in the source manifest and
  `schedule=stream-columns-v1` in `tensor.ll.manifest`. Check the
  scheduled subscripts and linked instructions. This can increase
  accumulator traffic; it promises neither SIMD nor a speedup. The
  [station example](../../compiler/tests/typed_math/contract_stream_user.mdsl)
  has sites 3, 7 and 9 with an intervening checkpoint and late read.

## Borrow inputs

Add `--borrow-inputs` once to a CPU-only scalar MLIR-native `generated-strict`
executable or `--shared-region` build. Use baseline shims. **With iteration**,
see [dense seed requirements](ITERATE_SCALAR_V1.md#borrow-dense-seeds) for
accepted schedules and exclusions. **Without iteration**, select
`--optimization none` (default), `fuse-map-sum`, `fuse-map-chain` or
`fuse-broadcast-reduction`. All three fusion options also accept
[`--mapped-sum-input-order`](#traverse-a-mapped-sum-in-input-order) for a
qualifying non-final axis. No `-c`, program mode, tiles or other
optimization. Borrowing alone does not promote fixed recipes such as a
standalone vector sum to general tensor math.

`fuse-map-chain` may borrow the two original inputs of an unprojected tensor-only
run, independently of one another. For example, in `d = x - y; q = d * d`
both reads must remain valid through the square, even though their last
explicit occurrence is the subtraction. An input to a projected run or a
run capturing a scalar stays owned. This does not prevent another eligible
read in the same region from borrowing.

The distinct `fuse-broadcast-reduction` path can borrow either full-size
input through the **reduction**, including when there is a scalar capture.
The smaller aligned input stays owned. No loan is inferred from the
absence of a grid or intermediate allocation.

By default general tensor reads copy their inputs. With the flag, the
compiler considers each rank 1–8 read separately. It must have at least one
use, and **every** use must be a read-only input to checked general tensor
math before the next publication. Both arms of `select_cmp` count. Using the
value in a dimension getter, publishing it directly or passing it to GEMM,
GEMV or DOT disqualifies that read. Ineligible reads keep their snapshots;
no eligible read means rejection. Rank-zero reads still produce scalars.

```sh
mdslc-region compiler/tests/typed_math/borrow_masks.mdsl --region pipeline \
  --pipeline mlir-native --candidate generated-strict \
  --optimization fuse-map-sum --borrow-inputs -o new-loan
./new-loan
```

In `new-loan.mdslc-private/source-pattern.manifest` expect
`borrowed_tensor_reads=1:6` (one-based `read:last-use` pairs). The
[input](../../compiler/tests/typed_math/borrow_masks.mdsl) is needed through
the fused sum at 6, not just the product check at 5. The scalar output at
7 may overlap it. In contrast, [map_sum.mdsl](../../compiler/tests/typed_math/map_sum.mdsl)
needs both reads after `publish(x, Early)`: neither can be borrowed, even
if the caller supplies disjoint buffers.

The [read-time value](FOUNDATION_RESOURCE_DECISION_V1.md#semantic-contract-selected-for-the-adapter)
does not change. Keep the backing objects live throughout the call; no
outside code, including allocator hooks, may modify or invalidate them.
Only the region's publications may write them. Every publication, even
empty or scalar, ends all current loans. Later reads see the new contents
through any alias. Observations still own snapshots and do not end loans.

The runtime checks requested shape then descriptor at the original read,
copies dimensions and borrows the payload without allocating a snapshot.
Consumers check the issuing session and publication count. Removing that
allocation can change whether or where allocation fails. Required checks
stay ordered and the first failure preserves earlier effects. No caller buffer
becomes a scratch destination. See the [mixed-read controls](../../compiler/tests/typed_math/borrow_inputs.py).

## Early release of dead private handles

`--retire-temporaries` is a separate opt-in for MLIR-native
`generated-strict` general math with baseline shims. Keep
`--optimization none` or select one eligible general tensor policy. Not with
`carry-reductions`, a fixed low-rank kit, output tiling or
a provider. A request with no eligible handle is an error.

With **both** lifetime flags, first select eligible loans, then retire only
remaining private owners. Flag order does not matter. Both actions must
apply: for example, a rank-four read followed only by a full sum and scalar
publication leaves no owner to retire after borrowing. In contrast, add
`--retire-temporaries` to the `borrow_masks.mdsl` command above (use a new
output path). Expect the same `1:6` loan and
`retired_tensor_handles=4:2,4:3,6:4`. The last reset follows the scalar
load at 6. Both lists are bound to this issuance. A borrowed handle is
never passed to the reset function, even after its last use.

Lifetimes come from the **realized** checked control graph, not source
variable spelling. Shape getters, both arms of eager selection and
operands redirected by projection or fusion are uses. A take moves a
handle; it is not also a retirement. Scalar SSA, unmaterialized results
and handles needed at the final operation have no extra reset.

On success, after any scalar result load, reset the dead owning handle.
Check the ordered schedule against SSA uses and MLIR liveness. The
manifest binds `retired_tensor_handles` as `after:producer` pairs (one-based
frontiers). On failure, leave through the usual sticky exit. No arithmetic,
check, read, publication or observation is removed. Resetting a reference
does not release a still-owned payload. This can change private allocation
pressure and does not guarantee a reduction in RSS or latency.

[Counterexamples and memory oracle](agent-reports/retirement-controls-v1.md).

## Runnable compositions

For an independent host application see the [filter bank](../../compiler/examples/filter_bank/README.md):
one rank-four by rank-three contraction, a late potentially overlapping
read, broadcast and three ordered axis reductions. Two ordinary C++ callers
link against each [issued shared library](REGION_SHARED_SDK_V1.md).

Replace the source path in the command above with any of:

- [Packed Attention Residuals](../../compiler/examples/experimental/attention_residuals.mdsl):
  RMS normalization, query projection, shifted softmax and weighted sum of
  the original history. [Scope and oracle](agent-reports/axis-max-exp-and-packed-attnres-v1.md).
- [Peak metering bill](../../compiler/examples/experimental/peak_bill.mdsl):
  a rank-six interval ledger with a rank-three tariff. Run as above both
  with and without `--optimization project-broadcast`. The executable
  compares against a separate integer calculation. A later tariff shape
  mismatch must preserve the earlier daily publication and observation,
  even if the interval axis is empty.
- [RMS gate](../../compiler/tests/typed_math/general_unseen_scalar.mdsl):
  scalar SSA between rank-four reductions, snapshots and a final map.
- [Calibrated spectral flicker](../../compiler/examples/experimental/calibrated_flicker.mdsl):
  an independently authored detector built from projection, variance, clipping,
  drift and thresholding. The reference visits tracks in sensor coordinates.

[Admission review](agent-reports/general-tensor-admission-v1.md) ·
[Runtime review](agent-reports/general-tensor-runtime-v1.md).
CTest: `general_(unavailable|strong_slot)|native_(general|map_sum|map_pair|map_chain|root_maps|scalar_chain|project_chain|bridge|retirement|borrow_inputs|iterate|carry_reductions)_proposal|typed_math_(axis|closure|general|reuse|shared|map_sum|map_pair|map_chain|root_maps|scalar_chain|project_chain|bridge|retirement|borrow_inputs|iterate|carry_reductions)`.
Independent programs exercise ranks 4, 5, 6 and 8, not all signatures. Tests
check source and installed paths, sealed recipe substitutions, executable
edges, numerical oracles, aliases and failure prefixes. No new accelerator,
hybrid, scalar-schedule variants or public stability guarantees.
