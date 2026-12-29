# Experimental iteration over scalar or dense state

This is the first narrow case of [algorithmic intent](THREE_LEVEL_INTENT_V1.md).
Two step domains are admitted: [pointwise](#lift-a-scalar-step-over-tensor-state)
and [a single coupled contraction](#couple-coordinates-with-a-contraction).
Neither is a general C++ loop, host callback or device scheduler.
As with other [mathematical regions](WRITING_REGIONS.md), the ordinary C++
source is input to the compiler. Including the header alone is not an
implementation.

## Try it

From the repository root with a matching Linux x86-64
[scalar CPU SDK](REGION_COMPILER_V1.md#build-and-install):

```sh
set -eu
out=$(mktemp -d)
"$sdk/bin/mdslc-region" compiler/examples/experimental/iterate_total.mdsl \
  --region pipeline --pipeline mlir-native --candidate generated-strict \
  -o "$out/iterate"
"$out/iterate"
```

The [example](../../compiler/examples/experimental/iterate_total.mdsl) sums
a rank-four grid. The initial total is 16; three steps with rate -0.5
produce 8, 4, 2. Only the last total is published, into a cell of the
original input. Expect `total = 2`.

```cpp
namespace m = matcore::mdsl;
static float advance(float total, float rate) noexcept {
  auto increment = m::mul(total, rate, m::Numerics::strict_f32);
  return m::add(total, increment, m::Numerics::strict_f32);
}
// In the top-level region body:
auto total = m::iterate(steps, initial, advance, rate);
```

- Pass a nonnegative integer literal through `INT64_MAX` or a direct
  by-value `m::Shape` entry parameter. Larger dynamic counts fail with
  `extent_overflow` **at the iterate site**, not at entry. The check still
  matters when no one uses the result. Count is not a time or work budget.
- In this example seed and invariant are explicit FP32 **values**. Both have already
  been evaluated, including any earlier checked reads. The body is
  verified even when the count is zero. Zero performs no arithmetic,
  forwarding the exact seed (including signed zero and NaN payloads).
- For each step bind `(previous, invariant)` in that order. Return the
  next state. Round each strict operation separately; do not substitute a
  power, a fused multiply-add or a reordered expression. NaN payload
  identity on the zero path is not a new promise about arithmetic NaNs.
- Use one named, static, non-overloaded function definition in the main
  file, as above. Its name is for direct iterate operands only, not host
  calls or aliases. No templates, lambdas, captures or indirect dispatch.
  For a scalar step write one to eight strict FP32 `add`, `sub`, `mul`
  or `div` operations. Division uses the same masked FP scope as ordinary
  scalar division: no reciprocal estimate, no additional checked failure
  for a zero divisor. For example, `s - (c / s)` rounds the division
  before subtraction, with the operands in exactly that order.
  All must feed the single returned result, which must use the state.
  There is no nested control, storage access, publication or host effect.
- Only the outer operation is a checked frontier. The body cannot create
  a checked failure of its own. On failure, prior successful effects
  remain and later effects do not occur. A result neither aliases a
  descriptor nor publishes anything by itself. Observe and publish
  explicitly outside the loop.

Use baseline private shims and either the executable above or a
[separately compiled library](REGION_SHARED_SDK_V1.md). Keep each step
private to the producer TU. The compiler checks and retires its exact
internal definition before the final link; the caller sees only the
ordinary region declaration. See the [two-stage reciprocal example](../../compiler/examples/iterate_library/README.md)
for a published checkpoint and a second, independently counted stage.

Use standard lifetimes and owned inputs throughout a region with a
[fixed tensor field](#use-a-fixed-field) or [coupled step](#couple-coordinates-with-a-contraction).
Keep the default schedule unless [carrying the inner reduction](#carry-the-inner-reduction).
With only
scalar invariants, use the default schedule (`--optimization none`), request
[short static expansion](#expand-short-static-steps) or
[pack independent coordinates](#pack-independent-coordinates). None requests
[seed loans](#borrow-dense-seeds) automatically. The hybrid default,
other optimization policies, destructive
last-use updates and alternate traversal do not gain iteration authority.

### Borrow dense seeds

Add `--borrow-inputs` to any of these three schedules only if **at least
one** recurrence directly uses an [eligible tensor read](GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs)
as its seed. The same all-use rule applies to other tensor reads in that
region. A loan elsewhere cannot qualify a recurrence whose seed must
remain owned. Do not combine with retirement or alternate traversal.

For example, build [this producer](../../compiler/tests/typed_math/iterate_loans.mdsl)
with `--region pipeline --shared-region --pipeline mlir-native --candidate
generated-strict --borrow-inputs`. Expect `borrowed_tensor_reads=1:3,6:7`.
The read at 2 must survive publication at 4 for use at 8. It keeps its
snapshot even when the caller supplies separate descriptors. The read at
6 sees any overlapping writes. Observations and step results always own
their data; a loan never becomes scratch or escapes to the caller.

A positive, nonempty step reads the validated seed into a fresh output
calculation. With zero steps a borrowed seed needs a bitwise copy into
an owner at the iterate site. An empty domain needs only the owned shape.
Removing a read-time allocation can move a resource failure; checks,
publication order and sticky failure do not move. See the [adapter](agent-reports/iterate-borrow-runtime-v1.md)
and [external alias controls](agent-reports/iterations-seed-epochs.md).

### Drop dead outer handles

With **at least one dense lift**, `--optimization none` and default
traversal, `--retire-temporaries` can release dead owning tensor handles
on checked success edges throughout the region. This includes a mixed
scalar and dense program. The compiler rejects the request if there is
no early retirement. It does not combine with any other lifetime or
iteration policy and is unavailable for a scalar-only recurrence.

The inner loop carries FP32, never an owning tensor slot. At zero or on
an empty domain the result takes its own reference to the seed **before**
the seed handle can be dropped. That need not free the backing. Publication
does not imply last use. In the [exposure example](../../compiler/examples/iterate_exposure/README.md)
the first result must outlive its publication and observation: the second
call still needs it. The release ledger reads `2:1,5:2,6:5` (after successful
operation : producing operation). Read the [payload study](../performance/cpu/temporal-lifetime-20261229.md)
for the difference between peak and cumulative storage.

## Expand short static steps

On the same scalar CPU installation, add `--optimization unroll-iterate`
to the MLIR-native generated-strict command for a region containing a
literal count from **1 through 8**. For example, use
`m::iterate(3, initial, advance, rate)` in place of the dynamic call in
the snippet. This is an opt-in code-size budget, not a language restriction
or a prediction that expansion is faster.

- All eligible scalar and lifted sites are expanded. Zero, larger literals
  and parameter counts in the same program keep the general loop. No
  eligible site, alternate lifetime or incompatible schedule means rejection,
  not silent fallback.
- Only a private, rechecked copy sees a constant bound. MLIR's
  [SCF unroller](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/lib/Dialect/SCF/Utils/Utils.cpp#L429-L461)
  expands **time**, not the tensor domain. Each copy takes its state from
  the previous rounded yield and uses the same invariant. The compiler
  checks the ordered operands, strict arithmetic and final yield before
  lowering. It does not form a power, reassociate or contract operations.
- The original source count still reaches the checked call. The private
  entry rejects a mismatched count before executing the specialized body.
  The derivation and `unrolled_iteration_sites` in the bound inspection
  manifest identify each selected frontier and count. Neither that record
  nor an edited MLIR file can issue a program.

See the [mixed-count test](../../compiler/tests/typed_math/iterate_literals.mdsl)
and the [private dispatch challenges](../../compiler/tests/typed_math/iterate_dispatch.cpp).

## What carries the semantics

The frontend binds a declaration, not a function pointer to invoke. The
[Program](../../compiler/lib/ir/ClosedRegionProgram.h) records an isolated
typed body with local state and invariant arguments, ordered definitions,
source sites and a yield. Its original paired MLIR witness remains
inspection-only. A different compiler-issued representation binds real
operands to a checked site, including the count at that position in the
effect trace. The [runtime](../../compiler/lib/runtime/closed_host_v1.cpp)
owns the strict FP scope and private result slot. The
[generated math](../../compiler/lib/codegen/GeneralTensor.cpp) carries
FP32 state in a structured `scf.for`, not repeated entry into a session.
Identical ordered bodies may share code. The dispatch site, count, seed and
invariant are not interchangeable.

## Lift a scalar step over tensor state

The **same named step** may instead take its state from a dense FP32 value
of compile-time rank 1–8 with dynamic extents. Pass the value (for example
from `read`), **not** a storage view. The step's two parameters and return
type are still scalar. One option is an immutable FP32 invariant shared
by every element. For example, inside a region with two
counts, a scalar parameter and a previously read rank-eight tensor:

```cpp
auto rate = m::iterate(warmup, initial_rate, decay, aging);
auto remaining = m::iterate(steps, charges, decay, rate);
auto total = m::sum(remaining, m::Numerics::strict_f32);
```

Here `decay(q, r)` subtracts the separately rounded product `q * r` from
`q`. See the [mixed program](../../compiler/tests/typed_math/iterate_mixed.mdsl)
and a [Newton update](../../compiler/tests/typed_math/iterate_tensor.mdsl)
with overlapping inputs and publications. These test sources need the
[oracle harness](../../compiler/tests/typed_math/iterate.py); the example
above under **Try it** is standalone.
The [standalone exposure example](../../compiler/examples/iterate_exposure/README.md)
checkpoints a rank-five signal between two gain stages, then sums axis 2.

For every coordinate `p`, `next[p] = step(previous[p], invariant)`.
Rank, shape and index identity come from the seed. No coordinate reads
another, no step observes external state, and there are no per-step checked
failures. The compiler can therefore complete **all** steps for one element
before touching the next. The executable uses a Linalg identity map over
the domain with a scalar SCF carry inside. This is not a tensor copy per
iteration. No backend or scheduling choice enters the semantic Program.

After verifying its operands, the site checks the count, including for empty tensors or an
unused result. The source adapter checks candidate, shape and FP environment.
Zero steps preserve the seed's bits. An empty domain does not attempt
`count` trips. In either case the runtime may retain the immutable seed's
storage under another handle. Positive counts on a nonempty tensor use
one fresh output, issued only after successful execution. Allocation
failure there does not erase prior effects. Neither path changes the
original mathematical value or authorizes a later destructive update.

A transition mixing coordinates (such as a stencil or matrix product),
a changing shape, a step index, early exit, or
an observation *inside* the step is outside this lift. Split a computation
at an externally required observation using two explicitly counted stages.
A general tensor backedge will need its own lifetime and failure proof;
a straight-line last use is insufficient.

### Use a fixed field

A dense seed can also take an immutable FP32 **value of the same shape**
as its invariant. Pass the result of a read or another expression, not a
view. The step still takes two floats. At coordinate `p` it receives
`(previous[p], field[p])` on **every** trip. Nothing reads the field
again from its original storage. Even if seed and field are the same
value, only the first argument evolves.

```cpp
// In the region, after reading alpha and base. screen(x,a) computes
// x + (a - x*a) with three separately rounded strict operations.
auto stack = m::iterate(extra, alpha, screen, alpha);
auto composite = m::iterate(stacks, base, screen, stack);
```

The [full source](../../compiler/tests/typed_math/iterate_field_user.mdsl)
publishes and observes the stack before a late background read. An
overlap can change that read, not the previously bound alpha.

- The rank must match. No implicit broadcast. Statically conflicting
  axes fail admission. At the iterate site, unequal runtime extents fail
  with `shape_mismatch` **before** the count check. Equal element counts
  are insufficient. This holds for zero trips, empty tensors, dead results
  and even a step that ignores the second argument.
- Use `--pipeline mlir-native --candidate generated-strict` with baseline
  shims, `--optimization none` and no lifetime or traversal flags. This
  restriction includes other recurrences in the same region.
- This is still an identity-indexed Linalg map with one scalar time loop.
  It cannot exchange information between coordinates. See the
  [rank and failure oracle](../../compiler/tests/typed_math/iterate_field_ranks.py).

## Couple coordinates with a contraction

Use a **whole-state** step when a single fixed linear map changes one
edge of a dense state. Here each of the last two axes is carried unchanged;
the first is mixed by a square matrix:

```cpp
using Grid = m::tensor_value<float, 3>;
static Grid mix(Grid state, m::Value a) noexcept {
  return m::contract<1, 0>(a, state, m::Numerics::strict_f32);
}
// Inside the region, after reading the seed and matrix:
auto result = m::iterate(count, seed, mix, matrix);
```

- Use a named function as above, returning just one strict contraction.
  State type `X` is a dense FP32 value of rank R = 1…8 (`m::Value` for
  R = 2). The second formal is always `m::Value`. The matrix can be
  **left** (`contract<q,0>(a,state,…)`) or **right**
  (`contract<R-1,q>(state,a,…)`), with literal axes and q = 0 or 1.
  Contract the first or last state axis respectively. The surviving
  matrix axis takes its place. The choice of q matters even for square
  matrices. No general permutation or implicit transpose is inserted.
- Both matrix extents must match that state axis. Reject static
  contradictions. Dynamic mismatch fails at the iterate site **before**
  checking the count, even for a dead result, zero trips or an empty axis.
  Use baseline shims and standard owned lifetimes.
- Every trip reads an immutable previous state and the original fixed
  matrix. Start each output at +0; round each product and each addition
  separately in increasing contracted index order. Even one term is added
  to +0. Do not reassociate across trips or substitute a matrix power.
- Zero trips forward the exact seed. An empty state needs no loop.
  Otherwise the implementation checks allocation of an output and,
  only above one trip, one spare at this site. An allocation failure
  does not roll back earlier publications or observations. The compiler
  places the existing structured contraction inside a time loop. It
  chooses the first destination by parity and alternates destinations
  so the last write is to the result. It never overwrites the seed.
  This bound is on **new state payloads** for one operation, not the
  inputs, owning snapshots, full session footprint or a performance claim.

See [the transport producer](../../compiler/tests/typed_math/iterate_contract_user.mdsl)
for both edges. In the [overlap example](../../compiler/tests/typed_math/iterate_coupled.mdsl)
the same immutable matrix seeds and drives the recurrence. Two trips
compute `A * (A * A)`, not repeated squaring. Publication changes a
subsequent read, never the old `A`. To expose an intermediate state,
split the recurrence at a publication; there is no callback per trip.

### Carry the inner reduction

If **all** iterations have a coupled contraction step, try
`--optimization carry-reductions` instead of the default schedule. This
is the [same strict fold](GENERAL_TENSOR_EXECUTION_V1.md#carry-one-strict-reduction)
used by ordinary eligible siblings. It changes the inner reduction, not
the number or order of transitions. Each output starts its own FP32
accumulator at +0 and stores the final sum once. It needs the same
destination and spare. No reassociation, loans or storage reuse across
source events. Even a zero-trip pointwise sibling disqualifies this request.

The compiler isolates the actual paired contraction for Linalg lowering
and verification, then inlines the checked fold with the original matrix,
previous state and destination. The outer time loop still rotates complete
states. Inspect `carried_reduction_frontiers` and
`tensor.ll.scheduled.mlir`: a scalar reduction carry **inside** the
whole-state carry, not a call per trip. See the
[paired tests](../../compiler/tests/typed_math/iterate_contract.py).

#An alternative, [`stream-columns`](GENERAL_TENSOR_EXECUTION_V1.md#stream-independent-contraction-columns),
interchanges the final free coordinate and the fold **inside** each
transition. It retains full-state storage. Never combine the requests.

## Advance one row at a time

Try `--optimization slice-iterate` when **every** iteration contracts a
rank 2–8 state on the right with a fixed matrix. Either matrix axis is
allowed. Use standard owned inputs; no lifetime flags or other schedule.
A left-edge, rank-one or pointwise iteration disqualifies the request,
even at zero trips. This is not a general loop interchange rule.

For shape `[d0, …, dN, K]`, fix all coordinates except the last. Every
element of the next row depends only on this row and the immutable matrix.
The compiler can finish all trips for one row before advancing another:

```text
for each prefix:
    previous = seed[prefix, :]
    repeat count times:
        compute the entire next row from previous, never in-place
        rotate the previous and next roles
```

No per-trip check, callback or externally visible store may be moved
across that traversal. The count and shape checks still happen at the
original site. For a nonempty state with more than one trip, reserve
one full result and just **K floats** of spare payload. Choose the first
destination by parity so every final row lands in the result. One trip
needs no spare; zero trips return the seed. This reduces requested scratch
when there is more than one row, not the size of observations or the
number of arithmetic operations. It does not promise a latency win.

The scheduled artifact records `sliced_iteration_sites` and private
schedule `slice-iterate-right-v1`. Look for prefix loops **outside** time
and a strict inner accumulator **inside** it. The separate storage tag
prevents a full-state leaf from consuming short scratch. See the
[separately linked power example](../../compiler/examples/iterate_power/README.md)
and [allocation probes](../../compiler/tests/typed_math/iterate_contract.py).

## Pack independent coordinates

Use `--optimization vectorize-iterate` **instead of** time expansion.
This explicit Linux x86-64 schedule requires at least one dense step.
It applies to all dense recurrences in the region, including runtime
counts. Scalar siblings keep their scalar loops. Use the default lifetime policy
or [borrow dense seeds](#borrow-dense-seeds). No retirement or other schedule.

For a contiguous last extent N, process the first `N - N % 4` entries
of **each row** as independent packs of four FP32 states. Carry the four
values across time together; no lane depends on another lane. Finish the
row with the original scalar step. A row shorter than four has only that
remainder. Never round up a bound or run a divide on invented padding.
Neither four-lane alignment nor a multiple-of-four shape is required.

The [schedule](../../compiler/lib/codegen/CoordinateIteration.cpp)
starts from the private Linalg map. MLIR converts it to Affine loops
and vectorizes the full prefix. Only after checking bounds, memory
indices, operand order, strict attributes and yielded state against the
scalar remainder does the compiler promise in-bounds transfers. Count
validation, preexisting zero-trip and empty behavior, result ownership,
publication and failure order stay with the original checked graph.
The linked artifact binds `vectorized_iteration_sites` and
`vectorize-iterate-x4-v1`; the receipt grants no import authority.
The [machine and graph checks](../../compiler/tests/typed_math/spatial_iterate.py)
and [rank sweep](../../compiler/tests/typed_math/iterate_ranks.py)
distinguish this schedule from merely spelling a vector type. This is
not automatic selection or a claim that packing is always faster.
