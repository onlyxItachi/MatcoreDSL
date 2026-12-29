# Three levels of intent: iteration and execution objectives

Owner direction, **2026-12-29 Istanbul** (2026-12-28 UTC). `mdsl::iterate`
is an authorized **Beta objective**, not a claim of support, an Alpha gate,
a frozen spelling or a change to defaults. The maintainer owns formal
reprioritization. Investigation and qualified implementation may proceed
alongside Alpha work without first exhausting its optimization backlog.

## Why a loop belongs in the program

A C++ host can already call a compiled function repeatedly. Across opaque
calls the compiler may see neither the recurrence nor which states escape.
It cannot generally assume a caller never looks at an output, overwrites
an input, catches a failure or hands a buffer to another device. Give the
compiler that information **before** it chooses kernels or physical storage.
A kernel, a mathematical region and an algorithm need not end at the same
boundary.

These are three questions a user can answer, not three new compiler layers:

| Intent | What must survive |
| --- | --- |
| 1. Mathematical: what is computed? | Expressions, typed values and dependencies, shapes, contractions, reductions, numerical permissions and composition. |
| 2. Algorithmic: how do steps depend on each other? | Initial state, count, body, invariants, state carried across steps, observability, effects, failures and completion. |
| 3. Workload: which realizations are acceptable or preferable? | Hard resource and placement constraints, soft objectives, workload, concurrency and communication context. |

All three are distinct from **WHAT → HOW → MACHINE**. In particular, the
recurrence is part of WHAT. A CPU loop, several device launches, a fused
region, a CUDA Graph or equivalent, or a persistent kernel is a possible
realization. A planner cannot replace a recurrence with independent work
merely because a target has spare parallel lanes. Conversely, unobserved
state need not be published, copied or separately allocated at every step.

Keep [independent semantics and selectable pipelines](OWNER_COMPILER_PIPELINE_DIRECTION_V1.md)
and the [mathematical expansion](MATHEMATICAL_EXPANSION_DIRECTION_V1.md).
Clang authenticates the C++ eDSL. MDSLC owns mathematical, algorithmic,
numerical and observable contracts. Compiler selection and hardware selection
remain separate. The immutable authenticated witness is not executable;
a separately derived, verified implementation can earn execution authority.
Performance is the objective; correctness is the acceptance gate.

## Level 2: the recurrence

Illustrations only, **not accepted source**:

```cpp
auto output = mdsl::iterate(steps, initial_state, [](auto s) {
    return transformer_block(s);
});
auto result = mdsl::iterate(12, initial_state, transformer_block);
```

The same model covers, for example, repeated filtering and a numerical
solver with a fixed step count. There is no built-in transformer or workload
identifier. A source callable denotes a statically known, authenticated
mathematical body, not permission to invoke general C++.

```text
S(0)     = initial_state
S(i + 1) = F(S(i); invariants)      for 0 <= i < steps
result   = S(steps)
```

### Required meaning and open choices

- At the iterate site bind the count, initial **value** and invariants from
  previously evaluated SSA operands in source order. Preserve their
  dependencies, source identities and checked evaluation, even at zero.
  Verify the body regardless of count. Zero executes no body and forwards
  the initial value unchanged, including signed zero and NaN payloads.
  Do not substitute a default value, a forced read or a floating-point op.
- A body consumes the previous logical state. Bind each invariant explicitly;
  no implicit mutable host capture. The body yields exactly the next state.
  Require type, rank and shape compatibility on every backedge. A dynamic
  extent can be invariant without being compile-time known. Shape-changing
  state needs a separate contract, not an unchecked dynamic cast.
- The result is the last **value**, not a storage alias or publication. A
  carried handle and an allocation are different things. Track external
  storage versions, views, aliases, lifetime and escaped snapshots separately.
  A pre-loop last use is not proof of death across a backedge. Keeping a
  value in registers, hoisting/reusing storage or eliminating a snapshot must
  preserve every live use and required failure. A guard needs a legal,
  explicit outcome on both branches.
- Preserve the operation order and numerical permissions within and between
  steps. No implicit reassociation, contraction, approximate math or
  closed-form substitution. Physical order may differ only when allowed
  observable traces are preserved. Publication, observation, failure and
  completion remain distinct. Never move a later check ahead of a required
  earlier effect or treat a partially written external call as rollback.
- A single checked site is sufficient only for a total, pure body with no
  independently observable or fallible steps. Effects, per-step checks,
  export, checkpoints and early exit require a model for the dynamic event
  sequence, including iteration and body location, the surviving prefix and
  completion. Reject those cases until specified; never silently flatten
  them. Do not repeat a static failure ID or reset the session each step.

## Proposed first experiment, not the language definition

For the bounded implementation and its distinct support limits, see
[the named step and its dense lift](ITERATE_SCALAR_V1.md). Elementwise
state does not require a materialized tensor backedge. For an explicitly
[coupled update](ITERATE_SCALAR_V1.md#couple-coordinates-with-a-contraction),
the time loop instead carries complete states across contractions. The broader
examples and original experiment design below still describe direction.

Start with one strict binary32 scalar state, an explicit invariant, and a
small verified SSA body of ordered add/multiply operations. Use the same
mechanism for a repeated affine update and a different nonlinear recurrence
such as `s ← (s * s) + c`. Keep the body, not an opcode per formula. Try an
unambiguous source-visible named function before admitting closures; the
exact spelling, invariant binding and count bound are experimental. A C++
function name supplies syntax, not a function pointer in semantic IR.
Do not add a template interpreter or a C++ execution fallback.

Accept only exact nonnegative counts in a documented, representable range.
Start with exactly representable nonnegative integer literals (allow the
conversion of `12` to `Shape`) and already-bound by-value `Shape` parameters.
Reject other conversions. Reject an out-of-range literal at
admission and check a dynamic count **at the operation** before narrowing
or starting the body. Never hoist the check over earlier effects. Even an
unused result must preserve required checks. A zero count executes no step.

### Reuse, and where the straight-line assumptions break

Source audit: canonical `9350b5732f8808bcbde807768b840577a660e27d`;
the reduction carry comparison also uses the separately reviewed #177
candidate `20b89779603cd4a1a8cf1391f2bbadad12575693`. This is a design
boundary, **not** a claim that either revision implements iteration.

| Layer | Reuse | Required difference |
| --- | --- | --- |
| [C++ admission](../../compiler/lib/frontend/ClosedRegionAdmission.cpp) | Trusted declarations, exact types, physical sites, verified source closure and replay | Admit a closed, statically resolved step separately. Existing value helpers cannot stand in for a scalar loop. Check definitions, redeclarations and escapes, including the [host thunk](../../compiler/lib/codegen/AuthenticatedHostThunk.cpp). |
| [Program](../../compiler/lib/ir/ClosedRegionProgram.h) and [verification](../../compiler/lib/ir/ClosedRegionProgram.cpp) | Typed SSA, dimensions, distinct scalar and storage, source sites | Represent the count, initial and ordered invariant operands, **isolated** block arguments, nested operations, typed yield and outer result. Local IDs cannot escape. No implicit outer lookup. A shape branch with no yield is not a loop. |
| [Semantic witness](../../compiler/lib/mlir/MatcoreClosedRegion.cpp) | Authenticated pairing, ordered checks and resource versions | Rebuild the nested body and binding order exactly. Do not turn inner pure arithmetic into repeated outer status calls or advance a storage epoch on a mathematical backedge. |
| [Execution](../../compiler/lib/codegen/MlirNativeRegion.cpp) and [runtime](../../compiler/lib/runtime/closed_host_v1.cpp) | A checked boundary, private SSA result on success, sticky failure, caller FP restoration | Repeated static frontiers or re-entering an active session are invalid. Prove body totality; guard the count, numerical environment and actual issued implementation, not a host callback. |
| [Structured math](../../compiler/lib/codegen/GeneralTensor.cpp) | Compiler-owned issuance, strict arithmetic, linked object and stage checks | In the derived MLIR route use [SCF iter_args](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/include/mlir/Dialect/SCF/IR/SCFOps.td#L135-L263) with the actual initial state and typed yield. #177's ordered fold carries a reduction from a known seed over a memory extent; its proof does **not** authorize a user body or establish a trip count. |
| Planning and runtime | Checked resource identities, live snapshots and ordered effects | Straight-line use counts, single publication epochs and last-use positions cannot prove loop liveness. Keep incompatible plans rejected until their own proofs cover backedges, zero trips and failure exits. |

**Falsification before admission:** compare independent source programs and
strict scalar references at 0, 1, 2 and multiple steps. Include dynamic high
bits, an invalid read at zero, failure after an earlier publication, an
unused result, signed zero, NaN identity, rounding-sensitive updates and
a multiply-add discriminator. Reject free captures, hidden host effects,
recursion, type/shape drift, forged counts, swapped invariant bindings,
a stale body, a different yield or an unpaired artifact. Inspect and run
the actual linked loop, including the zero edge. Check installed execution
and all affected regressions; no promotion by MLIR verification alone.

## Level 3: future workload contracts

Illustration only, **not an API**:

```cpp
auto plan = mdsl::optimize(inference,
    mdsl::maximize_throughput(),
    mdsl::memory_budget(8_GiB),
    mdsl::latency_budget(50_ms));
```

A single-request latency target and aggregate throughput preference can
favor different plans for identical math and iteration. Distinguish a hard
limit from a preference, including for latency, memory and energy. State
the units, measurement scope, concurrency and batching assumptions, placement,
residency, communication and synchronization constraints. Unknown feasibility
is not satisfaction. Require a capability answer, a qualified run-time check
where appropriate, or an explicit unsupported diagnostic. Define the failure
prefix for such a check. Hard constraints filter legal implementations;
objectives rank the feasible ones, never change the recurrence. Report ignored
preferences or tradeoffs; never silently drop a constraint, relax correctness
or promise a service level on the strength of a benchmark.

A consumer may choose its own schedule and cost model within the supplied
contract. MLIR/LLVM is one path; vendor stacks, CPUs, GPUs, NPUs, connected
accelerators, multi-device, distributed or wafer-scale systems may make
different choices. MDSLC need not duplicate proprietary runtimes, interconnects
or a universal hardware model. Do not invent a common binary interface or
implement distributed execution to satisfy Alpha or Beta.
