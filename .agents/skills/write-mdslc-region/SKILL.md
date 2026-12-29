---
name: write-mdslc-region
description: "Use for authoring, compiling, linking, testing, diagnosing or optimizing C++ mathematical regions with the experimental mdslc-region compiler and installed SDK. Not the mutating mdslc++ GEMM API, Python/JIT, or changing the compiler itself."
---

# Write and verify an MDSLC region

Work as an SDK consumer. Do not modify the compiler, feed it IR, replace an
unsupported operation with a host kernel, or relax arithmetic to pass a test.
Consult [Writing regions](../../../docs/mdslc/WRITING_REGIONS.md) for actual
spellings, numerical rules, examples and error meanings. Use the installed
`<matcore/region.h>` to confirm overloads. Header availability alone does
not imply execution support.

1. **Choose the interface.** Check the selected `mdslc-region --version`
   and `--help`. For general math use the scalar CPU-only Linux x86-64
   Clang/MLIR 21.1.8 SDK and explicitly select
   `--pipeline mlir-native --candidate generated-strict`. Hybrid is a
   different, narrower default. For ordinary C++ callers use one external
   region per shared producer, a common declaration header, and separate
   C++20 host translation units. Match compiler, SDK and sanitizer profile.
2. **Write down the shapes and effects.** Give each input, intermediate
   and output a rank and ordered axes. Distinguish a float parameter
   from a rank-zero view read at a specific point. Check every read against
   its own dimensions. Decide what must be published, what must be
   observed and what should remain private, including after failure.
   Overlapping descriptors are possible. Do not hoist a late read.
3. **Translate to straight-line C++** using one `MATCORE_REGION` free
   function returning `matcore::mdsl::Result`, named by-value parameters
   and `noexcept`. Use one direct intrinsic per initialized local, no
   operator sugar, nested calls or arbitrary C++ control flow. Write
   explicit `Numerics::strict_f32` on math (only exp requires the separate
   `host_libm_f32` permission). Use `broadcast<I>(small,like,...)` only
   for an exact contiguous axis match; a scalar RHS needs no broadcast.
   `contract<I,J>` concatenates surviving lhs then rhs axes;
   `sum_axis<I>` drops one axis; full `sum` yields a scalar. Publish to
   writable storage, observe storage only if needed, end in
   `return m::complete();` with `namespace m = matcore::mdsl;`.
   For [repeated steps](../../../docs/mdslc/ITERATE_SCALAR_V1.md), keep the
   outer graph straight-line. Use `m::iterate(count, seed, step, invariant)`
   when each coordinate depends only on itself and a shared float or a
   [fixed field](../../../docs/mdslc/ITERATE_SCALAR_V1.md#use-a-fixed-field)
   of identical shape. A field excludes optimization and lifetime flags
   throughout that region. Check mismatched axes even at zero trips. Define
   the named `static float step(float, float) noexcept` in the same TU
   with strict arithmetic only. For updates that mix coordinates, a
   [coupled step](../../../docs/mdslc/ITERATE_SCALAR_V1.md#couple-coordinates-with-a-contraction)
   instead takes and returns the dense state with one fixed square matrix
   as the second operand. Use a single strict contraction on the first or
   last state axis. Only when every step is coupled, try
   [carrying the inner sum](../../../docs/mdslc/ITERATE_SCALAR_V1.md#carry-the-inner-reduction).
   When **all** iterations contract on the right (state ranks 2–8),
   compare [`slice-iterate`](../../../docs/mdslc/ITERATE_SCALAR_V1.md#advance-one-row-at-a-time)
   for one row of scratch instead. No lifetime flags or host callbacks.
   Split at required observations. Test zero trips (bitwise seed), one,
   several and invalid counts, including after a publication. Start with
   baseline shims and no other optimization or lifetime flags.
4. **Issue and run.** From a source directory, with an absolute SDK path
   and a new output directory away from source, a typical invocation is:

   ```sh
   "$sdk/bin/mdslc-region" producer.mdsl --region my_region \
     --pipeline mlir-native --candidate generated-strict \
     --shared-region -o "$out/libmath_example.so"
   ```

   Link this library, not its private adapter, with the host. Keep the SDK
   and loader paths stable. See the [working consumer](../../../compiler/examples/row_distance/README.md).
   For a single TU with main omit `--shared-region`, request a fresh
   executable and keep its private directory. A rejected command is not a
   fallback. Inspect the first diagnostic and fix that cause first.
5. **Prove the observable result.** Execute the linked consumer, check
   `Result::ok()`, publication/observation counts and bytes against an
   independent ordered f32 loop (disable contraction and fast math).
   Include nonsquare, empty, cancellation, overlap, and invalid-late-output
   cases. Check failure code, source location, completed prefix and untouched
   outputs. Keep observation owners alive when borrowing data.
6. **Optimize after the control passes.** Start with none. For an adjacent
   sole-use RHS broadcast whose like input is the map lhs, investigate
   `project-broadcast`; for a dead private lhs at an eligible binary map,
   investigate `reuse-last-use`. `project-then-reuse` needs both
   opportunities at distinct maps. For a sole-use tensor/tensor binary
   map followed immediately by a strict sum, try `fuse-map-sum`.
   For 2–8 adjacent strict operations starting with a tensor/tensor map,
   check `fuse-map-chain` in the guide. A projected input and a terminal
   sum can share a loop; a later use may force a temporary to survive.
   When an intermediate both shapes a broadcast and immediately
   consumes it on the right before an ordered sum, consider
   [`fuse-broadcast-reduction`](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md#fuse-across-an-interior-broadcast).
   An extra shape or data use can keep the intermediate live.
   For these fusion policies, try `--mapped-sum-input-order` only for
   a fused `sum_axis` dropping a non-final axis. Look for sum sites in
   `mapped_input_frontiers`, not the producer sites.
   For GEMV or [eligible general tensor folds](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md#carry-one-strict-reduction),
   try `carry-reductions` alone. DOT alone is not eligible. Check
   `carried_reduction_frontiers`; empty inputs can bypass the leaf.
   For general contractions that all leave the last RHS axis free, compare
   [`stream-columns`](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md#stream-independent-contraction-columns)
   alone. Check `streamed_contract_sites`; this does not imply SIMD.
   Select at most one policy. Outside carry and whole-state schedules, the
   separate `--retire-temporaries` flag can shorten private storage
   lifetimes after final use. Caller buffers still have to remain live.
   [`--borrow-inputs`](../../../docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md#borrow-inputs)
   requires a qualifying read before the next publication. Inspect
   `borrowed_tensor_reads`: a fused consumer can extend the last use.
   Check flags on the actual build. Don't change noncommuting operands,
   suppress effects, or invent new policies.
7. **Confirm what ran.** In `OUTPUT.mdslc-private/source-pattern.manifest`
   check the requested optimization and relevant one-based source sites
   (see [row distance](../../../compiler/examples/row_distance/README.md)).
   This records issuance, not execution or speed. Rerun the consumer with
   its oracle and measure matched complete calls before claiming a win. Record
   revision, flags, test scope, unresolved limitations and adverse results.
