# MatcoreDSL Repository Guidance

These instructions apply to the whole repository. The standalone MDSLC work is
additive to the existing Python/JIT/native-extension implementation described
in `context.md`.

## Architecture boundary

- **Owner Beta direction, 2026-12-29 Istanbul:** read
  `docs/mdslc/THREE_LEVEL_INTENT_V1.md` before planning iteration, control
  flow, lifetime or workload policy. Mathematical, algorithmic and workload
  intent complement WHAT/HOW/MACHINE. `mdsl::iterate` is a Beta objective:
  preserve a typed recurrence before lowering, not an opaque callback or
  an implied device schedule. Existing straight-line checks remain binding
  on their routes, not permanent language exclusions. Level 3 constraints
  vs objectives are long-term. Do not assume admission, change the roadmap
  order or claim execution from this authorization alone.

- **Owner expansion authorization, 2026-12-06:** read
  `docs/mdslc/MATHEMATICAL_EXPANSION_DIRECTION_V1.md`. Existing exactly-two-GEMM,
  rank-two and inspection-only non-GEMM limits are qualification checkpoints,
  not permanent bans. Extend the shared frontend-neutral typed semantics and
  earn source-to-executable authority for new math without silently removing
  checks. Scalar SSA is distinct from rank-zero storage. Preserve supported
  behavior/defaults and all numerical/effect/failure/source/artifact contracts.
  Further GEMM micro-optimization is not a prerequisite for this expansion.

- **Owner clarification, 2026-12-03:** read
  `docs/mdslc/OWNER_COMPILER_PIPELINE_DIRECTION_V1.md` before architectural work.
  MDSLC owns backend-independent mathematical/value/resource/effect/numerical
  semantics. Compiler-pipeline selection is distinct from hardware-target
  selection. MLIR/LLVM is the current implementation infrastructure, not the
  universal semantic authority or the only permitted future pipeline.
- Preserve the immutable authenticated original witness. A separately derived,
  verified executable whole-region MLIR representation is explicitly permitted
  after its applicable legality, artifact and execution qualification gates.
  Exact original-witness pairing is not a structural-identity requirement for
  transformed execution IR. Do not weaken that verifier or simply change its
  `inspection_only_no_execution` marker; do not accept arbitrary imported IR.
  Older inspection-only instructions describe their specimens/checkpoints,
  not a permanent prohibition on a new compiler-issued execution derivation.
- Performance is the objective; correctness is the acceptance gate. Use upstream
  MLIR/LLVM mechanisms extensively within that pipeline, with real interfaces
  and legality rules rather than presumed meanings of metadata. Preserve the
  existing native/hybrid paths and defaults. The owner clarification authorizes
  the direction, not claims that the proposed pipeline already works. Historical
  reports and cached handoffs must not overrule this newer direction; platform
  instructions and later explicit owner instructions retain precedence.
- Every `.mdsl` translation unit is valid C++ source. `mdslc++` must pass it to
  Clang with `-x c++`; do not introduce a second C++ parser or a C++-like
  language.
- Public matrix operations live only in `matcore::mdsl`. Never add declarations
  to `std` or `std::mdsl`.
- Per-call compatibility users opt in through the `.mdsl` extension, the `mdslc++` driver,
  `<matcore/mdsl.h>`, and annotated canonical declarations.
- The supported frontend is the in-process Clang 21 LibTooling path. Recognize
  operations after Sema from `getDirectCallee()`, the canonical resolved
  `FunctionDecl`, its exact `clang::annotate` payload, and its trusted-header
  origin. Textual call matching, unqualified/ADL recognition, and arbitrary
  C++ capture are forbidden.
- Authenticate `<matcore/mdsl.h>` through the directly resolved `FileEntry`
  identity, a stable physical/parsed content snapshot, and the expected public
  ABI semantics. A copied, shadowed, macro-altered, or signature-compatible
  lookalike is not a trusted declaration.
- Per-call output mutation is explicit through `matcore::mdsl::out(C)`. Preserve shape,
  dtype, layout, memory-space, alias, effect, policy, and source-location
  information at compiler boundaries.
- Existing per-call native and compatibility execution capture first produce
  the verified Matcore JSON IR v0 compatibility DTO, then cross an explicit,
  mandatory boundary into typed,
  verified Matcore IR v1. `mdslc++` artifacts are v1. Existing rewrite/codegen
  is reached only through a loss-checked v1-to-v0 projection; do not fork the
  schema, verifier, or code generator. JSON remains a versioned inspection
  boundary, not the permanent optimizer architecture.
- Matcore IR v1 remains the deterministic capture/provenance DTO for the
  explicit GEMM surface. Within the existing MLIR pipeline, the compositional
  optimizer representation is the internal `mdsl` MLIR dialect; this does not
  make it the universal semantic authority. Bridge v1 into that dialect through one
  documented, verified conversion boundary; do not mutate v1 in place or add
  another overlapping JSON optimizer schema.
- The opt-in two-GEMM region inspection route uses sealed native declaration
  bindings alongside the per-call contracts. Its descriptor handles are not
  physical no-alias proofs; committed tensor values and ordered observable
  effects are distinct. Preserve every call's failure frontier and host
  barriers. This route must never enter the v1-to-v0 execution projection,
  discharge runtime predicates by assertion, or acquire execution authority
  from serialized attributes. See `docs/mdslc/TWO_GEMM_REGION_V1.md`.
  Its per-call guard ledger distinguishes representation intent, required
  runtime predicates, unproven caller storage preconditions and retained
  dispatch/completion obligations. Neither serialized evidence nor a successful
  plan discharges runtime legality. See `docs/mdslc/REGION_GUARD_LEDGER_V1.md`.
  The committed value may feed either second-call input without commuting
  operands. Preserve the other input's late read, including the existing
  `C*C` lhs-carry/rhs-read form. See `docs/mdslc/TWO_GEMM_RHS_V1.md`.
- The separate experimental `mdslc-region` driver admits named closed regions
  through `<matcore/region.h>`, not arbitrary C++ optimization regions. Source
  Value is immutable and source-only; Storage is a separate all-MAY-alias host
  descriptor. Read, publication, owning observation and checked completion have
  ordered failure frontiers. Existing mutating GEMM keeps its own semantics.
  See `docs/mdslc/REGION_COMPILER_V1.md` and the frontend/resource contracts it
  links. In the currently qualified hybrid route, the original whole-region
  MLIR module is an exact untransformed paired witness; orchestration is compiled
  from the sealed frontend-neutral Program. Compiler-issued GEMM primitives
  (including separately qualified pairs) traverse the generated MLIR/LLVM path.
  This is the current mechanism, not a permanent restriction on the separately
  derived whole-region pipeline authorized above.
  The opt-in `--pipeline mlir-native` derives a straight-line, source-ordered
  graph from one authenticated region (Linux x64, coherent 21.1.8, scalar
  installation and forced `generated-strict` for general math). Two GEMMs
  were the [original proof](docs/mdslc/MLIR_NATIVE_REGION_V1.md), not a
  universal graph limit. Keep [rank and operation legality](docs/mdslc/GENERAL_TENSOR_EXECUTION_V1.md)
  in the verified Program, separate from private tensor signatures, MLIR
  indexing maps and candidate machinery. Preserve strict f32 except for
  explicitly permitted host expf, ordered checks even for dead values,
  immutable snapshots, FP restoration, effect and failure prefixes. Never
  infer arbitrary fusion or automatic reuse. Keep the original witness
  immutable and native/hybrid defaults unchanged. An [issued library](docs/mdslc/REGION_SHARED_SDK_V1.md)
  can link to ordinary C++ callers; it does not grant raw object, imported
  IR, mixed SDK or cross-module optimization authority.
  Refuse helpers/shape control, program mode, unqualified
  candidates/targets and imported IR in this bounded route.
  Explicit baseline output-tiled/peeled source requests may use the same
  upstream schedules on the actual transported outline; keep source/request,
  recipe (including unit-N identity), object and private-DSO binding distinct.
  `--native-shims optimized` releases only the exact compiler-issued helper
  definitions for final LLVM optimization, never original-host attributes or
  frontend arguments. Baseline remains default; no latency claim follows.
  See `docs/mdslc/MLIR_NATIVE_SCHEDULES_AND_SHIMS_V1.md`.
  The separately requested native strict pair must consume the two actual
  source-bound structured bodies through the existing row-panel Transform and
  bufferization recipe. Preserve both source guard/FP frontiers, private C
  elimination, successful E issuance and the original effect prefix. Its
  separate pair-slot relink kit must not substitute the stock pair or borrow a
  scalar instance's authority. This remains one eligible adjacent pure lhs
  chain, not general DAG fusion or a combined single-output tile request.
  See `docs/mdslc/MLIR_NATIVE_STRICT_PAIR_V1.md` for scope and qualification.
  The separate native forced `generated-strict-avx2` connection must move the
  actual source body through the existing strict row-contiguous schedule and
  pin the complete stock/source AVX2 LLVM/object identity. Its own relink kit
  omits only that leaf. Preserve existing CPU/OS checks before allocation and
  empty shortcuts, isolated ISA attributes and ordered scalar K. Only baseline
  shims and optimization none are admitted; no combination with source tiles,
  forwarding or pairs follows. See `docs/mdslc/MLIR_NATIVE_AVX2_V1.md` for the
  separate source, physical and installed qualification gates.
  Native publication/read forwarding is separately opt-in through the existing
  optimization selector. The MLIR rewrite consumes the source-bound derived
  plan and checks actual SSA/dominance plus latest successful publication;
  every intervening MAY-alias publication invalidates the binding. Preserve
  the read's descriptor/extent guards, failure frontier and owning observations.
  Proven allocation-attempt removal is not a latency or default-policy claim.
  The explicitly forced `generated-reassociate` candidate requires the selected
  GEMM's `reassociate_f32` permission plus AVX2/FMA hardware and OS-state legality;
  it is not a strict schedule or an automatic-dispatch policy change. Its serial
  register tile belongs to the private target realization, never semantic IR.
  Transformed region IR needs a new legality-preserving derivation, not relaxed
  source-pair verification. Preserve the frozen original host, checked ABI thunk,
  issued-helper isolation and candidate DSO ownership. Arbitrary manual linking
  of `-c` output is outside the driver's complete execution-link contract.
  Publication-to-read forwarding is separately opt-in through
  `--optimization publication-read-forwarding`; `none` remains the default,
  independent of candidate selection. Its immutable in-process derived plan
  binds the unchanged original Program/witness and is rechecked against source.
  Every publication invalidates previous MAY-alias bindings; branch entry/join
  conservatively invalidate them. Forwarded reads keep original requested
  extent/shape and descriptor guard order, frontier/source identity and owning
  observations. A diagnostic proposal verifier is not a plan issuer; serialized
  attributes confer no authority. See `docs/mdslc/PUBLICATION_READ_FORWARDING_V1.md`.
  The separately explicit `--optimization strict-fused-pair` is bounded to
  adjacent pure strict lhs-chain GEMMs with dominating immutable Read inputs
  and no other retained intermediate use, including semantic dimensions and
  both control arms. Linux x64 `generated-strict` and the separately qualified
  `generated-nvvm`/`generated-rocdl` combined realizations are eligible forced
  candidates; automatic/default selection does not dispatch this recipe. Keep
  the unchanged original witness, both original source/frontier guard retirements
  and full logical intermediate extent even for empty final output. Private
  row-panel scratch/output are checked by the adapter, not allocated in MLIR;
  no materialized-intermediate/two-invocation claim follows from guard retirement.
  See `docs/mdslc/STRICT_FUSED_PAIR_SOURCE_V1.md`.
  GPU combined execution follows its own recoverable-failure realization law,
  not the CPU leaf's no-error property. Retain both original capability checks,
  full extents, numerical scopes and target bounds in source order; retire f1
  guards only and assign the actual shared invocation to f2. Completion and
  cleanup must precede E issuance. Shared adapter poison/quarantine covers both
  original and combined routes; no counterfactual first launch is invented.
  See `docs/mdslc/GPU_STRICT_FUSED_PAIR_V1.md`. The serial pair's private work cap
  is a qualification envelope, not a semantic dimension limit or cost policy.
  Pure source-visible mathematical helpers may be defined in ordinary included
  headers under the same closed grammar, including its existing bounded
  Sema-resolved template instantiations. Each body is owned by its actual Clang
  inclusion FileID; semantic sites carry explicit file identities bound to the
  frozen host closure. This does not authorize opaque modules, arbitrary header
  effects, presumed `#line` identities or ABI-compatible substitute definitions.
- The optional explicitly forced `generated-nvvm`/`generated-rocdl` candidates
  reuse the built-in strict GEMM structured seam, then upstream GPU outlining
  and target lowering. They do not transform the whole-region paired witness.
  Their documented synchronous staged realization owns temporary device and
  host allocations/copies; it confers no source residency, zero-copy, automatic fusion or
  automatic target-selection claim. Preserve original source/artifact/worker
  symbol ownership, caller state, checked completion and earlier successful
  publications. Unknown device completion retains possibly live resources and
  poisons that adapter; never free them or silently fall back to CPU. See
  `docs/mdslc/STAGED_GPU_CANDIDATES_V1.md` for exact toolchain/device bounds.

- Preserve semantic information until the final optimization that can use it.
  The separately opt-in closed static SPIR-V issuer is construction/inspection
  only: checked positive M/K/N -> existing strict GEMM stages -> upstream GPU
  outlining/SPIR-V lowering, complete graph/ABI checks and native byte round-trip.
  Its private tools and test-only Vulkan probe are not source/runtime candidates,
  shader-import authorities or installed components. Preserve separate issuance,
  physical-sample and refusal envelopes; no source connection follows from a
  passing shader sample. See `docs/mdslc/SPIRV_CLOSED_ISSUER_V1.md`.
  The private strict GEMM output pattern admits checked M/N tile parameters in
  1..64, derives its loops with upstream Transform, and retains full increasing
  scalar K with separate f32 multiply/add. Parameters are HOW, not source shape
  or numerical permission. Preserve original witnesses, parameter-bound replay,
  independent scalar-envelope checks and existing source/private-leaf ownership.
  The output-tiled build selection is opt-in; it adds no automatic tuning policy
  or GPU mapping. See `docs/mdslc/PARAMETERIZED_GEMM_PATTERN_V1.md`.
  The separately explicit private `--output-tiles-peel-n` realization retains
  the old unpeeled pattern and all source/default routes. Its branch-aware
  scalar envelope must prove disjoint complete full/tail N coverage, both strict
  recurrences, bounded views and every consumed index fact before exact replay.
  Unit N is a statically selected no-tail identity, not a suppressed upstream
  failure. Baseline x64/AArch64 only; primitive issuance grants no source-time
  or imported-IR authority. See `docs/mdslc/PRIVATE_STRICT_OUTPUT_PEEL_V1.md`.
  A separate `--gemm-output-tiles-peel-n M,N` source request may connect that
  realization through the existing authenticated source-time lifecycle. Keep
  its request/schema/binding domain distinct, even for unit N where computation
  matches v1; never replace old requests/defaults. Preserve conditional guard
  discharge at real leaf entry and the huge-empty/zero-K bypass. See
  `docs/mdslc/SOURCE_TIME_OUTPUT_PEEL_V1.md`.
  The separately requested source-time `--gemm-output-tiles M,N` route is bounded
  to single-TU native baseline `generated-strict` executables. Reuse the closed
  issuer and pinned private relink kit, never a submitted IR/object or callback.
  Preserve source/entry/request/target/toolchain binding through compilation and
  final publication, including the actual private DSO's intrinsic leaf ownership.
  The per-output `.mdslc-private` dependency bundle is compiler-owned, no-clobber,
  persistent and inspection-only, not an artifact import/cache authority. Defaults,
  program mode, other candidates and GPU recipes remain separate. See
  `docs/mdslc/SOURCE_TIME_GEMM_PATTERN_V1.md`.
  Matcore semantic operations describe WHAT. Legality, planning, structured
  upstream dialects, scheduling, and library/generated-code selection describe
  HOW. LLVM, target-specific dialects, and platform/vendor toolchains describe
  MACHINE. A lower representation may consume a fact only after encoding its
  meaning structurally or completing every decision that needs it.
- Numerical behavior, effects, aliasing, mutation, synchronization, execution
  intent, and target policy are legality contracts, not optimization hints.
  A required alignment or no-alias field is a precondition rather than proof
  about concrete runtime values; consume it only after static proof or a
  dominating fail-closed guard that runs before output mutation.
- Recognition of an ordinary C++ compute idiom is not permission to replace
  it. Recovered operations require separate dependence, alias/effect,
  numerical, barrier, and source-region legality proofs. If any proof fails,
  leave ordinary C++ behavior untouched and report the rejection reason.
- Explicit and conservatively recovered operations may converge into the same
  Matcore MLIR semantics, but recovered loops must not forge explicit-header
  provenance or inherit the explicit eDSL numerical profile. Keep host C++
  control flow in Clang/source rewriting unless a later milestone explicitly
  proves a larger-region capture.
- Clang is the C++ frontend and host compiler. MDSLC owns semantic admission,
  legality, retained-fact consumption, target policy and planning decisions,
  and orchestration. Upstream MLIR owns its canonical structured, tensor,
  buffer, transform, and vector machinery. LLVM and target backends own
  instruction selection, register allocation, target scheduling, and machine
  lowering. Do not claim that Clang automatically lowers Matcore IR for every
  accelerator.
- The synchronous, row-major, rank-2 `f32` CPU runtime validates descriptors,
  discovers capabilities, and deterministically selects among the registered
  reference, 32x32x64 tiled, compiler-vectorized AVX2/FMA, optional OpenBLAS,
  and native packed AVX2/FMA variants. Forced illegal variants fail without
  fallback. The generated one-shot execution ABI retains its v0 name for
  compatibility; additive v1 APIs expose caller-owned workspace and prepacked
  B storage. Packed execution must never hide allocation or packing.
- OpenBLAS is an optional authenticated CBLAS provider, never a requirement or
  a silent fallback. Adapt and restore its thread count in one shared provider
  policy scope, report the actual policy, and prevent a nominal single-thread
  comparison from using an uncontrolled provider pool. The supported OpenBLAS
  `openblas_set_num_threads_local` implementation mutates process-global state;
  its name is not evidence of TLS. Serialize every Matcore-owned probe and
  execution policy lifetime through the canonical runtime adapter. Direct
  external provider calls/policy mutation and independently embedded adapter
  copies require equivalent shared exclusion; do not claim process-wide
  isolation from one private runtime-instance mutex.
- Reference, tiled, and compiler-vectorized v1 execute with and report one
  actual thread even when the request permits more; native packed v1 requires
  exactly one requested thread. None is a parallel implementation.
- Advanced CPU dispatch must distinguish hardware support, OS-enabled extended
  state, compiler support, implementation availability, and physical runtime
  validation. CPUID alone never authorizes AVX-512 or AMX execution. Keep ISA
  requirements on isolated functions or translation units; never compile the
  complete runtime with AVX2, AVX-512, or AMX enabled globally.
- Persistent parallel variants use explicit execution contexts, bounded worker
  counts, deterministic output-tile assignment, caller-visible per-worker
  workspace, and mutually exclusive native/OpenBLAS pools. Do not create
  workers per GEMM, hide nested provider threads, or infer physical NUMA
  validation from synthetic topology tests.
- BF16 and INT8 acceleration follows typed reference semantics. Optimized
  variants may be advertised only when their exact instructions are present,
  legality is fail-closed, and compatible physical hardware has executed the
  correctness suite. Compile-only and synthetic status must remain explicit.
- Platform diagnostics use the versioned Linux/Windows/Unknown record. Shared
  code must not acquire scattered POSIX-only process, path, dynamic-library,
  or object-format assumptions. A platform is supported only after its native
  compiler, linker, runtime, package, and generated artifacts execute in that
  environment.
- Never silently fall back between targets, silently copy between host and
  device, hide allocation, or propagate C++ exceptions across the C ABI.

## Source and compatibility rules

- Keep the standalone project under `compiler/` independent of root CMake,
  Python, nanobind, and the legacy JIT cache.
- Do not delete, reset, broadly reformat, or mass-migrate legacy code. Treat the
  Python/JIT path as a compatibility and regression surface.
- Unsupported contexts must fail with a nonzero status and an actionable
  diagnostic tied to the original physical source file, line, and column when Clang
  provides them. Reject unsafe macro, template, lambda, header, indirect-call,
  unevaluated, side-effect, alias, layout, dtype, and residency cases before
  rewriting.
  Source-visible pure region helpers are the explicit header exception above;
  the compatibility per-call rewriter's main-file ownership rule is unchanged.
- In the compatibility per-call rewriter, rewrite only the exact validated
  `CallExpr` source range. The experimental region driver does not text-rewrite
  the original host body. Never rewrite macro
  expansions or source ranges not owned by the main `.mdsl` file.
- Do not accept user-controlled VFS overlays, precompiled headers, or module
  injection in the v1 frontend. Freeze the main source and its dependency
  closure before extraction and recheck both after every generated compile,
  link, and dependency publication phase.
- Generated host, IR, site, stub, backend, object, and executable files belong
  in the build tree. Do not commit them. Commit deterministic golden fixtures
  only when a test intentionally reviews their complete contents.
- Compatibility generated identifiers must be deterministic and collision-safe across call
  sites and translation units. Equivalent generated site wrappers/backends use
  weak definitions so deterministic IDs can safely co-link across independent
  source roots.
  This weak-wrapper rule does not authorize replaceable compiler-private region
  implementations; the region driver must preserve their intrinsic ownership.

## Toolchain and build discipline

The 2026-07-19 audit selected one coherent native-frontend tuple: Clang,
Clang development libraries, and LLVM 21.1.8 from Ubuntu package revision
`1:21.1.8-6ubuntu1`. The user approved the exact
`libclang-21-dev libclang-cpp21-dev` install command; when run, APT reported
both packages already at the newest version and made zero package changes.
Configure the standalone project with that tuple:

```sh
cmake -S compiler -B build-mdslc -G Ninja \
  -DCMAKE_C_COMPILER=/usr/bin/clang-21 \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DMDSLC_CLANGXX_EXECUTABLE=/usr/bin/clang++-21 \
  -DMDSLC_ENABLE_NATIVE_FRONTEND=ON \
  -DMDSLC_ENABLE_BOOTSTRAP_FRONTEND=ON \
  -DLLVM_DIR=/usr/lib/llvm-21/lib/cmake/llvm \
  -DClang_DIR=/usr/lib/llvm-21/lib/cmake/clang
cmake --build build-mdslc -- -j2
ctest --test-dir build-mdslc --output-on-failure -j1
```

The AST-JSON bootstrap remains an explicitly selected compatibility and
differential-testing path. It may configure without LLVM/Clang development
CMake packages only when native support is deliberately disabled:

```sh
cmake -S compiler -B build-mdslc -G Ninja \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++-21 \
  -DMDSLC_CLANGXX_EXECUTABLE=/usr/bin/clang++-21 \
  -DMDSLC_ENABLE_NATIVE_FRONTEND=OFF \
  -DMDSLC_ENABLE_BOOTSTRAP_FRONTEND=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-mdslc -- -j2
ctest --test-dir build-mdslc --output-on-failure -j1
```

Native is the supported default. Missing native dependencies must fail
configuration or default invocation clearly; they must never trigger a silent
bootstrap fallback. Keep the compatibility producer label and its limitations
explicit. Differential parity is a regression oracle; native Clang declaration
and source-manager semantics remain authoritative.

For the driver-only language proof, use the selected executable explicitly:

```sh
/usr/bin/clang++-21 -x c++ -std=c++20 source.mdsl -o program
/usr/bin/clang++-21 -x c++ -std=c++20 -c source.mdsl -o source.o
```

- Default to Ninja `-j2`; use `-j1` for memory-heavy links. Use ccache when the
  standalone CMake target detects the already-installed tool.
- Do not start an LLVM source build. Additional system package changes require
  the user's authorization and must stay within the task scope.
- Do not mix compiler executables, headers, libraries, or CMake packages from
  different LLVM/Clang releases in one frontend binary.
- The product, release, and default Matcore MLIR component must use MLIR
  21.1.8 coherently with the selected LLVM/Clang 21.1.8 tuple. The advanced
  internal compatibility selector may admit only the reviewed coherent
  LLVM/Clang/MLIR 22.1.8 Linux x64 tuple; that path is compatibility evidence,
  not product support or an installed consumer contract. Mixed distro-22 or
  cross-version components remain forbidden. MLIR is an internal build
  dependency and must not leak absolute development-prefix paths or MLIR
  targets into the installed consumer package. Do not couple standalone MDSLC
  to the legacy root project's MLIR 18 requirement.
- Validate incrementally after every meaningful change. Before handoff, run the
  narrow tests, then the complete standalone suite, and repeat from a clean
  build directory when the milestone requires it.
- A successful compile is not enough for an execution milestone: run the
  program, compare GEMM with an independent oracle, inspect the relocatable
  object, and verify the ordinary final link.
- Runtime correctness and `matcore-bench` use an independent double-precision
  oracle. Benchmark modes must distinguish allocation, transient packing,
  reused workspace, prepacked B, cache state, and compute-only diagnostics.
  Raw runs stay under ignored `benchmark_reports/`; only reviewed summaries
  belong under `docs/performance/cpu/`.
- Physical CPU capability discovery is independent from per-build
  implementation availability. Sanitizer builds may report real AVX2/FMA
  hardware while rejecting an instrumented/scalarized compiler-vectorized
  implementation. Never label scalarized work as an ISA implementation.

## Commits and agent handoff

- After each successfully merged engineering boundary, update
  `docs/mdslc/CURRENT_STATE.md`: at most about 20 architecture lines, the material
  change, unsupported/unproven boundaries, exact canonical engineering merge
  SHA/PR, and exactly one justified next boundary. Link detailed evidence;
  do not duplicate it. A documentation-only follow-up records the engineering
  merge, not a self-referential future documentation commit.
- Keep commits focused, independently reviewable, and free of unrelated
  cleanup. Do not squash the implementation history during active development.
- Each specialized agent owns non-overlapping files, records tests and failures
  under `docs/mdslc/agent-reports/`, commits only its scope, and supplies its
  commit SHA to the integration owner. Agents do not merge their own branches.
- Never claim a test, artifact, target, or device path that was not actually
  compiled and, where required, executed.
