# Three-column peel of the strict CPU pair: compile-only falsification

One fixed hypothesis: peeling independent **output columns** might let ordinary
baseline x64 O2 retain three panel/E accumulators across each serial reduction.
The current reached MKN wrapper writes each term; the [single-GEMM 5×3 precedent](../../../docs/mdslc/PRIVATE_STRICT_OUTPUT_PEEL_V1.md)
is not evidence about the pair. Reduced stores, even if observed, are not cycles.

Only while no other MDSLC build/test/timing process is active, from this checkout:

```sh
nice -n 10 python3 -B compiler/experiments/pair_column_peel_v1/replay.py ../build-pair-mkn-integration
```

The only input payload is the pinned normal compiler-issued **postbuffer MKN**
sidecar of clean `c1f1fcd2d89fe70229d8913d040072a6421eb96b`. The script uses
that trusted local build's CMake cache and tool paths, not arbitrary submitted
build directories. Version checks do not authenticate an untrusted executable.
It uses
its CMake cache's MLIR/LLVM/Clang 21.1.8 tools and writes only to a fresh
`/var/tmp/mdslc-pair-column-peel-*`. Before attempting the peel it replays
`lowerPairStages`'s lowering passes, five-descriptor wrapper and baseline
target. Only aligned E/panel data arguments 22/29 receive `noalias`, not
inputs or wrapper arguments. Require identical LLVM after the same LLVM
assembler/disassembler print of both graphs (ignore only diagnostic ModuleID)
**and byte-identical normal object**. A mismatch stops the experiment.

On that same buffer graph, upstream `tile_using_for [0,0,3]` and `loop.peel`
target both row/reduction/column generics; canonicalize before normal lowering.
Keep the two raw/optimized LLVM files, full disassembly/relocations, Transform,
postbuffer graph, command log and unchanged object-import gate result. Inspect:

- For producer N and consumer P separately, verify full `[0,3*floor(W/3))` and
  bounded remainder with no overlap or missing column. Check the original
  zero fills, row-panel completion before consumption, ascending full K/N,
  input/output bindings and separate f32 multiply/add in all four bodies.
- Start at the actual C-interface wrapper and follow a leaf call if not inlined.
  Both **full** reductions must carry independent output values across terms
  with stores after the reduction. Remaining per-term destination stores,
  equivalent accumulator spills/reloads, horizontal reduction, reassociation,
  FMA or new calls in either inner reduction are not the proposed mechanism. Report tails,
  code size and reduced packing separately; do not select a more favorable width.

Neither object is linked or executed; no new issuer fingerprint, CLI, test
registration, target, benchmark or default. A positive disassembly would still
need independent pair-domain/alias/empty/FP/failure, normal/ASan and source/
installed ownership qualification before any separately authorized timing.

Execution ordering clarification, before any invocation: c1's full 370-test
suite passed, but unrelated builds still block quiet-host timing. This tiny
serial compile-only experiment may proceed while those timings remain unrun;
it neither changes their frozen producers nor relaxes their quiet-host gates.
The width and falsifiers above remain preregistered before any new MKN sample.
