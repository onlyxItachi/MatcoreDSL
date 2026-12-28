# Squared-residual axis comparison: client handoff

Source-only change on `27b9cb3bacad24577b81474471dbefba79307450`.
The [consumer](../../../compiler/benchmarks/region_axis/consumer.cpp) is a
Linux x86-64 developer experiment, not a compiler, ABI or dispatch change.

Four separately issued SDK entries compute
`sum_axis<1>((X - Y) * (X - Y))` in strict f32, publish, observe and complete.
S/V request map-sum fusion and T/U map-chain fusion. U/V request input order.
Keep `api.h` beside each `chainX.mdsl`; replace only the entry name in
`chainU.mdsl`. Untimed failure checks require those physical filenames and
source lines. C is a bounded checked C++ comparison, not an SDK substitute:
live dense objects, axes at most 128, private input snapshots, a materialized
squared tensor, increasing-row accumulation and a separate owning snapshot.
It differs in allocation, ABI, diagnostics and fault handling. Compile
`direct.cpp` separately from `checked.cpp` without LTO, contraction or fast math.

Relative to the local chain-guide study, the launcher now chooses a single
logical CPU. Check its identity, singleton affinity and one live task at the
host and batch boundaries. These are samples, not proof of isolation between
checks. Usage, affinity and bitwise mismatch diagnostics go to stderr.
The clocked loop still includes each result's status checks and destruction,
retaining one observation per batch. Validate full buffers, guards, FP state,
and the retained observation after destination overwrite outside that loop.

Static review only: compared the shared header and all four entry-name
variants byte-for-byte with the study. Compared the arithmetic, checked
function bodies, FP state and clocks, oracle, batch setup and loop, controls,
trial order and host timing sequence as text ignoring comments, whitespace
and an added pair of braces. No compiler invocation, linking, execution,
timing, or replay in this handoff. No performance or qualification claim.
