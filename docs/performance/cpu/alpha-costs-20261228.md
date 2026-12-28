# Where the time went: CPU experiments, December 2026

These are research measurements, **not** an estimate for the latest main,
a planner policy, or release qualification. Start with the [earlier controls
and alpha scope](alpha-characterization-20261217.md). The study names link
to the exact revisions, call boundaries, comparison gates and retained pins.
Keep the native FMA and provider controls separate from strict generated math.

## Three different bottlenecks

1. **What native code costs.** The [historical replay](native-replay-20261217.md)
   did not establish overall regression *or preservation*. Even
   [direct calls](direct-native-20261228.md) were unstable on both row-like
   cells. Avoid turning these latency or throughput ratios into a GEMV or parity claim.
   [Plan copying](runner-copy-20261228.md) affected the 32³ sensitivity
   control, not a demonstrated explanation for the row result.
2. **What the region has to keep.** [Fusing maps through the ordered
   sum](map-chain-axes-20261228.md) helped both tested shapes against
   materializing each step. The small call still cost over twice the checked
   C++ time. [Page events](materialization-pages-20261228.md) changed with
   heap retention; the [separate timing test](materialization-trim-timing-20261228.md)
   did **not** qualify either primary contrast. Neither that test nor
   [fresh-payload initialization](private-initialization-20261228.md)
   justifies changing the default allocator.
3. **Which addresses are visited together.** The [packed regression](packed-traversal-20261227.md)
   is a counterexample to “fewer intermediates is faster”. [Changing traversal](packed-locality-20261228.md)
   recovered time against the worse policy, not a qualified win over the
   original control. [Strict mapped sums](axis-traversal-20261228.md) give
   separate timing and executed-instruction evidence for independent output
   lanes. [The five-arm comparison](chain-traversal-20261228.md) varies
   both fusion and traversal on one squared-residual graph. [Loop-carried GEMV](carry-gemv-20261228.md) helped one geometry;
   the [transposed comparison](oriented-vectors-20261228.md) still shows
   why a checked C++ baseline matters.

## Before execution

The [tool-input study](driver-input-component-20261217.md) measured a
separate source-issuance question. Keeping an initial byte image made
rechecks cheaper in that model, with slower first-pass validation and
about 58 MiB more retained memory. It does not measure whole compiler
latency or justify skipping a file check.

## Evidence boundary

A ratio belongs to its exact source, binaries, environment, schedule and
inputs. Do not multiply improvements across reports. An unsuccessful gate
does not establish equivalence. Traces, debugger probes and replay checks are
not fresh timings. In particular, the historical
native replay's provider ratios are throughput (higher is better). Its
cross-revision B/A ratios, direct native call study and timed region
comparisons use latency (lower is better).

Some **source** revisions are operator-local experiments, not available
from a normal checkout at the time of review. These include
`f706c67c` (axis traversal), `f60afef4` (packed locality),
`f9fa7af2` (composed traversal), `b16ec394` (initialization) and
`27b82247` (strict chains and page events). See the individual reports
for full revisions. A later implementation of a similar option does not
inherit those measurements.

Local ignored scripts, artifacts and raw receipts are not
distributed with this index; replay instructions require the corresponding
preserved operator workspace. New-machine reproductions need a fresh build,
fresh evidence and independent qualification.
