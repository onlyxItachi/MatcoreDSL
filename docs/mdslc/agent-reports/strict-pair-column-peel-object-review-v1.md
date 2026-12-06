# Three-column strict pair: independent compile-only object review

**Both full tiles retain three output accumulators across their serial
reduction. The width-one/two tails do not.** This is an object-code result:
neither prototype nor control was linked or executed by this experiment.
No conclusion about latency, production qualification, or default policy.

I inspected the output of the single recorded replay of `bc795048` in
`/var/tmp/mdslc-pair-column-peel-rxv5hnj6`, without rerunning it.
The replay's control LLVM **and object** are byte-identical to their
compiler-issued `c1f1fcd2` references (SHA-256 `ae8271384a05…`,
`66c9c31a58e7…`). The experimental postbuffer graph, LLVM and object hash to
`9779462674322c3b7bf24d29fb323afed43aeeed384fd591228a1e9567d243e1`,
`899d373a8c69dcc9bf67011fb82f45805c1e14a2e2ec4136d2854c33bdaf55e6`,
and `7696b1ff7b741bb37731f26aa4f811ed5ae44e5da282fd22fa95d7e54e3e5d78`.
These identify inspection outputs, not production issuer pins.

On the admitted nonnegative shapes, each outer row panel has
`min(4,M-row)` rows. The two producer column loops partition N at
`3*floor(N/3)`: exact three-column subviews first, then at most one
remainder of width 1 or 2. Both bind A and B to the same private panel,
with maps `(row,red),(red,col)->(row,col)` and the whole K reduction.
Only after both loops finish does the consumer read that panel and D,
partitioning P by the same rule and reducing over the whole N into E.
The next row panel cannot start until both consumer loops finish. E is
filled with f32 +0 before the row loop; the panel is filled with +0 before
each producer. Thus K=0 leaves the panel +0 without suppressing a nonempty
consumer (important for 0×Inf), and N=0 leaves E +0. No new claim about
caller guards, representability, empty bypass, or source failures.

The raw LLVM has four separate, unflagged f32 multiply/add bodies, five
descriptors and the same two aligned-data `noalias` formals (22 for E, 29 for
the panel); it does not promise input disjointness. Address offsets below
refer to the retained **relocatable objects**, not loaded addresses:

| Object path | Full producer | Full consumer |
| --- | --- | --- |
| Control C-interface wrapper (math inlined) | Per-term destination stores at `932/938` packed, `960` scalar | `a42/a48` packed, `a70` scalar |
| Peeled wrapper `c90` → call `d04`, relocation `d05` to its defined leaf | Backedge `560–5b4`; write two lanes + one lane at `4e0/4e4` on exit | Backedge `900–950`; write two lanes + one lane at `890/895` on exit |

Both new full paths load the initialized outputs before the reduction. Their
optimized LLVM backedges carry one `<2 x float>` and one scalar phi through
two successive terms: neither pair is combined horizontally. The odd last
term feeds the same exit stores; a zero-length reduction bypasses the stores.
The machine backedges contain no stores, calls, or accumulator spills; the
wrapper's descriptor stack traffic is not a reduction spill. Both remainders
still load/add/store per term (`7df`, `b9f`). The separate vector code emitted
for remainder width at least eight is not taken for a valid remainder ≤2.
No FMA in either object; the only undefined symbol is still `memset`.

The control processes groups of eight columns using two four-lane operations
where widths permit. The prototype trades that packing for two live lanes
plus one scalar, revisits input rows across column triples, and introduces a
real wrapper-to-leaf call and descriptor marshalling. The leaf grows from
1,432 to 3,210 bytes, the wrapper shrinks from 1,459 to 129, and total
`.text` grows from 2,899 to 3,345 bytes (+446). Dynamic traffic, cache
behavior, whole-region speed and linked-artifact ownership remain unmeasured.
Even the control's full-suite qualification does not transfer to this object.
