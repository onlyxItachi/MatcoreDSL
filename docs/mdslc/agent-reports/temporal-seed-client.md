# Temporal comparison: borrowed and owned seeds

Base `8340a467d52dcabe981fe06e222848ebe9d9ef4f`. The [consumer](../../../compiler/benchmarks/temporal/consumer.cpp)
selects `MDSLC_TEMPORAL_SEEDS` separately from the specialization and
spatial studies. Supply P, V, B, R symbols and paths in order. All four
entries use the runtime-count source with only its name changed. P/V
request vectorized iteration, B/R the scalar schedule. P/B request
borrowed inputs, V/R owned reads. The launcher must verify those requests
and issued artifacts; the client checks entry ownership, not the mechanism.

Check mode applies the spatial probes to all four SDK entries. Counts
0, 1, 2, 9 and 2⁶³ exercise identity, overlap, denied publication and
ordered failure checks, including invalid counts on empty shapes. The
four-step study retains the original C and D controls, cells, order,
clocks, checksums and observation checks. No extra timing rows.

Source checks only: compared the oracle, study, clock and spatial probe
bodies to the base (allowing the probe helper rename). Checked declaration
signatures and read/iterate/publish coordinates 10:15, 11:17 and 12:3
for each renamed source. Independently substituted all four study label
sets into the square: 36 distinct arm/position pairs and 30 directed
adjacencies per six-row half, with reversed row order in the second.
`git diff --check` clean. No build, SDK execution, timing or hosted CI
by this author; physical validation remains with the integration owner.
