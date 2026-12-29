# Temporal spatial comparison: installed client

Base `3071a48330f7d53834423348bed2d91a919cf507`. The consumer-only
`MDSLC_TEMPORAL_VECTORIZE` selector maps N → U and F → V in the existing
six-arm square. It excludes `MDSLC_TEMPORAL_SPECIALIZE`. The launcher
must supply U, V, L and R symbols and paths in that order. The client
checks all four owners before and after the run. V has R's signature
and its own source identity. No additional output or timing rows.

In check mode only, V and R take the same independent step-major oracle,
guarded buffers, caller FP state, result/observation and failure checks.
Six rows at widths 3–7 cover counts 1, 2 and 9, shifted overlap, in-place
publication and denied output. Zero steps rotate signed zeros, NaN
payloads and subnormals through every column. The high bit must fail
at 11:17 after the read (10:15) and before publication (12:3), even
on empty tensors. Competing faults exercise this order. Source paths
are checked against the absolute study source directory.

Static checks only: `git diff --check`; source coordinates and unchanged
square, study and checksum blocks compared to the base; independent
binary32 arithmetic check (`Math.fround`) for k = 1…42. With seed k/64
and offset −2 each tested nonzero dynamic count gives 42 distinct finite
results. Cancellation at (1 + k·2⁻²³)² − (1 + 2⁻²²) distinguishes all 42
separate multiply/add results from FMA. The gradual-underflow inputs
give exactly 2k² + 1 units of 2⁻¹⁴⁹. No static discrepancies found.
No compiler, SDK execution, timing or CI run by this author. Source
issuance, schedule evidence and execution remain integration checks.
