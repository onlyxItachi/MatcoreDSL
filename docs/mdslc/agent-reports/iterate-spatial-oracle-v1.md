# Independent spatial iterate oracle

Test-only base: `1ca56575492cdece9e9f2af55afa884aa1c55cbb`.
The [rank sweep](../../../compiler/tests/typed_math/iterate_ranks.py)
uses the same source for the default schedule and explicit
`--optimization vectorize-iterate`, adding one issuance per driver test.
Each executable checks its own results against ordinary C++ arithmetic.

- Ranks 1–8, final extents 0–9, offset buffers, odd row strides, dynamic
  counts, zero-trip payloads and signed zero. Empty grids take counts up
  to `INT64_MAX`; the next count must still fail at the iterate site.
- Four overlapping matrix publications reuse the immutable original seed.
  A scalar step feeds a literal affine step; a separate dynamic step
  computes `s - c/s`. Both groups and tails have inputs that distinguish
  separate rounding from contraction or rounded reciprocal multiplication.
- Held observations outlive the result. A bad count at frontier 40 must
  beat a denied publication at 41. Either failure leaves ten completed
  publication/observation pairs and the affine result in external storage.

Static checks only: Python syntax, in-memory generation with a mock driver
(43 frontiers, 12 iterate sites, both failure lines), binary32 arithmetic
controls and `git diff --check` passed. No compiler, executable, artifact
or CTest run here. Integration must verify `driver.typed_math_iterate`
and `driver.typed_math_iterate_installed_relocated`; numerical agreement
alone would not establish which schedule executed.
