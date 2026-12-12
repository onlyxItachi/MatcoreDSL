# Rank-three source, loop and ELF audit — 2026-12-07

The retained Linux x64 Release artifacts from `ed1e2681ad69d31c05a7e145f769b254814e26ea`
(tree `af141611abd5a44714bc08b83c9c185380bd2406`) support dense dynamic-shape f32 rank-three
Add and ordered all-axis Sum, not unrestricted rank-N execution. The producer ran
the issuer and proposal tests (2/2, 0.86 s) and `driver.typed_math_rank3` (1/1,
15.51 s total). I inspected the retained source, MLIR, manifests, objects and
ELFs independently, without rerunning the compiler or executables.

- **Source authority.** The main executable graph takes actual function
  references for rank-three Add (frontier 3), rank-three Sum (7) and scalar Add
  (8). The earlier reads pass three extents each. Publication and observation
  (4, 5) precede three independent axis getters feeding the potentially
  overlapping late read (6). Sum and scalar Add load f32 only on their success
  edges; scalar publication and observation (9, 10) precede completion (11).
  The second program references only Sum. Other bundled leaves are not evidence
  of source execution.
- **Physical implementation.** Both bundles match all 95 indexed stage hashes.
  Their common `math.o` SHA-256 is `6495479c6331694040a30691eb004f49efdedae4105a68a4e804097781500cc4`.
  It defines 24 strong math symbols, private in each owning DSO. Each source ELF
  names its distinct DSO via `DT_NEEDED`. The main ELF's static control-to-bridge
  edges reach checked runtime specializations for Add and Sum and their local
  rank-three C wrappers; scalar Add reaches its register-only arithmetic leaf.
  This is a static linkage check, not a dynamic invocation count.
- **Numbers and axes.** Actual Tensor/Linalg and One-Shot MemRef bodies retain
  three axes. Add reads each operand once and writes the same output coordinate.
  Sum seeds one rank-zero f32 cell with +0, then reads, adds and stores at each
  coordinate in increasing axis order 0, 1, 2. After the nest it returns the
  final load. In the optimized raw sum, the unrolled inner loop still uses
  `addss` into one accumulator. Independent f32 replay of the eight-element
  fixture gives `-0.75, -1.75, 0.5, 0, -2.25, -2` respectively for orders
  `012, 021, 102, 120, 201, 210`; only the first is the source result.
- **Limits.** The two programs cover 9 expected successes and 11 checked
  failures, including equal-count unequal shapes (also empty), publication
  prefixes, and the same `[n,MAX,MAX]` read succeeding for zero and failing
  for one. Metadata allocation failure is a separate adapter test-double
  result. Both retained bundles are unsanitized. These receipts do not establish
  hosted or installed-path qualification, full regression or a speedup.

One verifier supplies value-type facts after whole-Program success; the ranked
recipe shares the source operations with rank one. The explicit rank-three
native bridge, MemRef ABI and kit are qualification boundaries, not a second
type system. The actual scheduled loads are completely explained (two for Add,
three for Sum). The original post-loop checker nonetheless tolerated an extra
unconsumed load; the standalone diagnostic also needed the production
bufferization gate's single-cell scratch constraint. Source-only follow-ups
`1fa88ee` and `84052c6` check the complete footprint with valid-MLIR negative
fixtures. They grant no import or issuance path and are not covered by the
`ed1e268` execution receipt.

Receipt SHA-256: issuer/proposal log
`acf8b400c5d3a33a4f3c18475df22de27f1f6b520349eaa04229286ca603cc21`;
actual source test log
`7c6270ae64886cbaa18203b1642450c386d92225b27caf6edeabdd746201cdff`.
