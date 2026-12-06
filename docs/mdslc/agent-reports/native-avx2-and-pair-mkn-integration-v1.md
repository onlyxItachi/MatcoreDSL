# Combining forced native AVX2 and the strict-pair MKN recipe

This is source reconciliation, not combined execution or performance qualification.
The integration branch began at the frozen MKN timing producer. Its first
normal merge, `3f3ac306cf0400439b83c028027cf87c02abcb32`, has parents
`7405e8f9165d513bd451aeb735f3f29b587af46b` (pair MKN) and
`1a03c881262821c915862376a39d5ffa9f7a3775` (forced native AVX2).
The next merge, `17f3352ff8cd2de9a099a40cf6b31e1aeff7c80b`, has parents
`3f3ac306cf0400439b83c028027cf87c02abcb32` and canonical
`2e1e48f1235dea430d863b1ebf283745210bb0d2`. That merge contributed only
the three #144 documentation files. Its tree is
`494ec7f6f5c4245474a26f443f99f428182cbffa`.

Only two files needed manual resolution: the benchmark runner takes the union
of the phase names (default still `baseline`), and its test file takes the
union of the imports and tests. The two protocols remain separate: observable
intermediate / forced AVX2 / optimization none versus pure pair / forced
generated-strict / strict-fused-pair. The three fixture files are byte-identical
to both parents. No combined ISA/fusion request or new executable default.

The sole overlapping production file, `MatcoreCpuGemmCandidate.cpp`, merged
mechanically: #147 passes the selected ISA to the single-outline issuer; #148
moves the existing row Transform literal into the private shared header. Its
522 raw bytes match the old #147 literal and the #148 header exactly
(SHA-256 `ed133bffd85e9854cd2c53ea9b969054afa58f824b10a59c4173b2a5d40610c5`).
The complete fused issuer, its header, the shared header and the MKN benchmark
gate are byte-identical to #148. Outside the two conflict paths, the combined
source tree matches the independent Git merge-tree projection including main.

The harness unit tests passed **16/16**; the method set equals the union from
both parents. `git diff --check` against each feature head passed. No compiler
build, CTest, benchmark or hosted CI was run for this reconciliation. Expected
registration in the combined x64 configuration: 10 generated-pair tests, 237
in the broad sanitizer selector, 11 in direct native sanitizer; exact-head
discovery, physical execution/skips and installed/relocated checks are still due.

The stock candidate DSO and the scalar- and AVX2-hole kits contain the pair
object; the pair-hole kit excludes it. Rebuild and verify those actual identities,
both private source routes, the ordinary baseline and their rejection cases on
the combined producer. It does not match the exact production tree at the MKN
pin, and must not substitute for frozen `7405e8f` versus `8af58bd` in the
registered experiment. Keep each earlier producer's evidence attributed to it.
