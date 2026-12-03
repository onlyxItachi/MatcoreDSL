# Effective install-layout qualification: integration checkpoint

## Identity and scope

[PR #135](https://github.com/onlyxItachi/MatcoreDSL/pull/135) normally merged as
`457148fbc7813fa3f89f9add203e96c4cbca3f27`, parents canonical
`08be6ad3e71650fd0dd54e930d24ccb1025b53a4` and reviewed head
`f7c483370d3f71b41ec3d35a9c585aa23c105e9b`. Complete tree
`444480f9218cd68f6c89f5de4194f93f2cdd2083` equals the reviewed topic.
Canonical main fast-forwarded cleanly; #121 closed completed.

Two production corrections: Runtime exports the actual configured INCLUDEDIR;
the Unix planner computes its loader path from the effective BINDIR to LIBDIR.
The default include path and `$ORIGIN/../lib` behavior remain unchanged.
Private test runners follow four ordered effective GNU install directories,
validate before installation, preserve #110 scratch ownership, physically move
the installation and check their own selected SDK. The C17 test retains all
15 exports and real compile/link/execute checks. This is not an installed public
layout format, a new ABI, or authentication of arbitrary producer build scripts.

Install children do not inherit DESTDIR or CMAKE_INSTALL_MODE. Runtime search
filtering excludes ordinary inherited entries containing Matcore while retaining
provider-only entries; it is not a general hostile-loader proof. A provider
co-located in an excluded foreign-runtime directory is not retained. Defaults,
source/region contracts, issued arithmetic and all runtime policies are unchanged.
See [author record](issue121-installed-layout-v1.md) and
[independent source review](issue121-independent-review-v1.md).

## Local qualification

Four real Linux payloads at engineering `e38c972aefdffb97d7935adae45d28dc5a2d2f91`:
default and nested consumer/C17, each with a fresh owned root. Nested tuple:
`libexec/matcore`, `sdk/include`, `vendor/libs`, `assets/data`. Each consumer
compiled, linked, ran, checked source/header rebuild and no-op behavior, selected
its own moved package and ran its relocated planner. Nested ELF RUNPATH is
`$ORIGIN/../../vendor/libs`. Each C17 run authenticated all 15 public exports.
Linux has no DATADIR asset; actual prerequisite-JSON placement is Windows evidence.
The existing consumer CLI smoke is not comparative performance measurement.

Only the independent-review document changed from that producer to final f7c483.
At final f7c483, **351/351 selected CTests passed, zero failures/skips**, 1352.16s.
Two old unmarked installed scratch roots were deliberately excluded; the four
real payloads above are separate evidence, not a claim of clean 353/353. Old
scratch and P6/P7 measured SDKs were not adopted, removed or overwritten.
The 32-method safety suite had 30 passes + 2 native-Windows-only skips on each
tested Python 3.12.13/3.15.0a7 interpreter. Review reproduced Python 3.15's
removed `is_reserved` API before its bounded compatibility correction.

Evidence root: `/var/tmp/mdslc-issue121.LSZ7mPjx`; configuration, registered-argument
derivation and eight package receipt hashes are in `linux-qualification-plan.md`.
Final local log/XML hashes:
`285a1bb1e222031116e09f61890c579c4115a486c72d601bb7b785f1cb24be60` /
`84697650db486b70c2ba8e90e1490474de6bc967ae29b2fec506a291d1ee19cc`.

## Native Windows and retained release artifact

Both PR/push Windows jobs actually passed default Release 53/53, Debug 33/33,
focused ASan 1/1 and nested-layout consumer/C17 2/2, with zero CTest skips. The
custom step runs **after** freezing the original default ZIP and its reports.
Push artifact 15682862439 is 14,326,193 bytes, SHA-256
`7bad3d092486cfd9da3f9f7154559f43571d95028d55dca448bbb07d6e553729`.
Root and evidence reviewer independently streamed/rehashed its inner default ZIP:
`676d95f2a5c82e3528626e4fd856d7ae44be5ed14d8af2d225b86ad8145d824b`,
equal to the pre-custom-step log. No replacement custom payload was published.
The default artifact report covers 17 files/15 exports; the enclosing uploaded
archive separately contains custom JUnit with exactly two executed, non-skipped
tests. Per-case stdout is truncated, not a full nested log.
The separate PR artifact's digest was observed through API/logs but its second
archive was not downloaded/rehashed. No downloaded content was executed locally.

## Hosted final-head gate

All **26 jobs / eight attempt-1 workflows succeeded**. Source review was by a
separate independent reviewer; the layout author reconciled hosted receipts,
and root separately checked the final census and merge identity. The author is
not presented as the independent source approver. No stale-head, cancelled or
missing job was counted. Evidence receipt `pr135-hosted-ci-independent.md` SHA-256:
`759071e620475eaafce1a661d46fe12ced1c7a3e8e0d1d7b3d70fe3dd91572e0`.

| Workflow | PR run | Push run |
| --- | --- | --- |
| Native Linux, nine jobs each | [47027302302](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027302302) | [47027230621](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027230621) |
| Windows | [47027302314](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027302314) | [47027230622](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027230622) |
| ARM64, three schedules | [47027302366](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027302366) | Not triggered |
| Legacy | [47027302374](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027302374) | Not triggered |
| Hygiene | [47027302687](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027302687) | [47027230813](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47027230813) |

Actual PR/push scopes: MLIR-off/BLAS-off each 90 passes + one skip /91;
MLIR-off/BLAS-required 92/92 and 91+1/92. MLIR-on/BLAS-required each 359/359;
vector Release each isolated 1/1 + full 360/360; Debug each 358/358; sanitizer
selections each 236/1/2/44/4; TSan each 4/4. Row-contiguous PR 338+19/357,
push 357/357; parameterized-output PR 355/355, push 336+19/355. All three single
skips are packed AVX-512; the 19-skip groups comprise that runtime, 13 strict-ISA
and five output-pattern cases. These are skips, not hardware passes. ARM scalar
and output-tiled each 130/130+44/44+4/4, row-contiguous 132/132+44/44+4/4. No other
CTest skips; legacy SM90 subcases were unavailable, not new device evidence.
All 14 Linux full suites executed both installed tests; all ten applicable
region-enabled suites ran SASS. Prebuilt upstream MLIR was not re-instrumented.

Fifteen PR logs checked out `fc3b78dfa8bf768a641a6351fea8c48a11e87896`;
eleven push logs checked out f7c483. After dependency #133 landed, regenerated
test merge `3fd63f7a806f74723418e825988d49e66689a206` had the actual final
parents above. Both complete trees equal the final canonical merge tree.
Jobs did not retroactively execute the later canonical SHA.

## Next boundary

[#114](https://github.com/onlyxItachi/MatcoreDSL/issues/114): the exact closed GPU
issuer classifier must see inherent block-index bounds, not only discardable
attributes. Qualify the retained generic-valid tight/wide property cases, reject
recipe-external bounds and preserve actual issued products. No new execution
or hardware claim.
