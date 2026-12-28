# Filter bank: repeated source issuance

One Linux x86-64 scalar installation of `61f33f9e4c983c9424e054d31c3f0759e1c41ec7`
(Clang/LLVM/MLIR 21.1.8). Eight new driver processes, one unmodified
[producer](../../../compiler/examples/filter_bank/score.mdsl) and CWD.
`--region score --pipeline mlir-native --candidate generated-strict
--native-shims baseline --shared-region`; A = `--optimization none`,
B = `--optimization fuse-map-sum`. New equal-length output directories,
same basename. Within each policy, **every relative filename, length and
byte matched** across four requests, including the entire private bundle.
Not directory metadata. Not a cross-install or cross-path guarantee:
source and SDK paths appear in the public library.

Both public libraries were 127,256 bytes but differed across policies:

- A: `4ec8e83a324aab30731400b7ca29605d32c634aef902e1f6b2e2170661d524ef`
  (56 total files; 51 stages; 420,786 private bytes).
- B: `264a7a12dc8da65ed2ab355014a0ae76344357945a15a26163632ea69e7a593d`
  (57 total files; 52 stages; 406,724 private bytes).
- Same source context `sha256:0500919df6db99563c439123b37c6d9fda356c1b86d83831df2d5766f4d9012a`.
  B checks the map at 9, then the mapped reduction at 10.
  Neither an inspection file nor a checksum grants execution authority.

Single logical CPU 10, nice +10, no parallel campaign builds. Clocked
driver invocation to wait4, excluding later client/link checks. Cache
history uncontrolled, sibling not reserved. Peak RSS from wait4, not a
sum of memory across the process tree.

row | policy | wall s | CPU s | max RSS KiB
--- | --- | --- | --- | ---
11 | A | 6.539720 | 6.537196 | 130960
12 | B | 6.485686 | 6.483229 | 130792
21 | B | 6.513751 | 6.512422 | 130340
22 | A | 6.512273 | 6.509711 | 131044
31 | B | 6.488363 | 6.487042 | 130944
32 | A | 6.916639 | 6.915051 | 130644
41 | A | 6.484197 | 6.482859 | 130520
42 | B | 6.496386 | 6.493893 | 130808

Descriptive only. Median 6.526 vs 6.492 s; B/A wall ratios
0.991738, 1.000227, 0.938080, 1.001880. Two pairs favor each policy;
do not drop row 32 or infer that either compiles faster. Wall clock
CLOCK_MONOTONIC_RAW. Sibling CPU 22 accrued 91 user/system ticks
over the whole wrapper, not attributable to any individual row. This is
not the application execution cost, an exclusive-host measurement, a
cold-compiler protocol or a release reproducibility claim.

## Evidence

All 42 subsequent checks reported success, including 16 ordinary caller
PASS records and the expected loader resolutions. Independent audit
checked 52 pins, all 546 run products, physical output bytes, bindings,
stage and object identities, ELF records, statuses and wall/CPU accounting.
The temporary public host LLVM and export script hashes are receipt
observations, not independently rehashed survivors.

Local ignored `benchmark_reports/alpha-advancement-20261217/issue-diagnostic`:
`/usr/bin/python3 -IB run.py replay --summary <summary-sha256>` passed
against the original sources and installation without reissuing.
Independent repetitions require a fresh workspace, pinned clean issuer,
same working directory for all calls, and the original AB BA BA AB order.
The full path-sensitive [input contract](../../mdslc/CLOSED_REGION_HOST_CONTEXT_V1.md)
also binds physical identities and timestamps. SHA-256:

- Plan: `47339ee1e8f04fca5d976226af64963fbd308bb4f4ebcae47f02ba0746dd07e2`
- Preparation: `905b7e99953331d5e2a01e3b0ece162420d49712022615755e60b943e89a4c9f`
- Issuance: `5a80c246cc383cbf3133d892cf38b09c41b51b5ba98ed61ce9daecbf672e10e0`
- Summary: `53b30b2f5ab41edbcc879b52a27791580f7d85fd4386a6eb6d3ac5175dfaa149`
