# AVX2 integration: restore the unknown tile-realization diagnostic

The [ARM64 scalar job](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47573610700/job/145841817073)
failed `driver.source_pattern.phase_mutations`: 74 checks, one failure, the
unknown typed tile-realization assertion. The job checked out synthetic merge
`35a4d7b1fe746d119a7ee5c8364da30f14de3adb`, with the same root tree
`bedf0e9d6ac7751755e6d60db6405aa4fc11b0ba` as submitted `b1c27cb`.

The witness passes valid tile text `"3,5"` and
`static_cast<SourcePatternRealizationV1>(-1)`. The AVX2 change classified
everything except the two tiled values as a known non-tile schedule **before**
the closed enum switch rejected unknown values. It still refused the request,
but reported the wrong cause; this is not a newly admitted recipe, an ARM
arithmetic bug, or an unsupported-hardware skip.

The fix runs the existing exhaustive option classifier first. The original
exact-diagnostic tests for unknown parse and invocation remain unchanged.
Additional controls pin the existing non-tile refusal for scalar, strict pair
and strict AVX2. The two admitted tile grammars and their parsing, option
spelling, runtime, defaults and artifact issuance are unchanged.

Independent source/log inspection and `git diff --check` only on this branch;
no build or test execution. Requalify the ordinary and peeled phase-mutation
tests, source/refusal coverage and the exact corrected head's hosted gates.
Frozen `b1c27cb` qualification/preflight evidence is not execution of this fix.
