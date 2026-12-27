# Strict map chain: caller and artifact checks

Test-only change against `022510f5fad5e65c2c1636fecf556f3e40739dd6`. The
integration owner supplies the option, lowering and CTest registration.
Run [map_chain.py](../../../compiler/tests/typed_math/map_chain.py) with
`--driver <mdslc-region>` or `--install-build <build>` under the same
environment as the map-pair tests.

- The [rank-eight source](../../../compiler/tests/typed_math/map_chain.mdsl)
  has 18 arithmetic sites. The expected fused terminals are f7 and f12
  (same multiply/add tail, different subtract/divide prefixes), f18 (axis
  sum), f28 (full sum at the eight-operation limit). Fourteen earlier
  producers keep checks and issue no handles. The independent C++ caller
  checks f32 ties before squaring and in both folds, subnormal and nonfinite
  inputs, caller FP restoration, shifted aliasing, observation ownership,
  empty shapes, read/map/late failure sites and retained publications.
- Standalone mode compares the unchanged source under default and explicit
  policies. A rank-one fixture repeats an identical recipe, starts with
  repeated inputs, then leaves a short run fresh. Refusals cover an overlong
  run after three valid ones, short runs, other operands, intervening effects,
  escapes and retained dimension uses.
- Installed mode compiles an ordinary consumer against the relocated headers
  and issued shared region, with retirement at `8:7,13:12,19:18,28:1,28:2`.
  The test checks source/stage binding, terminal-only recipe sites, original
  operands and shape witnesses on the success path, strict loop SSA, linked
  dispatch and ELF ownership.

Local checks in the test-only worktree: `python3 -B .../map_chain.py --help`
loaded the harness; in-memory checks verified signature fields, six distinct
refusal inputs (mocked writes/commands) and binary32 tie discriminators.
No compiler build, CTest, generated artifact execution, timing or qualification
was performed here; the integration run must establish those results.
