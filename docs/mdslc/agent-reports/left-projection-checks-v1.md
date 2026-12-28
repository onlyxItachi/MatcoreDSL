# Left broadcast projection: driver checks

Base `9c0c067d8aa66f41b1fbc759af30aba53a5fd5f2`. Test-only companion to
the oriented `fuse-map-chain` implementation, not a standalone qualification.
The existing [project-chain driver](../../../compiler/tests/typed_math/project_chain.py)
adds one [region](../../../compiler/tests/typed_math/oriented.mdsl) per mode.
The executable uses default fold traversal. The relocated SDK case links
an ordinary [caller](../../../compiler/tests/typed_math/oriented.cpp) to
the issued library with input-order traversal and temporary retirement.

- f6 and f11 compute twice the signed difference in opposite orders using
  the same physical inputs and ABI bits. Only the left recipe adds `_left`.
  Publishing both over A distinguishes its original value from the f14 read.
- f15 has the wrong like-value for that new read. f18 has another use
  of the broadcast. Both must issue real tensors despite nearby projections.
- f26 sums `T - (A / T)` over axis 0. The `_pre4_args4_left` recipe must
  reuse logical Y from the full first input and retain the small original
  A through the terminal. Empty folds, ordered rounding, signed zero and
  failures at f4 and f23 check the numerical and observable prefixes.

Checks cover bound policy and sites, success-edge handles, guard and
terminal arguments, loop indices and f32 SSA, linked bodies and ownership.
Existing standalone `project-broadcast` refusal coverage stays in
[projection.py](../../../compiler/tests/typed_math/projection.py).

Local checks: `git diff --check`, isolated `python3 -IB` import and signature
checks. In-memory synthetic inputs exercised the new loop and control
inspectors: valid examples accepted; six index/arithmetic and five
call/identity mutations rejected. No compiler, C++ execution, installed
SDK, timing or CI run here. Integration must run
`driver.typed_math_project_chain` and its `_installed_relocated` counterpart
with the companion implementation.
