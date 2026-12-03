# #114: explicit per-op GPU block-index bounds

This is a closed-verifier repair, not a changed GPU recipe or evidence that an
issued kernel computed an incorrect result. [Issue #114](https://github.com/onlyxItachi/MatcoreDSL/issues/114)
was source-established before this experiment; its proposed witness is now
reproduced with the pinned native Clang/LLVM/MLIR 21.1.8 tuple.

## Contract and minimal change

Pinned [GPU_BlockIdOp](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td)
defines an optional inherent `upper_bound` property. Reaching that bound is
undefined, and an explicit per-op bound takes precedence over contextual bounds.
The classifier's discardable-attribute sweep did not see this property. Its
positional fill checks and GEMM index helper only checked the x/y dimension.

The exact compiler-owned recipe emits no explicit per-op block-index bounds.
The classifier now rejects their presence before target lowering, using the
upstream typed property accessor. It does not solve bounds, restrict source
dimensions, change dispatch geometry, or assert that every possible wide bound
is unsafe. Contextual bounds such as `known_grid_size` are a different property;
these tests do not establish a general classifier for every contextual assumption.

The mathematical seed, operand orientation, increasing K, separate f32 multiply
and add, overwrite, launches, ABI, runtime guards and failure behavior remain
unchanged. Neither supplied IR nor successful verification acquires source or
execution authority. SPIR-V and fused-pair verifiers are unchanged.

## Actual counterexample and focused qualification

Canonical main was `be27ee044c3e1cfa8114a422bffd04cde19d9e70`. The reused
worktree's actual baseline was pending/reviewed PR #135 topic
`f7c483370d3f71b41ec3d35a9c585aa23c105e9b`; the GPU verifier, fixture and
issuer CMake file had an empty path diff against canonical main. This is not
a relabelled canonical build. No source checkout or toolchain was created.

After #121's local regression finished, the existing Release build enabled
**issuer-only** with both GPU runtime options OFF. A low-priority two-job build
completed six actions; the original GPU issuer CTest passed all 18 controls.

1. Test-only commit `552ace893773eaa35854bfe1105b990cc13566de` added separate
   fresh-graph controls for fill/GEMM, x/y and bounds 1/INT64_MAX. Every case
   proved one intended inherent property, unchanged operation inventory and
   generic MLIR validity. All eight were **accepted by the old classifier**;
   the new expected-refusal test failed exactly those eight assertions.
2. M=N=2 admits block index 1, so the four bound-1 cases distinguish the
   intended semantics. The wide cases only test conservative exact-contract
   refusal, not another demonstrated unsafe execution. Erasing each property
   restores the exact printed graph and acceptance. A wrong-type property is
   separately confirmed generic-invalid and refused; it is not credited as a
   valid-IR closed-classifier counterexample.
3. Six-line repair `48a3d9d03d5a046e42e79544a03be7ffca128457` rebuilt four
   target actions. The same CTest passed **61 checks**, 1/1, zero skips/failures.
   CI follow-up `3f5a180bb728bd03e8b1891902a20681182edbf5` enables issuer-only
   Debug/ASan and requires actual registration plus verbose execution. Those
   hosted gates are pending, not inferred from this local Release run.

The existing closed CLI captured seven products for each target before and
after: semantic, structured, bufferized and outlined MLIR, fill/GEMM LLVM IR,
and manifest. All **14 before/after pairs compare byte-identically**, including
bufferized IR that the manifest itself does not hash. This is textual compiler
product evidence; no cubin/HSACO was assembled, no device was launched, and no
physical target, numerical hardware result or performance claim follows.

Raw root: `/var/tmp/mdslc-issue114.ATA6iNNr`.

| Receipt | SHA-256 |
| --- | --- |
| pre-fix-witness.log | `e8677501fc1486f375236480fb65f16378e317b1350f0b77ca5bc5b3b2d2a6b4` |
| fixed-issuer.log | `1900c1affe77362e86f4ce58cad4a158ea0ab48380fde21d91ca8f1611b79b78` |
| fixed-issuer.xml | `1da1f9723e392dd0320d55434e436667f4f0c1b5346fcca5218242b4a1e0907d` |
| issuer-products.sha256 (28 files) | `293c26abc4e30a1253656110327d4ef9bf320707cd00d4e8f642fcd670d48fb0` |

Independent adversarial review, affected/full regressions, final-head hosted CI
and dependency integration remain required. No merge qualification follows from
the author checks alone. No API/ABI, target, schedule, provider policy, imported
artifact interface or public numerical permission changed.
