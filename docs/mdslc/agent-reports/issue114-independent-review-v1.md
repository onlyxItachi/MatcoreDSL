# #114: independent source and retained artifact review

Reviewed `93d88beaa8475081ac77fa81d2db341842d65cb5`, stacked on `f7c483370d3f71b41ec3d35a9c585aa23c105e9b`. The pre-fix witness added tests only (`552ace893773eaa35854bfe1105b990cc13566de`); `48a3d9d03d5a046e42e79544a03be7ffca128457` added the six verifier lines; `3f5a180bb728bd03e8b1891902a20681182edbf5` changed hosted gates, not compiler behavior. No native compiler, target, mutation witness or device was run by this reviewer. The following native observations are independently reconciled from the root's retained records.

- The pinned [upstream definition](https://github.com/llvm/llvm-project/blob/llvmorg-21.1.8/mlir/include/mlir/Dialect/GPU/IR/GPUOps.td#L181-L197) gives the explicit bound priority; an index equal to the bound already violates it. `known_block_size={1,1,1}` says nothing about the number of blocks along M or N. The ordinary outlined graph shows dynamic grid `C.M,C.N` for fill and `A.M,B.N` for GEMM. Each has exactly one x and one y block ID; for compatible matrices with M=N=2 each axis admits ID 1. The four bound-1 cases are meaningful without executing undefined code. The four INT64_MAX cases distinguish the exact recipe from a more permissive bound interpreter, not four additional unsafe executions. In particular the dialect has an implicit maximum and host/device dimensions may be narrower.
- Generic verification precedes the new typed accessor check. The operation walk covers each `gpu.block_id`, and tests presence of the attribute object rather than its integer truth value. Generic-valid but recipe-external metadata now returns a bound-specific refusal before either target-lowering pipeline. This does not reject/prove every *contextual* grid-size assumption. No generated source, ABI, loop order, math flags or actual scheduling recipe changes.
- Read the old/new logs as the Cartesian product of two kernels, two axes, two values. Exactly eight old rows say `generic-valid=1 closed-accepted=1`, with exactly eight expected-refusal assertion failures. Exactly eight post-fix rows say `generic-valid=1 closed-accepted=0`, with 61 checks passing. Each isolated fresh parse starts accepted; site cardinality, original absence, typed property value, no corresponding discardable attribute, same operation count and generic validity are checked. Removing the single mutation must restore identical printed IR and closed acceptance. The i32-typed malformed property is a correctly separate generic-invalid control.
- Independently compared bytes, not only headline hashes, for **14/14** before/after products: two targets × common semantic/structured/bufferized/outlined MLIR, fill/GEMM LLVM, and manifest. Recomputed **20/20** manifest-to-actual-product SHA-256 joins (5 each × 2 targets × before/after), checked both target labels and all **8/8** common pre/post NVVM↔ROCDL comparisons. Fourteen in-memory one-file suffix mutations to the post copies each failed the comparison; no originals changed. The manifest does not itself hash the bufferized MLIR; its direct retained-byte comparison matters. Common bufferized SHA `b293a1e1cac243901ad49868396b1378c9565cb39061a12e36ba87e51e2fc228`; NVVM/ROCDL manifest SHAs `56d8b1a48999d60a74b75d60442a34ac7ce347e245572aa13dc8e4cae81f8dc4` / `747e94d9c91fc7af36935d1e8af0a5c9beed6512e76e92cd8df07e395daad519`.
- Original JUnit: baseline issuer 1 passed (18 checks), pre-fix witness 1 failed as intended, post-fix issuer 1 passed (61 checks), affected selection 12 passed/0 failures/0 skipped. Build cache was issuer ON, NVVM/ROCDL runtime options OFF. The device-named source/fused/frontier selections in this configuration are not device execution. New Debug and ASan+UBSan jobs separately require exactly one selected issuer CTest and verbose execution, without removing previous checks. Their eventual actual results, instrumented Matcore vs prebuilt upstream, and full regressions remain separate from the recorded Release evidence.

**Disposition:** no blocker for full regression and exact-head hosted qualification. No new performance or hardware qualification, public/imported IR authority, new schedule or source-feature claim. Review did not approve/merge a PR. Pre-fix/fixed witness log SHAs: `e8677501fc1486f375236480fb65f16378e317b1350f0b77ca5bc5b3b2d2a6b4` / `1900c1affe77362e86f4ce58cad4a158ea0ab48380fde21d91ca8f1611b79b78`.

Later full-regression status (not a revision of the focused results): the partial 354-selected log records two package tests, `package.experimental_regions.closed_source_inaccessible` and `package.installed_source_inaccessible`, refusing a configure-time source-commit binding to `f7c48337…` rather than actual `93d88bea…` before reaching their payloads. I independently read the original failure strings and corroborated the stale SHA in the producer's `CTestTestfile.cmake`. The run was still in progress. This is an **open local qualification gap**; retain both failures and their eventual precise reconciliation, and do not claim a clean 354/354.

## Second independent review after local resolution

The separate `diagnostics118_design62` lane (`gpt-6.2-astra`, `ultra`) reviewed
`5a0baf466a70dc7e9f35aacf11c565d3761108f9` without a compiler/device/test rerun
or repository mutation. This does not substitute for or rewrite the review above.
It confirmed the same compiler subtree `5f4c121fea1c11a7cb117f761fa4f43855c33332`
at 93d88be, 3b55c96 and 5a0baf4, with unchanged workflow across those heads.
All ten receipt hashes printed in the author report, all 28 product hashes and
all 14 before/after byte comparisons independently matched. The eight old accepts,
eight new refusals and 61 passing checks match the exact intended obligations.

The completed full XML records 354 cases/three failures/zero skips: two actual
f7c483-to-93d88be binding refusals, plus the incomplete 60.11-second sanitizer
diagnostic. Separate refreshed five-test XML includes both actual package
payloads, with experimental producer 3b55c96, and zero failures/skips; the separate
vector gate reports 388 checks. Default and offline sanitizer replays are distinct
results, neither a clean354/354 nor proof of the original timeout's network cause.
The unchanged harness requires overflow and generated-name substrings, not a
structural stack-frame parser. Author wording was narrowed accordingly.

**Second-review disposition:** no local blocker to exact integrated-head hosted
qualification. Debug/ASan issuer-only registration and verbose execution remain
required; source tree identity alone does not qualify that future head or merge.
