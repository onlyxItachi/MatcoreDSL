# Whole-static vector admission: integration checkpoint

## Canonical identity and scope

[PR #132](https://github.com/onlyxItachi/MatcoreDSL/pull/132) normally merged as
`be27ee044c3e1cfa8114a422bffd04cde19d9e70`, parents
`ef865b868e1640de1b54656c29262c749bc507cd` and reviewed topic head
`0711e4564b9accd939a5a09711e035a9440dbb24`. Its complete tree
`d2d0a06ea1b98b9b862e4a492ef512ebd15894fc` equals the reviewed head.
Canonical main fast-forwarded cleanly; #120 closed completed.

The existing optional inspection recipe creates transient M*N*K vectors, not
only final rank-two vectors. Positive checked quotient arithmetic now proves
all logical element counts fit signed i64 before cloning/applying Transform
to any function. This does not impose a source tensor-size, byte-size,
profitability or hardware vector-width policy. No runtime, emitted kernel,
execution authority, public API, default or semantic contract changed.
See the [recipe](../STRUCTURED_GEMM_VECTOR_READINESS_V1.md) and
[independent source review](vector-element-count-independent-review-v1.md).

The arithmetic oracle uses 192-bit APInt; large accepted cases remain
arithmetic-only. Four oversized metadata cases separate pairwise from
triple-only overflow; a later invalid function proves all-site rejection
without a partial artifact. The original structured input remains unchanged.
An independent Python arithmetic model covered 8,533 triples, not an
independent native execution. This is a source-established representability
repair, not a reproduced old crash or general untrusted-IR firewall.

## Local validation and retained negative results

- Exact opt-in Release target: eight build steps, then 1/1 CTest, **388 checks,
  zero failures**, no skip. Four affected structured/contraction/certificate
  CTests passed at final head after the combined build refresh.
- Full reused Release build: **350 passed / 2 failed / 0 skipped of 352**,
  1352.09 seconds. Both installed consumer/C17 tests correctly refused their
  old unmarked scratch containers before installation. Those directories were
  neither adopted, moved nor deleted.
- Each exact runner subsequently passed using a new external owned scratch
  child, with the same source/build and otherwise identical arguments. Consumer
  covered relocation, build/run, source/header/runtime-header rebuild, no-op and
  semantic capability; C17 compile/link/run authenticated all 15 public exports.
  These are separate direct resolutions, **not a rewritten clean 352/352 run**.
- Hygiene and whitespace passed. Local Release evidence is not a claim of a
  local complete Debug/sanitizer build; those exact configurations ran in CI.

External evidence root: `/var/tmp/mdslc-issue120.K08dNsoL`.

| Receipt | SHA-256 |
| --- | --- |
| full-regressions.log | `41612ed7198dc6a694db0c7b0390d7759e642ad4c59f3f8c55be1a9340629774` |
| full-regressions.xml | `7aafb4451dfbb75d27eb185592bd565604036a9a7517b78f380af64a75a00bd7` |
| consumer-fresh.log | `73b121144fd46d1d765bc5845d1644507ff29f9b73e7040e9e5543d577b01244` |
| c17-fresh.log | `5b624aee95ffd2c7901e83831dbcce37b41b7980796bb49b3d4278f9a4ed1bff` |
| pr132-hosted-ci-independent.md | `7b7df8a5cdfc51d51d1254bea4c5389c2303afe8fd8a05c0a721aaff5f7c09bf` |

## Hosted and independent gates

All **26 final-head jobs across eight attempt-1 runs succeeded**, with no
rerun, cancellation, missing job or stale-head substitution. Independent review
read the completed logs and exact registrations, not merely green badges.
Root separately checked the final census, source and canonical merge identity.

| Workflow | PR run | Push run |
| --- | --- | --- |
| Native Linux (nine jobs each) | [47014729659](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014729659) | [47014707145](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014707145) |
| Windows | [47014729648](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014729648) | [47014707219](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014707219) |
| ARM64 (three schedules) | [47014729572](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014729572) | Not triggered |
| Legacy | [47014729741](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014729741) | Not triggered |
| Hygiene | [47014729704](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014729704) | [47014707185](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47014707185) |

Actual scopes, each PR/push unless distinguished:

- No MLIR: OpenBLAS off 91/91; required 92/92, no skips.
- MLIR enabled, OpenBLAS required: 358/358. OpenBLAS off row-contiguous: 356/356;
  parameterized output pattern: 354/354. No skips in these rows.
- MLIR enabled, OpenBLAS disabled, vector readiness enabled: push 359/359;
  PR **340 passed plus
  19 AVX-512 skips of 359**, no failure. The 19 comprise one packed runtime,
  13 strict-ISA and five output-pattern cases. The vector test actually passed
  in isolation and the full suite on both workers.
- Both Debug jobs: exact vector registration, actual vector execution and
  357/357 full-suite passes, no skips. Nonverbose Debug output does not print
  an independent internal assertion count.
- Both ASan+UBSan jobs: exact vector registration and 1/1 verbose pass with
  **388 checks / zero failures** each; retained 236/236, SPIR-V 2/2, private
  peel 44/44 and source peel 4/4 all passed without skips. Matcore's predicate
  and test were instrumented; prebuilt LLVM/MLIR were not thereby rebuilt with
  sanitizers or debug assertions. Both separate TSan scopes passed 4/4.
- Both Windows jobs: Release 52 passes + one skip of 53, Debug runtime 32
  passes + one skip of 33, focused ASan 1/1. Skips were packed AVX-512.
- ARM scalar/output-tiled: 130/130 + 44/44 + 4/4 each; row-contiguous:
  132/132 + 44/44 + 4/4. No skips. These do not qualify the vector recipe.
- Legacy smoke and hygiene passed. Legacy NVIDIA SM90 subcases remained
  unavailable/skipped, not physical GPU qualification.

There are 23 skipped CTest invocations across three jobs, not 23 unique tests.
No timing, GPU execution or broader target claim follows. PR workers checked
initial test merge `b5b034871f77619cfe7427fca723643d027c4fd2`; after PR #131,
GitHub recomputed `9fbf28a09b5c170f345eb7b46bc3ec2905338f5e` with actual
parents ef865b8/0711e45. Both full trees equal the normal merge tree. They are
not claims that jobs checked out a later merge hash. Post-merge CI is separate.

## Next boundary

[#116](https://github.com/onlyxItachi/MatcoreDSL/issues/116): repair the strict
single-GEMM sm89 object gate's missing immediate-FMA spellings using actual
opcode/modifier fields and bounded CPU-only falsifiers. Retained disassembly
can establish format compatibility, not new GPU execution. This does not change
issued arithmetic, numerical permissions, defaults or architecture. P7's one
bounded performance result, #15's incomplete parity and the independent SPIR-V
track remain unchanged.
