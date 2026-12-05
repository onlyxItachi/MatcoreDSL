# Strict single-GEMM SASS gate: integration checkpoint

## Exact identity and bounded claim

[PR #133](https://github.com/onlyxItachi/MatcoreDSL/pull/133) normally merged as
`08be6ad3e71650fd0dd54e930d24ccb1025b53a4`, parents
`bafd5f196b321e4272a3ae01325c115adc9d930f` and reviewed head
`5e465551bf1bf3519905ca6466dff4f0374e8c6c`. Complete tree
`93966333acb2aa8c77a28debc3b53796b292a007` equals the reviewed topic.
Canonical main fast-forwarded cleanly; #116 closed completed.

The test gate missed documented immediate FMA opcodes. It now separates actual
PC-prefixed instruction slots, predicates, opcodes and modifiers from operands,
labels and metadata. Existing fused/matrix/FTZ refusals remain, and GEMM must
contain separate FMUL/FADD within its own kernel. Malformed framing is refused.
Operands remain opaque except the three-field FMUL/FADD check. This is not an
exhaustive instruction/rounding decoder, numerical proof, assembler or executable
IR authority. No issued arithmetic, ABI, runtime, AMD gate or GPU policy changed.
See [implementation evidence](issue116-single-gemm-sass-opcodes.md) and
[independent source review](issue116-independent-review-v1.md).

## Local evidence

Six unittest methods with subcases and the real registered CTest passed.
Both retained genuine sm89 fill/GEMM images were accepted; six actual tool-output
identities matched the historical receipt. Four immediate-FMA mutations of real
disassembly were accepted by the old gate and refused by the new one. Independent
review additionally checked 40 opcode/predicate/modifier refusals, six benign
metadata cases, two cross-function controls and ten unchanged AMD cases.
No new image was assembled and no device kernel was launched for this repair.

Evidence root: `/var/tmp/mdslc-issue116.KuTODe2F`.

| Receipt | SHA-256 |
| --- | --- |
| single-nvvm-retained-images.json | `010dfb9c9fefb53d7a4f581106e60fc9e5efd3b81bd176db129119d7589a8970` |
| independent-opcode-review.md | `3a6167aa89679a88693920098bfd20207456ebfa7974dbf6dc365b6d63a60784` |
| pr133-hosted-ci-independent.md | `33b2e3562e9ac24b4911fd32eaaa813c3bb8bd800a7c46d1444bb5b4581ea997` |

## Final-head hosted qualification

All **26 jobs / eight attempt-1 workflows succeeded**, independently joined to
actual checkout logs and CTest results. All ten applicable region-enabled Linux
full suites executed `generated_gpu.sass_opcode_contract`; focused sanitizer,
Windows and ARM selections did not execute that Python test.

| Workflow | PR run | Push run |
| --- | --- | --- |
| Native Linux, nine jobs each | [47024545110](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024545110) | [47024536243](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024536243) |
| Windows | [47024545162](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024545162) | [47024536368](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024536368) |
| ARM64, three schedules | [47024545090](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024545090) | Not triggered |
| Legacy | [47024545091](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024545091) | Not triggered |
| Hygiene | [47024545094](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024545094) | [47024536256](https://github.com/onlyxItachi/MatcoreDSL/actions/runs/47024536256) |

Each PR/push unless distinguished: MLIR-off 91/91 (BLAS off), 92/92 (required);
MLIR-on required 359/359; vector Release isolated 1/1 plus 360/360; Debug 358/358;
ASan+UBSan selections 236/1/2/44/4; TSan 4/4. The sanitizer vector gate separately
reported 388 checks; prebuilt upstream libraries were not thereby instrumented.
Row-contiguous PR: 338 passes + 19 AVX-512 skips /357, push 357/357.
Parameterized-output PR: 336 passes + the same 19 skips /355, push 355/355.
Windows PR: 53/53, 33/33, 1/1; push: 52+1/53, 32+1/33, 1/1, each skip packed
AVX-512. ARM scalar/output-tiled: 130/130 +44/44 +4/4 each; row-contiguous:
132/132 +44/44 +4/4. No other CTest skips. Legacy SM90 subcases remained
unavailable; no physical GPU claim follows.

Fifteen PR logs checked out `895b3c3d64896dc21fc2f53733d0a914d11072ea`; eleven
push logs checked out the final topic. After dependency #134 landed, refreshed
test merge `bbed037c9f5cdd7c519b7acd1d69f9e71c4f6ae8` had the actual final
parents above. Both test-merge trees equal the final merged tree. Jobs did not
retroactively run the later merge SHA. Earlier bddf3c-head checks, including
five cancelled superseded workflows, are excluded from final qualification.

## Next boundary

[#121](https://github.com/onlyxItachi/MatcoreDSL/issues/121): preserve effective
install-layout identity through isolated relocation and real consumer/C17
execution. This repairs qualification and bounded install-path behavior, not
compiler semantics, runtime policy, performance or platform authority.
