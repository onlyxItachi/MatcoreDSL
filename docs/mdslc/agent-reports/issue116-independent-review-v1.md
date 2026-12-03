# Independent review: strict single-GEMM SASS opcode checks (#116)

**Accepted for the pinned sm_89 object-inspection test.** I reviewed
`5b93d4046dc2648669b4e7e387b514982a6d22f9` and its claim clarification
`3c2e406f445aacd362e919a17e05129cc6462636`. NVIDIA's
[Ampere/Ada instruction table](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvidia-ampere-gpu-and-ada-instruction-set)
lists both immediate spellings as fused multiply-add instructions. The old
whole-word search missed them. The revised check inspects the opcode field and
dot modifiers of PC-prefixed rows, preserving image-wide bans while requiring
the positive FMUL and FADD rows specifically in the issued GEMM function.

## Independent falsification

Using isolated Python and the two [retained image identities](issue116-single-gemm-sass-opcodes.md),
I rehashed the actual archived cubins (3,624 and 5,928 bytes), checked that
the original and new reports contain identical artifact records and all six
tool argv/exit/stdout/stderr records, and counted 24 fill and 144 GEMM
instruction rows. Both old and new checkers accepted the saved originals.
I did not reissue an image or run a native disassembler or device.

| Input to the text checker | Observed result |
| --- | --- |
| Predicated FFMA32I or HFMA2_32I appended to each genuine stage | Old accepted 4/4; new rejected 4/4 **for forbidden arithmetic**, not a malformed row or missing positive. |
| Both opcodes, five predicate forms, with/without a dot modifier, in a different function in both images | All 40 rejected; moving the forbidden instruction outside the issued function does not exempt it. |
| Opcode names in block comments, line comments or ordinary labels/branch operands in both images | All six accepted; metadata does not trigger the instruction ban. |
| GEMM missing one positive opcode, with that opcode present only in another function | Both rejected; the other function cannot supply the witness. |
| Old vs new AMD path on two archived stage dumps and eight targeted negative variants | All ten outcomes and diagnostics matched. No AMD ISA completeness or physical execution inferred. |

I also checked the limit of the claim: malformed separated modifier text can
look like an opaque operand, unlike a real `FMUL.FTZ` opcode field. The
clarification explicitly states that FMUL/FADD get a three-nonempty-field
check, not operand or assembler validation; the Python AST before/after the
comment change is identical. This is not exhaustive SASS decoding, a
rounding or target policy, a dataflow proof or authority to execute untrusted
inputs. ELF/manifest identity and undefined/defined symbol checks remain;
the producer, fused-pair path and runtime were not modified.

## Validation boundary

Root's narrow JUnit receipt confirms **one registered
`generated_gpu.sass_opcode_contract` CTest passed**, six unittest methods,
no skip/failure (0.04 s). Registration requires the closed-region test
configuration and its region target; it does **not** require either optional
GPU issuer. Root recorded a rejected initial MLIR lookup before configuring
with the existing exact 21.1.8 tuple. Current evidence is a CPU-only test
plus historical artifact inspection, not a fresh GPU build, numerical
failure, full branch regression run or hosted result. No outstanding blocker
for this scoped checker change.
