# #116: strict single-GEMM sm_89 object-checker qualification

Base: `ef865b868e1640de1b54656c29262c749bc507cd`. This is a test-gate fix,
not a changed compiler recipe, new GPU image, or finding of wrong numerical
output. The original checker (`object_contract.py` Git blob
`dbee1cd0b7d049f05f5fac899e69cb258bfffe21`) searched the whole disassembly
for whole words. It did not match the immediate opcodes `FFMA32I` and
`HFMA2_32I`, both fused multiply-add instructions in NVIDIA's
[Ampere/Ada instruction table](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvidia-ampere-gpu-and-ada-instruction-set).
Source issue: [#116](https://github.com/onlyxItachi/MatcoreDSL/issues/116).

The checker now reads PC-prefixed instruction rows from the standalone
`cuobjdump --dump-sass` format. It separates optional predication, the exact
opcode and dot modifiers from operands, metadata, labels and encoding/comments.
The previous fused/matrix opcode bans and FTZ modifier ban remain image-wide;
the two immediate spellings are also forbidden. The issued kernel must contain
actual instructions; GEMM needs separate FMUL and FADD rows in that function,
while fill need not perform arithmetic. Unsupported PC/predicate/opcode-slot or
terminator syntax fails rather than disappearing from the scan; FMUL/FADD also
require three nonempty operand fields. Operand spellings are otherwise opaque:
for example, this is not an assembler validator for a detached `.FTZ` operand.
This is **not** an
exhaustive SASS decoder, opcode/rounding-mode policy, or instruction semantics,
reachability, numerical-correctness or untrusted-image execution proof.
The ELF target, embedding identity, import and defined-symbol checks remain.
No AMD or fused-pair semantics, assembler options, runtime or product code changed.

## Local qualification

- `python3 -I -S -B compiler/tests/generated_gpu/test_sass_opcodes.py -v`: six
  unittest methods passed, with subcases for both stages, immediate/old fused
  and matrix spellings, predicates, modifiers/FTZ, benign metadata/operand
  names, missing actual multiply/add, wrong target/kernel and malformed rows.
  CTest name: `generated_gpu.sass_opcode_contract`; registration is in the
  existing closed-region test scope, outside both optional GPU-enable branches.
- Read-only inspection of the **existing** baseline fill and GEMM cubins used
  `llvm-nm` and `cuobjdump` without compiling or loading a kernel. Both
  images passed the revised object checker. All six actual tool records
  (argv, exit, stdout, stderr) and both image identities equal the retained
  historical report's. The 24 fill and 144 GEMM instruction rows parse.
- Appending each immediate opcode as a predicated instruction row to each
  genuine disassembly gives four counterexamples. All four were accepted by
  the original checker; all four now refuse **for forbidden arithmetic**.
  The updated object-contract report records 13 negative controls (the
  previous nine, plus four stage/opcode combinations). These are text/header
  falsifiers, not executions of modified cubins.

Historical input root:
`/home/hamza-usta/mdslc-work/region-optimization-v1/builds/baseline`.

| Retained input / new inspection record | SHA-256 |
|---|---|
| Original tests/generated_gpu/nvvm-object-contract.json | `1a7cdf32776f970c0956365b1bcaa39a5c48dcb20c4aa097a8de2c1ab27fc7ff` |
| lib/regions/nvvm-strict.fill.cubin (3,624 bytes) | `2142a5eb35b130f6775e637409c48f511fbc5fa08c88cf6a647f79e0dfed8b01` |
| lib/regions/nvvm-strict.gemm.cubin (5,928 bytes) | `5c7dc7c3b12a7372d11b1290b83216d31fd61dd074c2da2f5b42f842042c2fe4` |
| /var/tmp/mdslc-issue116.KuTODe2F/single-nvvm-retained-images.json | `010dfb9c9fefb53d7a4f581106e60fc9e5efd3b81bd176db129119d7589a8970` |

No new producer/toolchain build, device execution, benchmark, broader ISA
qualification or performance inference was part of this author check.
Integrated CTest, independent review and exact-head CI remain separate gates.
