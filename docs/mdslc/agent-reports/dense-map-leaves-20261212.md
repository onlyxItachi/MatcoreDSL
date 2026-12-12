# Dense strict map leaves and checked slots — 2026-12-12

Source-only lane on `b2796aa`: recipes `fee474b`, runtime and private exports
`4e34e2c`, test sources `a8d7f7e`. No configure, build, execution, hosted CI,
installed SDK, or performance result here. The base alone does not admit the
five new operations; neutral admission, native graph selection, kit construction
and test registration are separate integration work.

The target inventory adds matrix Add(VV), Mul(VS) and rank-three Add(VS),
Mul(VV), Mul(VS). VV requires equal logical axes; VS uses a true f32 scalar.
The old rank-three Add remains VV. Existing identifiers and kit subsets keep
their order. The new rows reuse the same strict scalar Add/Mul body, ranked
Linalg indexing maps, One-Shot caller-owned output, ranked loop checks and
private MemRef lowering. The recipe now carries bridge and checked method
names alongside rank and operand form. This is target selection data, not
semantic admission, a runtime opcode, or an imported-IR authority.

Only `MDSLC_CLOSED_HOST_SOURCE_DENSE` binds these five additional strong C
wrappers. The planned full closure has 21 strong imports, 40 math definitions
and 151 indexed stages; these counts are predictions, not ELF receipts.
The checked adapter specializes on implementation and right-operand type,
validates all axes before allocation, and rejects missing slots even for
empty values. It constructs suffix strides only for nonempty rank-three
payloads. Issuance follows FP restoration and the control-integrity check.
No runtime data member, public default, or automatic candidate changed.

Source checks: `git diff --check b2796aa a8d7f7e` was clean. A read-only
cross-check matched all 15 recipe rows against stage and bridge names, runtime
wrapper declarations/calls and expected method exports, and the five new
prototypes against their checked entrypoints and mock names. `c++filt` decoded
the new private export entries to the intended overloads. This does not
establish actual binary ownership or link compatibility.

The new primitive test checks both instrumentation intents and challenges
commuted structured operands and a repeated output axis in otherwise valid
MLIR. The adapter test covers absent and mock slots, unequal axes (including
empty tensors), wrong ranks and policies, nonempty typed descriptors, private
outputs, allocation faults and corrupted FP controls. Its doubles are not
generated leaf tests. Both tests still require integrated runs; source-level
oracle, sanitizer, installed linkage and exact-head regression gates remain.
