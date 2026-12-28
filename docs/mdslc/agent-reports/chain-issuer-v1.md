# Bounded strict map chain: tensor issuer

Scope: `compiler/lib/codegen/GeneralTensor.{h,cpp}` on `022510f5`. This
private issuer consumes the source planner's recipe. It does not select
chains, prove semantic single-consumer legality, discharge guards or add a
runtime operation. Those decisions remain with the verified source plan,
checked graph and session.

The existing signature still describes the last two operations. Up to six
earlier strict binary maps are part of the compiler key, not ABI bits.
For example, `_pre32` means subtract the original inputs, square that
rounded result, then execute the two operations in the signature. Prefixes
require a fresh fused destination. The suffix distinguishes bodies, checked
calls, shims and frontier records, covered by the existing semantic and
stage hashes. Each dispatch site must be unique and nonzero. Empty prefixes
retain existing key order and spellings.

Each producer has one tensor use. The original x supplies the unused DPS
init; only the first map reads x and y. Subsequent maps read one element
twice. Starting at the sink, upstream Linalg fusion must return just the
replacement for that consumer, preserving its destination and iterator
order. The last fusion projects the sink input map onto x and y. The
isolated One-Shot and exact body checks permit no temporary tensor
allocation or copy. Bufferized Linalg and SCF must agree on every strict
f32 operand and result. SCF also checks axis order and the separate +0 fill
for reductions. LLVM checks descriptor origin, loop depth, arithmetic and
the final store before downstream optimization. Integer stack slots for
descriptor dimensions are not intermediate tensor storage.

Validation by this agent: source and installed 21.1.8 interface inspection,
comparison to previously emitted mapped-sum IR, and `git diff --check` only.
No build, execution, byte-equivalence test, timing or CI run here. Integration
should exercise the existing pair and sum cases, same terminal signature
with distinct prefixes, maximum length, noncommuting first operands, full
and non-last-axis reductions and rank boundaries. A changed upstream
replacement, load order or expanded descriptor form can cause refusal;
review the actual stages before changing any check.
