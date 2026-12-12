# Checked broadcast and fresh projected RHS maps

The private producer guard `SessionAbiV2::checkBroadcast` retains the ordered
operand, shape, candidate, full output footprint and FP checks of a strict
broadcast. It neither allocates nor invokes a leaf, records no issued value
and retains no pointer. Only its successful frontier is retired. It is also
present in non-general kits, where a compatible request is unavailable even
for empty shapes. There is no new public API or change in object layout.

The compiler must prove adjacent sole RHS use, the identical large lhs and
shape operand, and the original small operand. The runtime does not infer
that identity from dimensions or maintain a pending projection. For example,
offset 1 can project [3] onto either [2,3] or [4,3], which are not equal.
The private binary signature with axis2 exactly 128 means project the
lower-rank RHS starting at axis. The consumer repeats the exact contiguous
axis check, allocates fresh storage at its own frontier, and calls the
existing v2 slot with the two real data buffers and their original shapes
only for nonempty work. It rejects output handles equal to either input.
The consuming entry never accepts this variant.

Focused adapter tests cover malformed encodings, alias handles, shape
disagreement including empty domains, incompatible and absent kits,
successful guard-only retirement and all four projected map operations.
The strong test executable wraps fegetenv to fail each frontier separately;
it also injects consumer allocation faults, partial writes and FP control
corruption after a prior publication. These are adapter doubles, not math
or performance evidence. Diff whitespace and private symbol demangling
checked locally; builds, execution and CI were left to integration.
