# Rank-three realization and independent source review

**Authored, source-only:** runtime contract `951a7ba`, issuer `71dbd77`,
kit `e9f9fe9`, three focused tests `672e262`, CI selectors `9c121a0`.
The qualified recipes proposed here are Add(two rank-three f32 tensors) and
Sum(one rank-three f32 tensor, scalar return). Rank drives the existing
Tensor/Linalg builder and One-Shot destination checks; a bounded private M3
ABI carries three sizes and three strides. Add checks all extents before
allocation, including for empty inputs. Once a source slot is required, old
kits must refuse rather than dispatch a vector path. Empty handling precedes
stride construction; sum's output slot changes only after FP restoration.
The compiler checks actual lowered SCF loops, including coordinate IV order,
unit steps, core operand ownership, and a single pre-loop +0 reduction slot.
A separate 13-import kit binds the selected rank-three source to its 24
private functions; no unrelated companion constitutes a source execution.

**Independent review, not authored here:** inspected `bd3da41`, `53b5140`
and native connection `ff32d2b` with correction `7025c61`. In the neutral
verifier, resource/formal indices and value IDs remain distinct. Read records
retain three requested dimensions; the map checks static contradictions on
every axis and retains dynamic checks. Rank-three Mul, vector/scalar-RHS
Add, Dot and cross-rank maps remain refused. VerifiedProgramTypes is
published only after complete success; branch-local type facts do not grant
dominance or source authority.

Clang admission checks the canonical template/primary and trusted implicit
specialization, f32 element, and exactly ranks one/three; explicit rank-zero
storage remains separate. Storage kind is now bound by declaration identity,
not guessed from rank two. The physical root and frozen declarations remain
the authority, including the out-of-line TagDecl lookup. The witness keeps
required-not-discharged all-axis equality and immutable allocation for Add,
and positive zero / lexicographic last-axis-fastest order for Sum. No change
to rank-one order or standalone witness execution authority.

The native graph copies three original extent scalars into a local array for
readRanked. Per-frontier checks identify the exact source callee, operands,
source extent order, successful output slot and unmodified failure successor.
Each referenced body is moved into the matching issuer, not re-created from
an enum. Unused rank-three formals require the distinct kit, but unused leaves
are not source call sites. Found a forward-compatibility hazard in `ff32d2b`:
the rank-three non-Sum case implicitly selected Add. The neutral verifier
already rejected Mul/VS; there was **no current admitted-source miscompile**.
The optional target classifier in `7025c61` now independently restricts
rank-three arithmetic to qualified f32 Add(T,T)/Sum and validates before
seeding and during source-frontier checking. No remaining source blocker found.

**Limits:** `git diff --check` and source/header inspection only in this lane.
The 2×2×2 test data [2^24,-2,1,-2^24,4,-0.25,0.5,-4] discriminates all six
axis orders: 012/021/102/120/201/210 give -0.75/-1.75/0.5/0/-2.25/-2,
respectively, with one f32 rounding per addition. New unit sources cover
those permutations, equal-product/unequal-axis failures, huge empties, shape
allocation faults and retained FP/output. Test doubles are not generated
execution. The full source-built, private-ELF, relocated SDK and sanitizer
checks still require the integrated producer. CI counts 250 broad and 35
direct are selection expectations pending configured CTest inventory.
