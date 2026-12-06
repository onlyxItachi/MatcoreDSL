# Strict rank-one binary maps and ordered sum: independent source review

Reviewed integration `a878d0c` (tree `e88a11219043657e1ef6f04da4407de0e441f3c3`)
on 2026-12-07. This is **source inspection and independent arithmetic replay**,
not a build, executable, relocated-install, sanitizer, CI or performance receipt.

| Boundary | What is checked |
| --- | --- |
| Admission and original witness (`f30b2af`, tests `086e697`) | The authenticated concrete overloads admit rank-one f32 on the left, an equal-length vector or an f32 SSA on the right, strict `add`/`mul`, or a unary ordered `sum`. The neutral Program and witness use the same arithmetic type law. No scalar-first commutation, general broadcasting, rank-zero-as-scalar substitution, arbitrary C++ expression, callback or non-strict schedule. A dynamic equal-length obligation is not a proven static fact. |
| Native emission (`b04fb8a`) | Each application supplies its exact typed mathematical function, dominating input(s), frontier and fresh output slot. Maps issue an immutable handle on the checked success edge. Sum issues a real f32 SSA only through the success-block load. A matched pair of wrong callee and wrong reference can still be type correct: the source-frontier checker binds *both* to the source recipe at that site. The issuer physically receives the referenced function; unused companion definitions do not assert source execution. Unsupported graph optimizations and legacy hybrid paths refuse. |
| Runtime, issuer, binding (`615676c`, `7fd4c5b`, `604b991`, `a878d0c`) | VV checks equal lengths; VS takes a plain f32. Allocation and the FP scope remain checked for empty map outputs. Empty sum issues +0 inside the checked FP scope. Runtime exposes results only after control checks and FP restoration. The four map bodies use the existing strict scalar arithmetic in an identity-domain generic; reduction seeds +0 and has one increasing axis with the accumulator first. Operand identity is checked explicitly: generic operation equivalence alone may accept a commuted add/mul. Maps require the caller-owned output with no copies; sum alone owns one fixed internal scalar slot. The eleven-source-leaf kit imports eleven strong adapter symbols, with twenty definitions including wrappers in the aggregate math object. |

Independent binary32 replay rounded each multiply/add separately. For the
non-square matrix fixture, `AB=[[-2,-10],[7,-2]]`, `ABx=[6,16]`,
shift-and-square publishes `[12.25,182.25]`, ordered sum is `194.5`, and
the final scaled scalar is `-48.625`. In the overlapping-view fixture,
first publication is `[5,-2,1]`; the subsequent offset read sees `[-2,1,11]`
while the original immutable input stays `[2,-3,5]`. Final values are
`[2,1.5,-27.5]` and `-24`. Empty and all-negative-zero reductions yield
positive zero, two least subnormals yield bits `00000002`, and the signed
cancellation sequence `[1e20f,1,-1e20f,1]` yields exactly 1.

Prepared tests: `dc57a59` registers source execution, retained ELF/stage
checks, a relocated producer and valid-MLIR proposal mutations.
`eec4366` additionally exchanges both VV callees and their function references
without changing counts, duplicates an unused reference and feeds a different
already-issued map result to sum. All three must fail at the frontier check
before whole-graph text comparison. No tests or builds were run by this review
lane; the exact vector producer must still run them. No claim for NaN payloads,
rank-two maps, transcendental accuracy, general templates, Windows execution
or default-backend replacement.
