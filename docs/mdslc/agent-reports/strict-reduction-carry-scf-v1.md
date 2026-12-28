# Strict reduction carry — SCF helper

Base `ec685cf1e460e440d129e8c45847af6ec5df53e8`. Internal helper only.
After Linalg-to-loops and lower-affine, match the actual positive-zero
fill and one increasing f32 fold. Check dense signatures, dim sources,
axis order, exact block contents and strict SSA operands. SCF adds one
iter_arg, yielding the original store value. Move that store after the
loop, using its result even on zero trips, and recheck the complete form.

Caller obligations: authenticated lowering, checked shape equality and
fresh private destination with no observer until return. No input/input
disjointness. Not a proof for imported IR, general reductions or aliasing
outputs. No changes to selection, ABI, defaults or failure frontiers here.

Source inspection only: compared recorded filter-bank tensor SCF and GEMV
bufferized bodies with the installed 21.1.8 interfaces. No build, driver,
runtime, sanitizer or timing run in this isolated scope. Integration must
exercise GEMV N/T, contractions, axis sums and rank-one full sums including
zero trips, strict numerics and rejection of altered pre/post SCF.
