# What changed in the two strict-pair wrappers

Static ELF object review, not a timing or dynamic instruction trace. Both
normal objects contain the arithmetic inside the callable five-descriptor
`_mlir_ciface___matcore_strict_fused_gemm_f32_v1` wrapper itself; they do not
call the other, flattened entry point for it. The physical pair test names that
C interface directly. Offsets below are hexadecimal addresses in each object's
`.text`, from `objdump -dr --disassemble=<wrapper>`, not linked virtual addresses.

| Source / build | Normal object SHA-256 | ASan object SHA-256 |
| --- | --- | --- |
| `8af58bda4695914ec1e55222348a649843750216` / `build-alias1` | `06f9a47fd581341628bc41b9e8c1a1093d96fc0ca5628ccc42171aed5a7e970f` | `a3fa8e498da05af285d4e3d6d3a3896f04bd1fe00f08c5c9a02dbfd3e6a18062` |
| `7405e8f9165d513bd451aeb735f3f29b587af46b` / `build-pair-mkn-research` | `66c9c31a58e7536240ab8abd1f4f1bd775e9d0a3bf47a76841f52de4c4bc2144` | `0b061fdcaf5a4c9766b47158839e16f3ddac71e24b90cbab9eafcc09c268b416` |

The objects are `lib/regions/strict-fused-pair-{normal,asan}.o` in those build
trees. Both producers already have the same aligned E/panel private-buffer
`noalias` facts and four-row panel. Normal is baseline x86-64, `-O2
-ffp-contract=off`; ASan adds `-O1 -g -fsanitize=address`.

**Old normal wrapper, entry 690.** For each panel or E cell, four successive
reduction terms are unrolled but serially accumulated in one scalar f32
register: producer `mulss/addss` at ab7–aee and tail b26/b2b; consumer
c37–c6e and tail ca6/cab. Result stores at a50/be0 are outside the reduction
loops. Neither contraction has a packed arithmetic path.

**New normal wrapper, entry 5a0.** For each panel row the producer increments K
at 8d0. At a fixed K it broadcasts A (8e5, 903) and works across contiguous
columns of B and the panel. When N ≥ 8, two independent four-float XMM groups
use unaligned loads, separate `mulps/addps` at 926/929 and 92c/92f, and
stores at 932/938. Each step advances eight columns. Any remaining 0–7
columns take scalar `mulss/addss/movss` at 956/95a/960. The consumer starts
after the whole active panel is complete (980). Its ascending N induction
(9e0) loads the rounded panel scalar at 9f3; with P ≥ 8 it updates D/E
columns in the same two XMM groups (a36/a39, a3c/a3f, stores a42/a48),
then takes the scalar remainder (a66/a6a/a70). Positive-zero fills remain;
both normal objects import only `memset`.

Each output lane still sees ascending reduction terms, separate rounded f32
multiply and add, no horizontal reduction and no FMA. These are SSE XMM
operations, not AVX2. Unlike the old register accumulation, the new loops
read and write panel or E on **every** reduction step. Traversal of B/D,
accumulator storage and loop overhead change along with packing; any eventual
whole-call difference is a recipe comparison, not isolated SIMD throughput.

The preregistered M/K/N/P = 2/3/4/2 has N/P = 4/2, so neither contraction
would take its packed path. At 33/35/37/31 the producer would use 32 packed
columns and 5 scalar, the consumer 24 packed and 7 scalar; the last row panel
contains one row. These counts follow from bounds at 8eb/9f9, not counters.

**New ASan wrapper, entry 480.** Both arithmetic loops are scalar. Shadow
checks precede input and accumulator reads (8a7/8c1, 9e7/a01). Each accumulator
read and immediately following store use exactly the same float address
(8d2/8d7, a12/a18); fills use `__asan_memset`. Undefined symbols are ASan init,
global registration, version check v8, memset, report_load4/8, and weak
start/stop globals. The old ASan object also imports report_store4; the new
one does not. No vector-width or variable-width report, ordinary copy, or
provider import was added. This is not independent dynamic coverage of every
store. Physical tests, linked stock/private reachability and matched whole-call
measurement are separate gates; this review did not run a binary or benchmark.
