# Rank-one map and sum: retained ELF audit, 2026-12-07

Producer `6b057a103f888be0b5e986b95754d10bd426fcd8`, tree
`bd8ea1ee66c75138f4c49e91db7f02536af79e5d`. Independent **read-only**
inspection of the three retained programs in `/tmp/mdslc-vector-map-b83njd9d`.
The producer's logs record the issuer and proposal tests passing (2/2, 0.54s)
and `driver.typed_math_vector` passing (1/1, 26.12s). This review did not
rebuild or run any executable. All three manifests identify Linux x86-64,
baseline strict vector math, optimization none, and address sanitizer off.

The chain's checked application references in `region.executable.mlir` are
exactly GEMM (frontier 3), normal GEMV (5), add-vector/scalar (6),
mul-vector/vector (7; both operands the same preceding value), sum (10) and
scalar multiply (11). Its `region.control.ll` contains thirteen ordered guards
with the same failure exit, the vector publication/observation at 8/9, scalar
publication/observation at 12/13, and completion at 14. The sum and multiply
produce i32 status; only the success successors load the respective private
f32 slots. The matrix data produce squared elements 12.25 and 182.25; ordered
sum is 194.5 and final scale yields -48.625.

Disassembly connects the public C++ entry through its private region helper to
the actual native control function. The six math bridges reach the respective
`SessionAbiV2` methods in the required DSO. GEMM/GEMV can reach their local
wrappers; this source passes normal orientation. The selected add and multiply
overloads reach their own vector wrappers via distinct checked specializations;
sum reaches its vector wrapper and scalar multiply its plain f32 function.
These are **static call edges**; no object-presence or instruction-count claim
substitutes for the source-site checks and recorded execution oracle.

Each of the 81 per-bundle stage digests matched the retained bytes. The three
programs share the same aggregate LLVM (`23b2ee7166e4b4ff…`) and
`math.o` (`05115ebc971f50e3…`); the source-bound owning DSOs have distinct
names and hashes. The chain's required pattern SONAME contains the binding
`92617da07867e4a4bedbbc71a08cd8ad046736b127d5ac3d52a96e111273e812`;
its DSO hash is `424a88ebe888f374a086a19d51dfefdfcf220c024f88c46a4e96df09bf937c33`.
All twenty externally defined math-object functions occur as locals in that
DSO. Eight additional existing fused/ISA symbols are not source-kit
definitions. Neither those nor the unused DOT, transpose GEMV or other map
companions establish execution. The alias graph references four math bodies;
the sum-only graph references one.

GEMM/GEMV LLVM uses positive-zero seeds and separate f32 multiply/add.
The sum's LLVM loop starts at zero, steps by one, and adds the current element
to the prior accumulator. Its optimized object unrolls eight consecutive
addresses into **one** scalar accumulator followed by a scalar tail; it
does not form independent partial sums. The independent elementwise map
lanes use packed as well as scalar add/multiply. No FMA instruction was
found in the six selected core functions.

The three retained mains cover **15 oracle calls**, not 15 compilations:
2 chain; 4 overlapping-view cases; 2 empty/IEEE map cases; 7 sum cases.
Eleven expect success. Four require exact ordered failure: chain frontier 12
(capacity, prior effect 9); alias frontier 3 (mismatched lengths, no effects),
6 (late capacity, prior effect 5), or 7 (late length mismatch, prior effect
5). Success also checks owned observations after external mutation; in the
overlapping case the final scalar is -24. Full caller FP controls/status are
checked at the boundary. No NaN-payload, ASan/UBSan, relocated install,
whole-suite, Windows, or performance result follows from this audit.
