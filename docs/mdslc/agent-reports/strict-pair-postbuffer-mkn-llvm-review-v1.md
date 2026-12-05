# Bounded postbuffer MKN: independent LLVM graph review

Diagnostic source `a21ba45629723d15e63f49881479e984b734dd57`, coherent
Clang/LLVM/MLIR 21.1.8 Release, baseline x64. Independent diagnostic builder
completed only the two requested compiler/test targets (36 build steps);
`generated_cpu_fused_pair.postbuffer_mkn` passed 1/1. Both ordinary issuer
profiles then refused with exit 1 and no artifact because all four pins were
empty. Raw capture was not executable issuance or mathematical execution.

Evidence directory:
`/home/hamza-usta/mdslc-work/mlir-native-optimization-v1/row-mkn-diagnostic-a21ba456.uKJC2m/`.
`capture-checks.log`, `stage.log` and both normalized raw LLVM files preserve
the diagnostic results. Root and an independent Astra 6.2 Ultra reviewer each
read the complete normal/ASan graphs and independently derived the same pins.

| Profile | Raw normalized graph SHA-256 | Predicted issued SHA-256 |
| --- | --- | --- |
| Normal | `45055f7f360422645d203fac6a5f19622a235a3a93b7cc364c431dacd5866fec` | `c68345a191a5a9cd23347b0e381f990b941a62c386dc95201ca0663e28c6d502` |
| ASan | `21400eab190bf2c7b347ceeb5c946a4ffa6fcc371482414591b63479352faabc` | `a78aa5800009ffcc9692c01ebf4985393f192bb3dd12e35f78911d99c36098b9` |

Only aligned writable E formal22 and panel formal29 gain `noalias` in the
predicted issued graph, exactly as in the prior private-output recipe.
Inputs, allocated-base pointers, descriptor pointers and wrapper/call-site
attributes remain unchanged. Actual printing must still match these predictions.

## Complete loop and storage interpretation

The five descriptors expand in A/B/D/E/panel order. Both mathematical memory
accesses and writes use aligned data fields, not allocated bases. The fixed
small stack allocas hold descriptor dimensions, not matrix data. The wrapper
has exactly one call to the leaf; `llvm.smin.i64` is the only intrinsic.

E is filled with f32 +0 before the outer panel loop. Its IV advances by four;
the current row count is `min(M-base,4)`. The private panel is refilled with +0.
The producer traverses `i<rows, k<K, j<N` and updates:

```text
panel[i*N+j] = round_f32(panel[i*N+j]
                       + round_f32(A[(base+i)*K+k] * B[k*N+j]))
```

Only producer loop exhaustion reaches the consumer block228. The consumer
traverses `i<rows, j<N, p<P` and updates:

```text
E[(base+i)*P+p] = round_f32(E[(base+i)*P+p]
                          + round_f32(panel[i*N+j] * D[j*P+p]))
```

These are explanations of the inspected unflagged `fmul`/`fadd`, not an
alternative execution implementation. Reductions remain increasing K and N;
no FMA, reassociation, speculative consumer access or cross-operation algebraic
rewrite appears. The two exact loads/stores for each accumulator use identical
address calculations. Independent columns may be interleaved legally.

For K=0, panel +0 remains and the consumer still evaluates +0 times D, including
NaN/Inf. N=0 yields initialized E; the runtime already bypasses the primitive.
Empty E likewise bypasses it after original guards. For executed nonempty E,
the existing checked signed/byte extents bound IVs and the inbounds/nuw/nsw
address calculations. The raw primitive is not an arbitrary-descriptor API.
The caller still owns immutable contiguous inputs, disjoint private E/panel,
input-input alias permission and both original failure frontiers.

The two profiles differ only in sanitizer attributes and their printer comments.
This review supports recording the exact recipe pins, **not** an object,
sanitizer execution, physical correctness, performance or canonical claim.
Next gates: actual issuance identity, object/import checks, normal/ASan strict
oracle and bounds tests, source/installed/failure regression, and a fresh
registered same-source old/new timing. Existing gates must not be weakened to
admit a surprising code-generation result.
