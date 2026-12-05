# MLIR-native two-GEMM experiment

Status: **bounded measurements; no demonstrated speedup or default-policy change.**
The source/compiler contract is [MLIR-native v1](../../mdslc/MLIR_NATIVE_REGION_V1.md).
The [protocol and runner](../../../compiler/benchmarks/mlir_native/README.md)
were committed and independently reviewed before timing. This is source-region
latency, not BLAS parity or isolated GEMM throughput.

## Baseline before the MLIR forwarding rewrite

Producer source: `b957499d136c5503d80cb3e1699e6257a5a9719d`, clean tree.
Linux x64, AMD Ryzen AI 9 HX 370, pinned logical CPU 2, LLVM/Clang/MLIR
21.1.8, uninstrumented Release, OpenBLAS disabled. Both pipelines used the
same actual scalar strict GEMM LLVM and object instructions/relocations.
The source contains two strict products, intermediate publication and owning
observation, a repeated storage read, then the second publication/observation.
It is a publication/read-heavy specimen, not a claim about every region.

Controls: A = hybrid/none; B = hybrid/publication-read-forwarding;
C = MLIR-native/none. Two A/C and A/B order-balanced blocks, 32 processes per
cell, one warmup and five retained aggregates per process. Inputs and Result
vector reservation precede timing; owning Results remain alive until validation
after timing. Inside-call allocation/copy/dispatch, moves into reserved Result
storage, and preemption are included. Every observation was independently
checked. No sample was dropped or retried.

| M/K/N/P | A process-mean range | B process-mean range | C process-mean range | Predeclared outcome |
| --- | --- | --- | --- | --- |
| 2/3/4/2 | 0.675–0.772 us | 0.664–0.732 us | 0.694–0.768 us | INCONCLUSIVE: raw aggregate spread exceeded 1.20 |
| 33/35/37/31 | 18.956–21.153 us | 18.937–20.594 us | 18.927–20.752 us | Stable; neither C/A nor B/A demonstrated consistent directional separation |

The small cell's raw aggregate ranges, distinct from the process means above,
were A 0.672–1.040 us, B 0.659–0.864 us, C 0.684–0.991 us. The larger cell's
raw ranges stayed within the predeclared spread limit. All aggregates exceeded
the 1 ms timer floor. “No directional separation” is not equivalence; there is
no statistical/general-workload performance claim.

Raw receipt and actual products are retained outside the source checkout:
`/home/hamza-usta/mdslc-work/mlir-native-v1/baseline-b957499/evidence.json`.
Receipt SHA-256:
`6723c32ff41fae97b2595eb20b73861ed5febe735e8cc9aa43868feab5dba74b`.
It records exact producer/source/tool commands, frozen executable/dependency/
bundle identities, affinity checks, CPU metadata, and all samples. Loader
resolution evidence is not a claim of runtime integrity against interposition.

## Mechanism selected for the next controlled experiment

The ordinary repeated read snapshots 32 or 4,884 payload bytes per successful
call and traverses two allocation-attempt sites. Existing hybrid forwarding
uses the immutable previously published Value instead. This is an identified
redundancy, **not a measured benefit** from the baseline. The next experiment
ports that legal operation to an upstream MLIR rewrite of the executable CFG,
then measures A/B/C/D with D = MLIR-native/forwarding under the same protocol.
Its adversarial tests must show preserved guards/failure prefixes and actual
removed allocation attempts; the measurement may still find no latency benefit.

Actual baseline disassembly also shows a local MLIR control function and
out-of-line C++ ABI shims. The read shim explicitly copies a 40-byte descriptor
and calls Status conversion; the final command's `-O2` alone does not prove
that every Clang-emitted function was optimized. The control and old hybrid
orchestration have different semantic responsibilities, so instruction/function
size differences are not cycle counts. Changing shim optimization is a separate
hypothesis, deliberately not mixed into the forwarding experiment.

Factorial results and final qualification remain pending.
