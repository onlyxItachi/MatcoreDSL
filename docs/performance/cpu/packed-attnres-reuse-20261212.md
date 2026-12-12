# Packed attention residuals: last-use storage, 12 December 2026

[Computation and scope](../../mdslc/agent-reports/axis-max-exp-and-packed-attnres-v1.md) ·
[Harness and reproduction](../../mdslc/agent-reports/attention-compare.md).
The measured unit is one packed block aggregation, **not** a whole model.
CPU 10 pinned, AMD Ryzen AI 9 HX 370, Linux x86-64, performance governor,
one thread, no concurrent build or other benchmark. Relocated scalar Release
SDK at 5251479cb1239fd6223685db5cb16c0a5bd1394f (Clang/LLVM/MLIR 21.1.8,
OpenBLAS off); host harness at bbc9201c88a14111af7a8020d4ecc2e5806f90e2.

| S×B×T×D | Native µs | Fresh µs | Reuse µs | Paired reuse/fresh median [range] | Fresh, reuse max/min |
|---|---:|---:|---:|---:|---:|
| 4×1×8×32 | 2.397 | 10.522 | 9.834 | 0.9364 [0.9268, 0.9374] | 1.011, 1.009 |
| 8×2×32×64 | 72.017 | 227.152 | 184.684 | 0.8128 [0.7960, 0.8204] | 1.030, 1.004 |

Medians of per-call wall times. The checked arms include publication,
owning observation and destruction. Both use host expf only on the
explicit exponential. Only the reuse arm consumes private storage, at
frontiers 6, 7, 12, 16, 20 and 22. The original history stays live.
The native arm has a preallocated snapshot and a token-wise schedule;
it does not pay equivalent alias, failure, allocation or FP-control costs.
It is a diagnostic reference, not a replacement for either checked path.

Predeclared: every batch at least 1 ms, both checked arms max/min at most
1.20, every paired ratio at most 0.95 or every ratio at least 1.05.
All eight NHR/RHN alternating trials per cell retained; H always in the
middle. Minimum batch 4.547 ms. Checks passed on all 16 rows and reuse
was lower on both cells. No claim about different allocators, hardware,
inputs, steady-state deployment or training. The remaining gap to the
direct loop motivates studying broadcast materialization; timing alone
does not attribute it to a particular copy or dispatch.

Local ignored records under `benchmark_reports/attention-audit-20261212/`.
SHA-256 identities:

- precommit.txt 4203be1df9c454ec4c4cc88f27da5e6617ab9a499c2f1cc97526f9aef00818ea
- actual.csv (including CPU line) 94b681b4f5bafb9754db54961142e319774a0678c4de22f32c8085a28773681f
- mdslc-region 5bae657e83303e6d351682dd22413420eb124b9048a41ced8276aa159aa3f0b9
- libhistory.so 9d89d6a4cb5c10eaec042a15075b7b0888a78b7c29d6d7bf97c35eaf9a8e9260
- librecycle.so 215a3ae1b6dda59f7c3b848d6f8f13dae04717ff9dc417d5984596b65ddbb17f
- attention_compare fbbae61fce3cb1fa6f98c8a3e59a2165d31e1b2289a27d1d0fbc3e4e9e05ffe4
