# MLIR-native checked publication/read forwarding

Implementation `6dbb8be`; measured source `c76ed96`. This is one opt-in
realization of the existing forwarding permission on the bounded B1 route.
The authenticated source, original paired witness, numerical contract, public
ABI, hybrid/default route, and strict kernel schedule have not changed.

## What actually changed

The issuer first creates and verifies the ordinary executable control graph.
It intersects the sealed plan's exact read/publication frontiers and semantic
IDs with actual SSA operands. Each publication replaces the single current
binding, even to a different resource (all caller descriptors MAY alias).
The published immutable Value and successful publication successor must
dominate the checked read. Neither a pointer comparison nor metadata is proof.

Upstream `walkAndApplyPatterns` applies one `OpRewritePattern<func::CallOp>`
to these actual read operations. It adds the published SSA operand to the
private `readForwarded` bridge call. The original descriptor, requested
dimensions, frontier, output slot and success/failure edges remain. MLIR
verification and an independent source/CFG check revalidate the result,
including the exact forwarded Value. `Session::readForwarded` performs the
ordered read guards at their original frontier before it retains the already
published immutable Value. No generic elision of a read check or observation,
alias relaxation, user-submitted IR, or new runtime allocation API follows.

## Mechanism and measurement

On the measured two-GEMM program D's lowered LLVM has ordinary reads at
frontiers 1, 2 and 7. Frontier 6 is the only forwarded read, using the SSA
handle previously consumed by frontier 4's successful publication. Frontier
5's owning observation is retained. C and D's actual strict leaf objects have
identical SHA-256 `07a18b41182f864d2ddbf9332f7c476d02406290c7df4e14dec3cd4286eb95a4`.

* **Measured adapter mechanism:** the independent test-only fault harness on a
  nonempty forwarding fixture reported 19 total counted allocation attempts,
  including 2 at the late read, without forwarding; 17 total and 0 at that
  read with forwarding. These are adapter allocation sites, not process-wide
  allocator instrumentation, CPU cycles, or a guarantee that resource
  allocation failures occur at identical frontiers across realizations.
* **Static benchmark payload difference:** at each successful frontier 6 the
  descriptor-validated snapshot's storage object and nonempty element vector
  are no longer allocated, and its copy of `M*N*sizeof(float)` disappears.
  That is 32 bytes/call (262,144 bytes/8192 calls) in the small cell; 4,884
  bytes/call (1,250,304 bytes/256 calls) in the larger cell. Checked handle
  retention and release remain. These are not measured cache/DRAM traffic.
* **Latency:** the baseline A/B/C receipt at `b957499` (SHA-256
  `6723c32ff41fae97b2595eb20b73861ed5febe735e8cc9aa43868feab5dba74b`)
  did not establish a directional win. The separate predeclared factorial
  receipt at `c76ed96` (SHA-256
  `13f6f5359825ffd10f012210530fc02e62629f52855d58d88b6c2a5afe888d3b`)
  completed all 64 processes with matched artifacts and valid results. Both
  cells met the duration floor but failed the raw-sample stability gate.
  **All four contrasts in both cells are inconclusive.** Neither faster nor
  equivalent performance was established. No timing rerun or default change
  is justified by this result alone.

The five focused local Release tests at `c76ed96` passed (proposal, faults,
source execution, installed/relocated execution and benchmark analysis;
120.36 s). Full-suite, sanitizer and exact-head hosted results are separate
qualification records, not inferred from this focused run.

## Possible next experiment, not implemented

The baseline C ELF's local `__mdsl_native_read_v1` has an explicit 40-byte
ResourceView `memcpy` and an out-of-line `Status::operator bool` call. This
descriptor copy is distinct from the tensor snapshot above. The separate
MLIR control LLVM lacks an `optnone` attribute, whereas the frozen Clang
capture deliberately disables LLVM passes before authenticated thunk
construction. The common final optimization flag does not imply identical
orchestration code. These are source/artifact observations, not latency
attribution. Any optimization of eligible private shims would be a separate
controlled experiment, preserving pre-authentication capture, the original
host/thunk, FP boundaries and the existing default.
