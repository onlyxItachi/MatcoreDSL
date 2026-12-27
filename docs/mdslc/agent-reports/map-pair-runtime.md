# Strict map pair: runtime boundary

Based on `ec685cf1e460e440d129e8c45847af6ec5df53e8`. For an adjacent
`p = op1(x,y); q = op2(p,p)`, the compiler must prove that these are the
only uses of p, bind both operations and keep x and y live. The adapter
does not infer that proof or retain pending state between calls.

1. Call `checkMap` at p with its ordinary dense tensor/tensor signature.
   It checks both inputs, shape, candidate, footprint and strict FP scope,
   without allocating, invoking a leaf or issuing p.
2. At q, `strictTensor` takes the same inputs and a fresh destination.
   The private signature is `MapPair = 22`, equal ranks 1–8, consumer
   opcode in `axis`, producer in `axis2`. Only Add/Mul/Sub/Div qualify.
   Neither opcode indexes a dimension. All extents must match again,
   including after a zero. The signature cannot consume either input.
   A successful empty result retains every dimension and both FP scopes
   without a leaf call. No ABI parameters or storage layouts changed.

The adapter tests exercise all 16 opcode pairs at ranks 1 and 8, repeated
and separate inputs, rejected signatures/aliases/candidates, huge empty
shapes and sticky failures. Fault injection covers FP capture at each
frontier, consumer allocations, leaf rejection and FP control damage. The
strong slot is a test double writing a sentinel, not arithmetic evidence.

No build or tests run in this worktree; execution delegated to integration.
Run `runtime.closed_host.general_unavailable_v1` and
`runtime.closed_host.general_strong_slot_test_doubles_v1`. Generated math,
source binding, artifact identity and performance require separate evidence.
