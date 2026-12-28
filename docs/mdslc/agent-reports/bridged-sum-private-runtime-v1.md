# Private runtime: bridged mapped sums

Base `f27eace0`. The [signature](../../../compiler/lib/runtime/StrictTensorSpec.h)
distinguishes a full sum (26) and an axis sum (27) with two equal-rank
full inputs and a third, smaller tensor. Its rank and offset must describe
a proper contiguous slice of the original input axes. The final rank field
includes reserved high bits so an invalid signature cannot become valid
by truncation. No old signature gains an operand.

The [adapter](../../../compiler/lib/runtime/closed_host_v1.cpp) validates the
two full inputs independently, including loan issuer and publication epoch.
The small input must be owned at both the broadcast guard and the sink.
The sink repeats all shape checks before removing an axis. It supplies
the weight pointer as `extra[0]` with `extra[1]` null at the existing
strong slot. Selection still requires two arms. Isolation requires both
new guard methods in the private export list; no public API changed.
The compiler remains responsible for matching source operands, guarded
success edges, scalar captures and the actual issued arithmetic.

Only source review and `git diff --check` in this worktree. No builds,
executions, sanitizer or performance evidence. Integration should run
`private_runtime.symbol_contract`, `runtime.closed_host.general_unavailable_v1`
and `runtime.closed_host.general_strong_slot_test_doubles_v1`. The
[adapter tests](../../../compiler/tests/closed_host/general_adapter_test.cpp)
exercise slot ownership, malformed signatures, empty shapes, mixed loans
and injected faults. The double deliberately writes a sentinel and does
not establish correctness of a generated reduction.
